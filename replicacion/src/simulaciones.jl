# ==============================================================================
# src/simulaciones.jl
# Experimentos numéricos controlados del Marco Matemático (Sección 2):
# difusiones de Langevin con deriva rotacional no reversible, escalamiento T^{-1/2},
# comparación frente a DTW, convergencia asintótica de Jaccard y bootstrap por bloques.
# ==============================================================================

parabola(x, y) = (x, y)                    # ∇U para U(x,y) = (x² + y²)/2
doble_pozo(x, y) = (2x * (x^2 - 1), y)     # ∇U para U(x,y) = (x² - 1)²/2 + y²/2

"""
    difusion(∇U, a, T, rng; dt=0.02, quema=250)

Esquema de Euler–Maruyama para la EDE no reversible con medida invariante de Gibbs `∝ e^{-U}`:
`dZ_t = (-∇U(Z_t) + a R ∇U(Z_t)) dt + √2 dB_t`, donde `R(u,v) = (-v, u)` gira 90°.
Como `div(R ∇U · e^{-U}) = 0`, la ley estacionaria marginal no depende de `a`,
mientras que la inversión temporal transforma la ley de trayectorias `P_a` en `P_{-a}`.
"""
function difusion(∇U, a, T, rng; dt=0.02, quema=250)
    n = round(Int, T / dt)
    X, Y = zeros(n), zeros(n)
    x, y = randn(rng), randn(rng)
    σ = sqrt(2dt)
    for j in 1-quema:n
        gx, gy = ∇U(x, y)
        x += (-gx - a * gy) * dt + σ * randn(rng)
        y += (-gy + a * gx) * dt + σ * randn(rng)
        j > 0 && (X[j] = x; Y[j] = y)
    end
    X, Y
end

area_levy(X, Y) = (S = signatura4(X, Y); (S[4] - S[5]) / 2)

"12 estadísticos invariantes bajo inversión temporal (momentos marginales, autocorrelaciones, periodograma y longitud)."
function rasgos_pares(X, Y)
    x, y = X .- mean(X), Y .- mean(Y)
    c(u, v, r) = mean(u[1:end-r] .* v[1+r:end])
    f(u, k) = abs2(sum(u[j] * cispi(-2k * j / length(u)) for j in eachindex(u)))
    [mean(X), var(X), mean(x .^ 4) / var(X)^2,
     c(x, x, 25), c(x, x, 50), f(x, 1) + f(x, 2),
     mean(Y), var(Y), c(y, y, 25), f(y, 1) + f(y, 2),
     c(x, y, 25) + c(y, x, 25), sum(hypot.(diff(X), diff(Y)))]
end

"Ejecuta `n` trayectorias independientes con semilla determinista por trayectoria (independiente del número de hilos)."
function simular(f, ∇U, a, T, n, semilla)
    v = Vector{Any}(undef, n)
    Threads.@threads for i in 1:n
        v[i] = f(difusion(∇U, a, T, MersenneTwister(semilla + i))...)
    end
    reduce(hcat, v)
end

function dtw(a, b)
    n, m = size(a, 2), size(b, 2)
    D = fill(Inf, n + 1, m + 1)
    D[1, 1] = 0.0
    @inbounds for j in 1:m, i in 1:n
        D[i+1, j+1] = hypot(a[1, i] - b[1, j], a[2, i] - b[2, j]) + min(D[i, j], D[i+1, j], D[i, j+1])
    end
    D[end, end]
end

function figura_reparametrizada(clase, σ, rng; L=150)
    v = cumsum(exp.(0.8 .* cumsum(randn(rng, L)) ./ sqrt(L)))
    θ = 2π .* (v .- v[1]) ./ (v[end] - v[1])
    permutedims(hcat(cos.(θ), sin.(θ) .+ (clase == 2 ? 0.45 : 0.0) .* sin.(2θ))) .+ σ .* randn(rng, 2, L)
end

"""
    correr_simulaciones_marco(cache_dir)

Ejecuta (o recupera de `simulaciones_marco.json` si ya está en caché) las simulaciones
de verificación del marco matemático para que la carga del cuaderno sea inmediata.
Borrar `cache/simulaciones_marco.json` fuerza el recálculo íntegro con las mismas semillas.
"""
function correr_simulaciones_marco(cache_dir)
    ruta = joinpath(cache_dir, "simulaciones_marco.json")
    if !isfile(ruta)
        mkpath(cache_dir)
        # 1. Teorema de paridad (a vs -a)
        casos_par = (("parábola, a = 0.3, T = 20", parabola, 0.3, 20.0),
                     ("parábola, a = 0.6, T = 10", parabola, 0.6, 10.0),
                     ("doble pozo, a = 0.4, T = 20", doble_pozo, 0.4, 20.0))
        paridad = map(enumerate(casos_par)) do (i, (nombre, U, a, T))
            f(X, Y) = vcat(rasgos_pares(X, Y), area_levy(X, Y))
            P = simular(f, U, a, T, 1500, 10^6 * i)
            N = simular(f, U, -a, T, 1500, 10^6 * i + 5 * 10^5)
            Dict("nombre" => nombre, "auc" => [auc(P[j, :], N[j, :]) for j in 1:13])
        end

        # 2. Escalamiento T^{-1/2} del umbral de detección en rasgos impares
        Ts = [10.0, 20.0, 40.0, 80.0, 160.0]
        as = collect(0.04 .* 2 .^ (0:0.75:5.25))
        umbral_giro = map((("parábola", parabola), ("doble pozo", doble_pozo))) do (nombre, U)
            a75 = map(enumerate(Ts)) do (i, T)
                s0 = vec(simular(area_levy, U, 0.0, T, 1200, 2 * 10^7 + 10^5 * i))
                v = Float64[]
                for a in as
                    push!(v, auc(vec(simular(area_levy, U, a, T, 1200, 3 * 10^7 + 10^5 * i)), s0))
                    v[end] > 0.8 && break
                end
                j = findfirst(>=(0.75), v)
                exp(log(as[j-1]) + (0.75 - v[j-1]) / (v[j] - v[j-1]) * log(as[j] / as[j-1]))
            end
            pend = cov(log.(Ts), log.(a75)) / var(log.(Ts))
            Dict("nombre" => nombre, "Ts" => Ts, "a75" => a75, "pend" => pend)
        end

        # 3. Aparición de circulación en doble pozo (a = 0 vs a > 0)
        f_vent(X, Y) = vcat(rasgos_pares(X, Y), count(!=(0), diff(sign.(X))), area_levy(X, Y))
        N0 = simular(f_vent, doble_pozo, 0.0, 40.0, 1200, 5 * 10^7)
        ventaja = map((0.15, 0.20, 0.30)) do a
            P = simular(f_vent, doble_pozo, a, 40.0, 1200, 6 * 10^7)
            u(j, r) = auc(P[j, r], N0[j, r])
            e = [u(j, 1:600) for j in 1:13]
            b = argmax(abs.(e .- 0.5))
            clasico = e[b] > 0.5 ? u(b, 601:1200) : 1 - u(b, 601:1200)
            Dict("a" => a, "clasico" => clasico, "signatura" => u(14, 601:1200))
        end

        # 4. Costo y exactitud frente a DTW bajo reparametrización temporal aleatoria
        peso = vcat(fill(1.0, 2), fill(2.0, 4), fill(6.0, 8), fill(24.0, 16))
        costo_dtw = map((0.02, 0.06, 0.12)) do σ
            rng = MersenneTwister(7)
            ye, yp = rand(rng, 1:2, 60), rand(rng, 1:2, 200)
            E = [figura_reparametrizada(c, σ, rng) for c in ye]
            P = [figura_reparametrizada(c, σ, rng) for c in yp]
            acierto(d) = mean(ye[argmin(@view d[:, j])] == yp[j] for j in eachindex(yp))
            clasificar_dtw() = [dtw(a, b) for a in E, b in P]
            function clasificar_sig()
                SE = reduce(hcat, [signatura4(c[1, :], c[2, :]) .* peso for c in E])
                SP = reduce(hcat, [signatura4(c[1, :], c[2, :]) .* peso for c in P])
                [norm(@view(SE[:, i]) - @view(SP[:, j])) for i in axes(SE, 2), j in axes(SP, 2)]
            end
            dtw(E[1], P[1]); clasificar_sig()
            td = @elapsed(Dd = clasificar_dtw())
            ts = minimum(@elapsed(clasificar_sig()) for _ in 1:5)
            Dict("sigma" => σ, "dtw" => acierto(Dd), "sig" => acierto(clasificar_sig()), "veces" => td / ts)
        end

        # 5. Velocidad N^{-1/2} del índice de Jaccard (i.i.d. y Markov AR(1))
        cargas = collect(range(0.2, 0.95; length=15))
        Ns = [500, 1000, 2000, 4000, 8000]
        pares = [(i, j) for i in 1:15 for j in i+1:15]
        J0 = [jaccard_limite(√(cargas[i] * cargas[j]), 0.1) for (i, j) in pares]
        ar1(rng, n, φ) = (x = randn(rng, n); for t in 2:n; x[t] = φ * x[t-1] + √(1 - φ^2) * x[t]; end; x)
        velocidad = map((("independientes", 0.0), ("Markov", 0.7))) do (nombre, φ)
            ecm = map(Ns) do N
                E = zeros(length(pares), 150)
                Threads.@threads for r in 1:150
                    rng = MersenneTwister(10^4 * N + r)
                    z = ar1(rng, N, φ)
                    D = [mejores(√c * z + √(1 - c) * ar1(rng, N, φ), 0.1) for c in cargas]
                    E[:, r] = [jaccard_de(D[i], D[j]) for (i, j) in pares] - J0
                end
                sqrt(mean(abs2, E))
            end
            Dict("nombre" => nombre, "Ns" => Ns, "ecm" => ecm, "pend" => cov(log.(Ns), log.(ecm)) / var(log.(Ns)))
        end

        # 6. Cobertura del bootstrap de bloques móviles frente a bootstrap i.i.d. ingenuo
        N_b, φ_b, ρ_b, b_len, R_rep = 1000, 0.8, 0.5, 40, 600
        J0_b = jaccard_limite(ρ_b, 0.1)
        dentro = zeros(Bool, 2, R_rep)
        Threads.@threads for r in 1:R_rep
            rng = MersenneTwister(4 * 10^6 + r)
            x, y = randn(rng), randn(rng)
            s = zeros(N_b, 2)
            for t in 1:N_b
                x = φ_b * x + √(1 - φ_b^2) * randn(rng)
                y = φ_b * y + √(1 - φ_b^2) * randn(rng)
                s[t, 1] = x
                s[t, 2] = ρ_b * x + √(1 - ρ_b^2) * y
            end
            J_sub(idx) = jaccard_de(mejores(s[idx, 1], 0.1), mejores(s[idx, 2], 0.1))
            j_hat = J_sub(1:N_b)
            ingenuo = [J_sub(rand(rng, 1:N_b, N_b)) for _ in 1:200]
            bloque = [J_sub(reduce(vcat, [(k = rand(rng, 1:N_b-b_len+1); k:k+b_len-1) for _ in 1:N_b÷b_len])) for _ in 1:200]
            dentro[1, r] = abs(j_hat - J0_b) <= 1.96std(ingenuo)
            dentro[2, r] = abs(j_hat - J0_b) <= 1.96std(bloque)
        end
        cobertura = vec(mean(dentro; dims=2))

        res = Dict(
            "paridad"     => paridad,
            "umbral_giro" => umbral_giro,
            "ventaja"     => ventaja,
            "costo_dtw"   => costo_dtw,
            "velocidad"   => velocidad,
            "cobertura"   => cobertura,
        )
        open(ruta * ".tmp", "w") do io; JSON.print(io, res); end
        mv(ruta * ".tmp", ruta; force=true)
    end
    d = JSON.parsefile(ruta)
    (
        paridad     = [(nombre=x["nombre"], auc=Float64.(x["auc"])) for x in d["paridad"]],
        umbral_giro = [(nombre=x["nombre"], Ts=Float64.(x["Ts"]), a75=Float64.(x["a75"]), pend=Float64(x["pend"])) for x in d["umbral_giro"]],
        ventaja     = [(a=Float64(x["a"]), clasico=Float64(x["clasico"]), signatura=Float64(x["signatura"])) for x in d["ventaja"]],
        costo_dtw   = [(σ=Float64(x["sigma"]), dtw=Float64(x["dtw"]), sig=Float64(x["sig"]), veces=Float64(x["veces"])) for x in d["costo_dtw"]],
        velocidad   = [(nombre=x["nombre"], Ns=Int.(x["Ns"]), ecm=Float64.(x["ecm"]), pend=Float64(x["pend"])) for x in d["velocidad"]],
        cobertura   = Float64.(d["cobertura"]),
    )
end
