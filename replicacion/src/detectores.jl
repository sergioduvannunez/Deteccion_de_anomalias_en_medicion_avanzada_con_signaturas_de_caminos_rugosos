# ==============================================================================
# src/detectores.jl
# Implementación completa y autocontenida en Julia de las 7 anomalías sintéticas,
# las 5 vistas (magnitud y signatura), los 25 detectores no supervisados y el
# protocolo de evaluación con presupuesto fijo (AR = 0.10) y corte de Fiedler.
# ==============================================================================

const TIPOS = ["PartialBypass", "SuddenDrop", "Smoothing", "FlipSchedule", "SpikeEvent", "FlatLine", "SyntheticNoise"]
const VISIBLES = ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise"]

const CLASICOS = [
    "RobustZMAD", "PCAT2Q", "KDE", "GMM", "KMeans", "HDBSCAN", "LOF",
    "OPTICS", "IForest", "OCSVM", "Autoencoder", "RobustPCA", "Conformal",
]
const DE_FORMA = [
    n for d in 2:4 for n in ("SigKernel_d$d", "SigMaHaKNN_d$(d)_k3", "SigMaHaKNN_d$(d)_k10", "SigMaHaKNN_d$(d)_k20")
]
const DETECTORES = vcat(CLASICOS, DE_FORMA)
const DETECTOR = Dict(d => i for (i, d) in enumerate(DETECTORES))
const TIPO = Dict(t => i for (i, t) in enumerate(TIPOS))

"""
    anomalia(tipo, w, rng)

Aplica una de las siete perturbaciones físicas de pérdida no técnica o falla de telemedida
sobre una ventana semanal cruda `w` (`L = 168` lecturas horarias en Wh).
Las tres primeras (`PartialBypass`, `SuddenDrop`, `Smoothing`) pertenecen al grupo afín
creciente `w ↦ a w + b(w) 1` con `a > 0`, invariante bajo normalización mín–máx.
"""
function anomalia(tipo, w, rng)
    u(a, b) = a + (b - a) * rand(rng)
    if     tipo == "PartialBypass"; return u(0.30, 0.60) .* w
    elseif tipo == "SuddenDrop";    return u(0.05, 0.15) .* w
    elseif tipo == "Smoothing";     β = u(0.10, 0.35); return β .* w .+ (1 - β) * mean(w)
    elseif tipo == "FlipSchedule";  return vec(circshift(reshape(w, 24, 7), (12, 0)))
    elseif tipo == "SyntheticNoise"
        δ = u(0.30, 0.60)
        return max.(0.0, w .+ δ * std(w; corrected=false) .* randn(rng, length(w)))
    end
    v = copy(w)
    if tipo == "FlatLine"
        d = rand(rng, 12:48); i = rand(rng, 1:168-d)
        v[i:i+d-1] .= mean(w) * u(0.0, 0.10)
    elseif tipo == "SpikeEvent"
        d = rand(rng, 1:6); i = 24 * rand(rng, 0:6) + rand(rng, 1:24-d)
        v[i:i+d-1] .*= u(4.0, 12.0)
    end
    v
end

"Genera `M = ⌊⌊0.05 N⌋ / 7⌋` ventanas sintéticas por cada uno de los 7 tipos de anomalía."
function inyectar(W, semilla=42)
    rng = MersenneTwister(semilla)
    N = size(W, 2)
    M = fld(floor(Int, 0.05N), 7)
    Dict(t => reduce(hcat, [Float32.(anomalia(t, Float64.(W[:, rand(rng, 1:N)]), rng)) for _ in 1:M]) for t in TIPOS)
end

# --- Vistas de entrada: aug (170D), pca (10D) y sig{2,3,4} (6D, 14D, 30D) ---

struct Escala
    centro::Vector{Float64}
    ancho::Vector{Float64}
end

"Escalado robusto por coordenada mediante mediana y rango intercuartílico."
function Escala(X::AbstractMatrix)
    F = size(X, 1)
    c, a = zeros(F), zeros(F)
    Threads.@threads for i in 1:F
        q = quantile(X[i, :], (0.25, 0.50, 0.75))
        c[i] = q[2]
        a[i] = q[3] - q[1]
    end
    Escala(c, ifelse.(a .== 0, 1.0, a))
end
(e::Escala)(X) = (X .- e.centro) ./ e.ancho

struct CP
    μ::Vector{Float64}
    V::Matrix{Float64}
end

"Proyección ortogonal sobre las `k` primeras componentes principales empíricas."
function CP(X::AbstractMatrix, k)
    μ = vec(mean(X; dims=2))
    Z = X .- μ
    E = eigen(Symmetric(Z * Z' ./ (size(X, 2) - 1)))
    CP(μ, E.vectors[:, end:-1:max(1, end-k+1)])
end
(p::CP)(X) = p.V' * (X .- p.μ)

magnitudes(W) = (X = Float64.(W); vcat(X, log1p.(sum(X; dims=1)), log1p.(maximum(X; dims=1))))

struct Vistas
    esc::Escala
    cp::CP
    escp::Escala
end

function Vistas(W::AbstractMatrix)
    e = Escala(magnitudes(W))
    f = e(magnitudes(W))[1:end-2, :]
    p = CP(f, 10)
    Vistas(e, p, Escala(p(f)))
end

function (v::Vistas)(W)
    aug = v.esc(magnitudes(W))
    S = signaturas(W)
    (aug=aug, pca=v.escp(v.cp(aug[1:end-2, :])), sig2=S[1:6, :], sig3=S[1:14, :], sig4=S)
end

# --- Utilidades matriciales y búsqueda espacial k-NN ---

muestra(rng, X, n) = X[:, randperm(rng, size(X, 2))[1:min(n, size(X, 2))]]
dist2(Q, B) = max.(sum(abs2, B; dims=1)' .+ sum(abs2, Q; dims=1) .- 2 .* (B' * Q), 0.0)

function vecinos(B, Q, k)
    A = KDTree(B; leafsize=20)
    D = Matrix{Float64}(undef, k, size(Q, 2))
    I = Matrix{Int}(undef, k, size(Q, 2))
    Threads.@threads for j in axes(Q, 2)
        i, d = knn(A, Q[:, j], k)
        o = sortperm(d)
        I[:, j] = i[o]
        D[:, j] = d[o]
    end
    I, D
end

function porcolumnas(f, X; lote=2000)
    y = Vector{Float64}(undef, size(X, 2))
    trozos = collect(Iterators.partition(axes(X, 2), lote))
    Threads.@threads for r in trozos
        y[r] = f(X[:, r])
    end
    y
end

logsumexp(v) = (m = maximum(v); m + log(sum(x -> exp(x - m), v)))

# --- Familia A: Estadísticos (RobustZMAD, PCAT2Q, KDE, GMM) ---

function zmad(X)
    med = vec(median(X; dims=2))
    mad = vec(median(abs.(X .- med); dims=2)) .+ 1e-10
    Q -> vec(maximum(abs.(Q .- med) ./ mad; dims=1))
end

function t2(X)
    μ = vec(mean(X; dims=2))
    P = inv(cov(X') + 1e-8I)
    Q -> (Z = Q .- μ; vec(sum(Z .* (P * Z); dims=1)))
end

function kde(X, rng)
    d, N = size(X)
    h = N^(-1 / (d + 4))
    B = muestra(rng, X, 5000)
    Q -> porcolumnas(q -> [-logsumexp(c) for c in eachcol(dist2(q, B) ./ (-2h^2))], Q)
end

function kmedias(X, K, rng; reinicios=4, iters=100)
    d, n = size(X)
    mejor = (Inf, X[:, 1:K], ones(Int, n))
    for _ in 1:reinicios
        C = X[:, [rand(rng, 1:n)]]
        D = vec(sum(abs2, X .- C; dims=1))
        for _ in 2:K
            i = searchsortedfirst(cumsum(D), rand(rng) * sum(D))
            c = X[:, min(i, n)]
            C = hcat(C, c)
            D = min.(D, vec(sum(abs2, X .- c; dims=1)))
        end
        z = ones(Int, n)
        m = fill(Inf, n)
        for _ in 1:iters
            Threads.@threads for r in collect(Iterators.partition(1:n, 5000))
                D2 = dist2(X[:, r], C)
                for (s, i) in enumerate(r)
                    m[i], z[i] = findmin(@view D2[:, s])
                end
            end
            N_acc = zeros(d, K)
            c_cnt = zeros(K)
            for i in 1:n
                @views N_acc[:, z[i]] .+= X[:, i]
                c_cnt[z[i]] += 1
            end
            Cn = ifelse.(c_cnt' .> 0, N_acc ./ max.(c_cnt', 1), C)
            quieto = maximum(abs, Cn - C) < 1e-4
            C = Cn
            quieto && break
        end
        sum(m) < mejor[1] && (mejor = (sum(m), C, z))
    end
    mejor[2], mejor[3], mejor[1]
end

function em(X, K, rng; iters=300, tol=1e-3)
    d, n = size(X)
    C, z = kmedias(X, K, rng; reinicios=1)
    R = zeros(K, n)
    for i in 1:n; R[z[i], i] = 1.0; end
    πk = zeros(K); μ = zeros(d, K); Ls = Vector{Any}(undef, K)
    previo = -Inf; ll = -Inf
    logp(Q) = reduce(vcat, [begin
        Z = Ls[k] \ (Q .- μ[:, k])
        (log(πk[k]) - logdet(Ls[k]) - d / 2 * log(2pi)) .- 0.5 .* sum(abs2, Z; dims=1)
    end for k in 1:K])
    for _ in 1:iters
        nk = vec(sum(R; dims=2)) .+ 10eps()
        πk = nk ./ n
        μ = (X * R') ./ nk'
        for k in 1:K
            Z = (X .- μ[:, k]) .* sqrt.(R[k, :])'
            Ls[k] = cholesky(Symmetric(Z * Z' ./ nk[k] + 1e-6I)).L
        end
        P = logp(X)
        m = [logsumexp(c) for c in eachcol(P)]
        R = exp.(P .- m')
        ll = mean(m)
        abs(ll - previo) < tol && break
        previo = ll
    end
    (f = Q -> [-logsumexp(c) for c in eachcol(logp(Q))],
     loglik = ll * n,
     params = K * (1 + d + d * (d + 1) ÷ 2) - 1)
end

function gmm(X, rng)
    S = muestra(rng, X, 10_000)
    S5 = CP(Escala(S)(S), 5)(Escala(S)(S))
    bic = [(m = em(S5, K, rng; iters=100); -2m.loglik + m.params * log(size(S5, 2))) for K in 2:10]
    m = em(muestra(rng, X, 10_000), argmin(bic) + 1, rng)
    Q -> porcolumnas(m.f, Q)
end

# --- Familia B: Agrupamiento y densidad local (KMeans, HDBSCAN, OPTICS, LOF) ---

function kmeansdet(X, rng)
    S = CP(Escala(X)(X), 5)(Escala(X)(X))
    w = [kmedias(S, K, rng)[3] for K in 2:15]
    y = (w .- w[end]) ./ (w[1] - w[end])
    K = argmax(abs.(y .- (1 .- (0:13) ./ 13))) + 1
    C = kmedias(X, K, rng; reinicios=10)[1]
    Q -> porcolumnas(q -> sqrt.(vec(minimum(dist2(q, C); dims=1))), Q)
end

function hdbscan_nucleo(B, mcs, ms)
    n = size(B, 2)
    D = sqrt.(dist2(B, B))
    nuc = zeros(n)
    Threads.@threads for i in 1:n
        nuc[i] = partialsort(D[:, i], ms)
    end
    dentro = falses(n); dentro[1] = true
    mejor = max.(D[:, 1], nuc, nuc[1])
    desde = ones(Int, n)
    aristas = Tuple{Float64,Int,Int}[]
    for _ in 1:n-1
        j = 0; m = Inf
        for i in 1:n
            if !dentro[i] && mejor[i] < m; m = mejor[i]; j = i; end
        end
        push!(aristas, (m, desde[j], j))
        dentro[j] = true
        for i in 1:n
            v = max(D[i, j], nuc[i], nuc[j])
            if !dentro[i] && v < mejor[i]; mejor[i] = v; desde[i] = j; end
        end
    end
    sort!(aristas)
    padre = collect(1:2n-1); izq = zeros(Int, 2n-1); der = zeros(Int, 2n-1)
    alt = zeros(2n-1); tam = ones(Int, 2n-1)
    raiz(i) = (while padre[i] != i; padre[i] = padre[padre[i]]; i = padre[i]; end; i)
    for (s, (d, a, b)) in enumerate(aristas)
        ra, rb = raiz(a), raiz(b); v = n + s
        padre[ra] = v; padre[rb] = v
        izq[v], der[v], alt[v], tam[v] = ra, rb, d, tam[ra] + tam[rb]
    end
    hojas(v) = v <= n ? [v] : (p = [v]; h = Int[]; while !isempty(p); u = pop!(p); u <= n ? push!(h, u) : append!(p, (izq[u], der[u])); end; h)
    function grupo(v, λ0)
        est = 0.0; u = v
        while true
            u <= n && return est, hojas(v)
            λ = 1 / max(alt[u], 1e-300); a, b = izq[u], der[u]
            if tam[a] >= mcs && tam[b] >= mcs
                est += (λ - λ0) * tam[u]
                ea, ha = grupo(a, λ); eb, hb = grupo(b, λ)
                return ea + eb > est ? (ea + eb, vcat(ha, hb)) : (est, hojas(v))
            elseif tam[a] < mcs && tam[b] < mcs
                return est + (λ - λ0) * tam[u], hojas(v)
            end
            chico, u = tam[a] < mcs ? (a, b) : (b, a)
            est += (λ - λ0) * tam[chico]
        end
    end
    u = 2n - 1
    while u > n && !(tam[izq[u]] >= mcs && tam[der[u]] >= mcs)
        u = tam[izq[u]] >= mcs ? izq[u] : (tam[der[u]] >= mcs ? der[u] : 0)
        u == 0 && return Int[]
    end
    u <= n && return Int[]
    λ = 1 / alt[u]
    vcat(grupo(izq[u], λ)[2], grupo(der[u], λ)[2])
end

function hdbscandet(X, rng)
    B = muestra(rng, X, 10_000)
    mcs = max(5, size(X, 2) ÷ 50)
    s = mcs * 2 > size(B, 2) ? Int[] : hdbscan_nucleo(B, mcs, max(3, mcs ÷ 3))
    length(s) >= 5 && (B = B[:, s])
    Q -> vec(mean(vecinos(B, Q, 5)[2]; dims=1))
end

opticsdet(X, rng) = (B = muestra(rng, X, 3000); Q -> vec(vecinos(B, Q, 1)[2]))

function lof(X, rng)
    B0 = muestra(rng, X, 10_000)
    p = CP(B0, 20); B = p(B0); n = size(B, 2)
    k = clamp(isqrt(size(X, 2)), 5, n - 1)
    cerca(d) = (i = partialsortperm(d, 1:k); (i, sqrt.(d[i])))
    I_nn = zeros(Int, k, n); Dk = zeros(k, n)
    Threads.@threads for r in collect(Iterators.partition(1:n, 500))
        D = dist2(B[:, r], B)
        for (s, i) in enumerate(r)
            D[i, s] = Inf
            I_nn[:, i], Dk[:, i] = cerca(@view D[:, s])
        end
    end
    kd = Dk[k, :]
    lrd = [1 / (mean(max.(Dk[:, i], kd[I_nn[:, i]])) + 1e-10) for i in 1:n]
    Q -> porcolumnas(p(Q); lote=500) do q
        map(eachcol(dist2(q, B))) do d
            i, r = cerca(d)
            mean(lrd[i]) * (mean(max.(r, kd[i])) + 1e-10)
        end
    end
end

# --- Familia C: Aprendizaje automático (IForest, OCSVM, Autoencoder) ---

struct NodoArbol
    col::Int32
    corte::Float64
    izq::Int32
    der::Int32
    largo::Float64
end

cmed(n) = n <= 1 ? 0.0 : n == 2 ? 1.0 : 2 * (log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

function bosque(X, rng; T=200)
    N = size(X, 2)
    ψ = min(N, N < 2000 ? 256 : N < 10000 ? 512 : 1024)
    tope = ceil(Int, log2(ψ))
    function arbol()
        nodos = NodoArbol[]
        function crecer(idx, e)
            push!(nodos, NodoArbol(0, 0.0, 0, 0, e + cmed(length(idx))))
            v = length(nodos)
            (e >= tope || length(idx) <= 1) && return v
            for _ in 1:size(X, 1)
                c = rand(rng, axes(X, 1))
                a, b = extrema(@view X[c, idx])
                a == b && continue
                s = a + (b - a) * rand(rng)
                L = [i for i in idx if X[c, i] <= s]
                R = [i for i in idx if X[c, i] > s]
                l = crecer(L, e + 1); r = crecer(R, e + 1)
                nodos[v] = NodoArbol(c, s, l, r, 0.0)
                break
            end
            v
        end
        crecer(randperm(rng, N)[1:ψ], 0)
        nodos
    end
    A = [arbol() for _ in 1:T]
    Q -> porcolumnas(Q) do q
        map(axes(q, 2)) do j
            h = 0.0
            @inbounds for a in A
                v = 1
                while a[v].col != 0
                    v = q[a[v].col, j] <= a[v].corte ? a[v].izq : a[v].der
                end
                h += a[v].largo
            end
            2.0^(-h / T / cmed(ψ))
        end
    end
end

function unaclase(K, ν; tol=1e-3, iters=200_000)
    n = size(K, 1)
    α = zeros(n)
    m = ν * n
    α[1:floor(Int, m)] .= 1.0
    floor(Int, m) < n && (α[floor(Int, m)+1] = m - floor(m))
    g = K * α
    for _ in 1:iters
        i = 0; j = 0; gi = Inf; gj = -Inf
        @inbounds for t in 1:n
            α[t] < 1 && g[t] < gi && (gi = g[t]; i = t)
            α[t] > 0 && g[t] > gj && (gj = g[t]; j = t)
        end
        gj - gi < tol && break
        δ = min((gj - gi) / max(K[i, i] + K[j, j] - 2K[i, j], 1e-12), 1 - α[i], α[j])
        α[i] += δ; α[j] -= δ
        @inbounds @simd for t in 1:n
            g[t] += δ * (K[t, i] - K[t, j])
        end
    end
    α
end

function ocsvm(X, rng)
    med = vec(median(X; dims=2))
    A = abs.(X .- med)
    mad = vec(median(A; dims=2)) .+ 1e-10
    ν = clamp(mean(vec(maximum(A; dims=1)) ./ maximum(mad) .> 3.5), 0.02, 0.15)
    B = muestra(rng, X, 3000)
    γ = 1 / (size(X, 1) * var(B; corrected=false))
    α = unaclase(exp.(-γ .* dist2(B, B)), ν)
    s = α .> 1e-8; Bs, αs = B[:, s], α[s]
    Q -> porcolumnas(q -> -vec(αs' * exp.(-γ .* dist2(q, Bs))), Q)
end

function autocodificador(X, rng; épocas=100, η=5f-3, lote=512)
    e = Escala(X)
    prep(Q) = Float32.(clamp.(e(Q), -8, 8))
    Z = prep(muestra(rng, X, 20_000))
    F, n = size(Z)
    cap = [F, min(64, F), min(8, F), min(64, F), F]
    P = Any[]
    for l in 1:4
        a = Float32(1 / sqrt(cap[l]))
        push!(P, a .* (2 .* rand(rng, Float32, cap[l+1], cap[l]) .- 1),
                 a .* (2 .* rand(rng, Float32, cap[l+1]) .- 1))
    end
    m = [zero(p) for p in P]; v = [zero(p) for p in P]
    t = 0; b1, b2 = 0.9f0, 0.999f0
    adelante(q) = (a = [q]; for l in 1:4; h = P[2l-1] * a[end] .+ P[2l]; push!(a, l < 4 ? tanh.(h) : h); end; a)
    for _ in 1:épocas, r in Iterators.partition(randperm(rng, n), lote)
        q = Z[:, r]; a = adelante(q); δ = 2f0 .* (a[5] .- q) ./ length(q); t += 1
        for l in 4:-1:1
            gW = δ * a[l]'; gb = vec(sum(δ; dims=2))
            l > 1 && (δ = (P[2l-1]' * δ) .* (1 .- a[l] .^ 2))
            for (i, g) in ((2l - 1, gW), (2l, gb))
                m[i] .= b1 .* m[i] .+ (1 - b1) .* g
                v[i] .= b2 .* v[i] .+ (1 - b2) .* g .^ 2
                P[i] .-= η .* (m[i] ./ (1 - b1^t)) ./ (sqrt.(v[i] ./ (1 - b2^t)) .+ 1f-8)
            end
        end
    end
    Q -> (q = prep(Q); Float64.(vec(mean(abs2, adelante(q)[5] .- q; dims=1))))
end

# --- Familia D: Alternativos robustos y conformales (RobustPCA, Conformal) ---

residuo(p, X) = (Z = X .- p.μ; sqrt.(max.(vec(sum(abs2, Z; dims=1) .- sum(abs2, p.V' * Z; dims=1)), 0.0)))

function pcarobusto(X)
    r = residuo(CP(X, 5), X)
    c = 2.5median(r) + 1e-10
    μ = mean(X; dims=2)
    p = CP((X .- μ) .* min.(1.0, c ./ max.(r, 1e-300))' .+ μ, 5)
    Q -> residuo(p, Q)
end

function conformal(X, rng)
    e = Escala(X)
    p = CP(e(muestra(rng, X, 10_000)), 20)
    B = p(e(muestra(rng, X, 10_000)))
    n = size(B, 2)
    k = max(5, floor(Int, 2log2(size(X, 2))))
    kesimo(q, kk) = [sqrt(partialsort(d, kk)) for d in eachcol(dist2(q, B))]
    cal = sort(porcolumnas(q -> kesimo(q, k + 1), B; lote=500))
    Q -> [1 - (1 + n - searchsortedfirst(cal, a) + 1) / (n + 1)
          for a in porcolumnas(q -> kesimo(q, k), p(e(Q)); lote=500)]
end

# --- Familia E: Detectores sobre la signatura truncada (SigKernel, SigMaHaKNN) ---

function sigkernel(X, rng)
    u(Z) = Z ./ (sqrt.(sum(abs2, Z; dims=1)) .+ 1e-10)
    B = u(muestra(rng, X, 3000))
    c = B * unaclase(B'B, 0.05)
    Q -> -vec(c' * u(Q))
end

"""
    sigmaha(X, rng; ks=(3, 10, 20), λ=1e-4, base=200_000)

Distancia de Mahalanobis local sobre signaturas (variante local de la norma de varianza
de Shao et al., 2020): `s(z) = [(z - μ̂_k)ᵀ (Σ̂_k + λ I)⁻¹ (z - μ̂_k)]^{1/2}`.
Si `z` pertenece a la base `B`, la proyección ortogonal en `1_k^⊥` acota `s(z) ≤ (k-1)/√k`.
"""
function sigmaha(X, rng; ks=(3, 10, 20), λ=1e-4, base=200_000)
    B = size(X, 2) > base ? muestra(rng, X, base) : X
    D = size(B, 1)
    p = D > 15 ? CP(B, 15) : nothing
    red(Z) = p === nothing ? Z : p(Z)
    A = KDTree(red(B); leafsize=20)
    kmax = maximum(ks)
    function (Q)
        R = red(Q)
        s = Matrix{Float64}(undef, length(ks), size(Q, 2))
        Threads.@threads for j in axes(Q, 2)
            i, d = knn(A, R[:, j], kmax)
            i = i[sortperm(d)]
            for (a, k) in enumerate(ks)
                V = B[:, @view i[1:k]]
                μ = mean(V; dims=2)
                V .-= μ
                z = Q[:, j] .- vec(μ)
                C = cholesky!(Symmetric(V * V' ./ (k - 1) + λ * I))
                s[a, j] = sqrt(dot(z, C \ z))
            end
        end
        s
    end
end

# --- Ajuste conjunto de los 25 detectores y protocolo de evaluación ---

function ajustar(W; semilla=42, tope=200_000, base=200_000, aviso=false)
    rng = MersenneTwister(semilla)
    N = size(W, 2)
    X = N > tope ? W[:, sort(randperm(rng, N)[1:tope])] : W[:, :]
    vis = Vistas(X)
    v = vis(X)
    f = Dict{String,Any}()
    t(n, g) = (s = @elapsed(f[n] = g()); aviso && (println("  ajuste ", rpad(n, 12), round(s; digits=1), " s"); flush(stdout)))
    t("RobustZMAD", () -> zmad(v.aug));          t("PCAT2Q", () -> t2(v.pca))
    t("KDE", () -> kde(v.pca, rng));             t("GMM", () -> gmm(v.pca, rng))
    t("KMeans", () -> kmeansdet(v.pca, rng));    t("HDBSCAN", () -> hdbscandet(v.pca, rng))
    t("LOF", () -> lof(v.aug, rng));             t("OPTICS", () -> opticsdet(v.pca, rng))
    t("IForest", () -> bosque(v.aug, rng));      t("OCSVM", () -> ocsvm(v.aug, rng))
    t("Autoencoder", () -> autocodificador(v.aug, rng)); t("RobustPCA", () -> pcarobusto(v.aug))
    t("Conformal", () -> conformal(v.aug, rng))
    for d in 2:4
        t("SigKernel_d$d", () -> sigkernel(v[Symbol(:sig, d)], rng))
        t("SigMaHaKNN_d$d", () -> sigmaha(v[Symbol(:sig, d)], rng; base))
    end
    vista = Dict(
        "RobustZMAD"=>:aug, "PCAT2Q"=>:pca, "KDE"=>:pca, "GMM"=>:pca,
        "KMeans"=>:pca, "HDBSCAN"=>:pca, "LOF"=>:aug, "OPTICS"=>:pca,
        "IForest"=>:aug, "OCSVM"=>:aug, "Autoencoder"=>:aug, "RobustPCA"=>:aug, "Conformal"=>:aug,
    )
    costo = Dict{String,Float64}()
    function puntuar(Q; lote=25_000)
        P = Matrix{Float32}(undef, 25, size(Q, 2))
        for r in Iterators.partition(axes(Q, 2), lote)
            u = vis(Q[:, r])
            for (i, n) in enumerate(CLASICOS)
                costo[n] = get(costo, n, 0.0) + @elapsed(P[i, r] = f[n](u[vista[n]]))
            end
            for d in 2:4
                a = 14 + 4(d - 2)
                s = u[Symbol(:sig, d)]
                P[a, r] = f["SigKernel_d$d"](s)
                costo["d$d"] = get(costo, "d$d", 0.0) + @elapsed(P[a+1:a+3, r] = f["SigMaHaKNN_d$d"](s))
            end
        end
        P
    end
    puntuar, costo
end

filas_bit(A) = [BitVector(r) for r in eachrow(A)]

function jaccard(A)
    f = filas_bit(A)
    [(i = dot(a, b); u = sum(a) + sum(b) - i; u > 0 ? i / u : 0.0) for a in f, b in f]
end

union_par(A) = (f = filas_bit(A); [(sum(a) + sum(b) - dot(a, b)) / size(A, 2) for a in f, b in f])

"""
    evaluar(P, S)

Calibra el umbral `τ = Q_{0.90}` por detector sobre las puntuaciones `P` (`25 × N`) de la
referencia, mide `AR`, `DR` por tipo sobre `S[tipo]` (`25 × M`), calcula las 8 matrices
de Jaccard (`25 × 25`) sobre las ventanas sintéticas y evalúa la unión a `Q_{0.95}`.
"""
function evaluar(P, S)
    τ   = [quantile(r, 0.90) for r in eachrow(P)]
    τ95 = [quantile(r, 0.95) for r in eachrow(P)]
    A = Dict(t => S[t] .> τ for t in TIPOS)
    J = Dict(t => jaccard(A[t]) for t in TIPOS)
    J["general"] = jaccard(reduce(hcat, [A[t] for t in TIPOS]))
    (
        AR      = vec(mean(P .> τ; dims=2)),
        DR      = Dict(t => vec(mean(A[t]; dims=2)) for t in TIPOS),
        J       = J,
        union95 = Dict("referencia" => union_par(P .> τ95), (t => union_par(S[t] .> τ95) for t in TIPOS)...),
    )
end

function replicar(W; semilla=42)
    inj = inyectar(W, semilla)
    puntuar, costo = ajustar(W; semilla=semilla + 1)
    P = puntuar(W)
    S = Dict(t => puntuar(inj[t]) for t in TIPOS)
    merge(evaluar(P, S), (N=size(W, 2), M=size(inj["FlatLine"], 2), costo=costo))
end

# --- Métricas espectrales, bloques, d de Cohen y resúmenes de tablas ---

function bloques(M)
    c, s = 1:13, 14:25
    fuera(r) = mean(M[i, j] for i in r, j in r if i != j)
    (CC=fuera(c), SS=fuera(s), CS=mean(M[c, s]))
end

function cohen(a, b)
    a = filter(isfinite, a); b = filter(isfinite, b)
    na, nb = length(a), length(b)
    (mean(a) - mean(b)) / sqrt(((na - 1) * var(a) + (nb - 1) * var(b)) / (na + nb - 2))
end

"""
    espectro(J)

Corte espectral de Fiedler sobre el laplaciano simétrico normalizado `L_sym = I - D^{-1/2} W D^{-1/2}`
de `W = J - diag(J)`, excluyendo del porcentaje de acierto los nodos aislados (`d_i = 0`,
sin co-alertas con ningún otro detector), junto con `λ₂` y la modularidad `Q` de Newman.
"""
function espectro(J)
    W = J - Diagonal(J)
    d = vec(sum(W; dims=2))
    s = ifelse.(d .> 0, d, 1.0)
    e = eigen(Symmetric(I - W ./ sqrt.(s * s')))
    forma = 1:25 .> 13
    c = d .> 0
    a = mean((e.vectors[c, 2] .> 0) .== forma[c])
    misma = forma .== forma'
    (acierto=max(a, 1 - a), λ2=e.values[2], Q=sum((W - d * d' ./ sum(d)) .* misma) / sum(d), aislados=count(.!c))
end

function fila_jaccard(R, t)
    dr = t == "general" ? vec(mean(R.DR; dims=2)) : R.DR[:, TIPO[t]]
    b = bloques(R.J[t])
    ind = mean(jaccard_ind(x, y) for x in dr[1:13], y in dr[14:25])
    (; b.CC, b.SS, b.CS, ind, cociente=b.CS / ind, λ2=espectro(R.J[t]).λ2)
end

tasa(R, d, t) = R.DR[DETECTOR[d], TIPO[t]]
dr_vis(R) = vec(mean(R.DR[:, [TIPO[t] for t in VISIBLES]]; dims=2))
z2(a, b, n) = (p = (a + b) / 2; abs(a - b) / sqrt(2p * (1 - p) / n))

function calibracion(R)
    c = vec(R.DR[14:25, 1:3])
    ee = sqrt(0.09 / R.M)
    (; ee, minimo=minimum(c), maximo=maximum(c), media=mean(c), z=maximum(abs, c .- 0.1) / ee)
end
