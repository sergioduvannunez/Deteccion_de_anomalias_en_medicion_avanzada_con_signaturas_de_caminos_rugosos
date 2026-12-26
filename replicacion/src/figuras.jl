# ==============================================================================
# src/figuras.jl
# Visualizaciones científicas intuitivas del cuaderno público:
# incluye diagramas geométricos para cada demostración (símplex de Chen,
# paridad temporal y núcleo impar 1-2t, elipsoide local de SigMaHaKNN y
# presupuesto L de la unión en el plano de cuantiles de la cópula).
# ==============================================================================

function fig_lectura()
    p = plot(xlims=(0, 10.95), ylims=(0, 3.8), axis=false, ticks=false, legend=false, size=(740, 260))
    function caja(x, y, a, l1, l2, c)
        plot!(p, Shape(x .+ [0, a, a, 0], y .+ [0, 0, 1.05, 1.05]), c=c, fillalpha=0.13, lc=c, lw=1.6)
        annotate!(p, [(x + a / 2, y + 0.68, text(l1, 9, :black)), (x + a / 2, y + 0.30, text(l2, 7, :gray30))])
    end
    caja(0.05, 1.35, 2.20, "Ventana AMI w", "168 lecturas horarias (Wh)", :gray45)
    caja(2.75, 2.40, 2.30, "Magnitud R_mag(w)", "aug (170D) y pca (10D)", MAG)
    caja(2.75, 0.30, 2.30, "Forma R_for(w)", "x̃ ∈ [0,1] y signatura S_n", FOR)
    caja(5.55, 2.40, 1.95, "13 detectores", "familias A–D (AR=0.10)", MAG)
    caja(5.55, 0.30, 1.95, "12 detectores", "familia E (AR=0.10)", FOR)
    caja(8.05, 2.40, 2.75, "Mapa de detección", "ceguera G_R y DR por falla", VERDE)
    caja(8.05, 0.30, 2.75, "Foso de Jaccard", "cola de cópula C y bloques", VERDE)
    for (a, b, c, d) in ((2.25, 1.98, 2.75, 2.85), (2.25, 1.72, 2.75, 0.85),
                         (5.05, 2.92, 5.55, 2.92), (5.05, 0.82, 5.55, 0.82),
                         (7.50, 2.92, 8.05, 2.92), (7.50, 0.82, 8.05, 0.82),
                         (7.50, 2.52, 8.05, 1.15), (7.50, 1.15, 8.05, 2.52))
        plot!(p, [a, c], [b, d], arrow=true, c=:gray45, lw=1.3)
    end
    p
end

function fig_idea()
    w = semana(MersenneTwister(3))
    t = 0:167
    p = plot(t, w, c=MAG, lw=1.6, label="consumo real w(t)", ylabel="Wh", title="(a) Magnitud: cambia con una derivación w ↦ 0.45 w", legend=:topright)
    plot!(p, t, 0.45w, c=:gray55, lw=1.6, ls=:dash, label="con 55 % desviado (0.45 w)")
    q = plot(t, normalizar(w), c=FOR, lw=2.8, label="forma original x̃(t)", ylabel="x̃ ∈ [0, 1]", xlabel="hora de la semana (0 a 167)", title="(b) Forma mín–máx: invariancia exacta ante a w + b (a > 0)", legend=:topright)
    plot!(q, t, normalizar(0.45w), c=:black, lw=1.4, ls=:dot, label="forma con 55 % desviado (idéntica)")
    plot(p, q, layout=(2, 1), size=(720, 410), bottom_margin=4Plots.mm)
end

function fig_umbral()
    x = -4:0.02:5
    φ(z, μ) = exp(-(z - μ)^2 / 2) / √(2π)
    τ = cuantil_normal(0.9)
    casos = (("Ceguera exacta (T ∈ G_R)", 0.0), ("Detección (DR > AR)", 1.5), ("Anti-detección (DR < AR)", -1.2))
    P = map(casos) do (n, μ)
        p = plot(x, φ.(x, 0.0), c=:gray50, lw=2, label="referencia s(W)", title="$n\nDR = $(r3(Φ(μ - τ))) vs AR = 0.10", yticks=false, xlabel="puntuación s", ylims=(0, 0.55))
        z = τ:0.02:5
        plot!(p, z, φ.(z, μ), fillrange=0, fillalpha=0.35, c=ROJO, lw=0, label="")
        plot!(p, x, φ.(x, μ), c=ROJO, lw=2, ls=μ == 0 ? :dash : :solid, label="alteradas s(TW)")
        vline!(p, [τ], c=:black, lw=1.5, label="τ = Q₀.₉₀")
    end
    plot(P..., layout=(1, 3), size=(740, 275), titlefontsize=8, legend=:topleft, legendfontsize=6, bottom_margin=4Plots.mm)
end

"NUEVA FIGURA: Partición geométrica del 2-símplex Δ₂ = {0 < u₁ < u₂ < 1} en la demostración de la identidad de Chen."
function fig_chen_simplex()
    c = 0.55
    t = range(0, 1; length=49)
    x = normalizar(@. 0.25 + exp(-((t - 0.30) / 0.12)^2) + 0.8exp(-((t - 0.78) / 0.10)^2))
    ic = findfirst(>=(c), t)

    p1 = plot(t[1:ic], x[1:ic], c=MAG, lw=3, label="tramo Y en [0, c]", xlabel="tiempo t", ylabel="x̃(t)",
              title="(a) Concatenación X = Y * Z en t = c", ylims=(-0.05, 1.12), legend=:topleft)
    plot!(p1, t[ic:end], x[ic:end], c=FOR, lw=3, label="tramo Z en [c, 1]")
    vline!(p1, [c], c=:black, ls=:dash, lw=1.3, label="corte c = $c")
    scatter!(p1, [t[ic]], [x[ic]], c=:black, ms=4, label="")

    p2 = plot(xlims=(-0.04, 1.06), ylims=(-0.04, 1.06), aspect_ratio=1, xlabel="primer instante u₁", ylabel="segundo instante u₂",
              title="(b) Partición de Δ₂ = {0 < u₁ < u₂ < 1}", legend=:bottomright, legendfontsize=7)
    plot!(p2, Shape([0, 1, 1, 0], [0, 0, 1, 1]), fillalpha=0.0, lc=:gray75, ls=:dot, label="")
    # Triángulo inferior: 0 < u1 < u2 < c -> S_2(Y)
    plot!(p2, Shape([0.0, c, 0.0], [0.0, c, c]), c=MAG, fillalpha=0.28, lc=MAG, lw=1.5, label="Δ₂[0,c]  →  S₂(Y)")
    # Rectángulo cruzado: 0 < u1 < c < u2 < 1 -> S_1(Y) ⊗ S_1(Z) (Fubini)
    plot!(p2, Shape([0.0, c, c, 0.0], [c, c, 1.0, 1.0]), c=VERDE, fillalpha=0.26, lc=VERDE, lw=1.5, label="[0,c]×[c,1]  →  S₁(Y) ⊗ S₁(Z)")
    # Triángulo superior: c < u1 < u2 < 1 -> S_2(Z)
    plot!(p2, Shape([c, 1.0, c], [c, 1.0, 1.0]), c=FOR, fillalpha=0.30, lc=FOR, lw=1.5, label="Δ₂[c,1]  →  S₂(Z)")
    plot!(p2, [0, 1], [0, 1], c=:black, lw=1.5, label="diagonal u₁ = u₂ (medida nula)")
    annotate!(p2, [
        (0.20, 0.40, text("S₂(Y)", 8, MAG)),
        (0.27, 0.78, text("Fubini:\nS₁(Y) ⊗ S₁(Z)", 8, VERDE)),
        (0.73, 0.89, text("S₂(Z)", 8, FOR)),
    ])
    plot(p1, p2, layout=(1, 2), size=(740, 330), titlefontsize=9, bottom_margin=5Plots.mm)
end

function fig_caminos()
    casos = (("Primero avanza t, después sube x", [0, 1, 1], [0, 0, 1], MAG),
             ("Primero sube x, después avanza t", [0, 0, 1], [0, 1, 1], FOR))
    P = map(casos) do (n, u, v, c)
        S = signatura4(u, v)
        p = plot([0, 1], [0, 1], fillrange=v[2], c=c, fillalpha=0.16, lw=0, label="")
        plot!(p, [0, 1], [0, 1], c=:gray50, ls=:dash, label="cuerda")
        plot!(p, u, v, c=c, lw=3, arrow=true, label="camino", xlabel="canal 1", ylabel="canal 2",
              title="$n\nS¹² = $(S[4]),  S²¹ = $(S[5]),  Área Lévy = $((S[4] - S[5]) / 2)",
              xlims=(-0.1, 1.15), ylims=(-0.1, 1.15), aspect_ratio=1, legend=:bottomright, legendfontsize=7)
    end
    plot(P..., size=(720, 320), titlefontsize=8)
end

function fig_treinta()
    a, b = semana(MersenneTwister(3)), semana(MersenneTwister(12))
    peso = vcat(fill(1, 2), fill(2, 4), fill(6, 8), fill(24, 16))
    s(w) = signatura4(normalizar(w)) .* peso
    p = plot(xlabel="las 30 coordenadas de la signatura truncada, agrupadas por nivel k", ylabel="k! · S_k",
             title="Invariancia afín de la huella: w y 0.45 w tienen idéntica signatura",
             legend=:outertop, legend_columns=3, size=(720, 340),
             xticks=([1.5, 4.5, 10.5, 22.5], ["nivel 1 (2)", "nivel 2 (4)", "nivel 3 (8)", "nivel 4 (16)"]))
    vline!(p, [2.5, 6.5, 14.5], c=:gray80, label="")
    scatter!(p, 1:30, s(a), c=MAG, ms=7, msw=0, label="semana A")
    scatter!(p, 1:30, s(0.45a), c=:gold, msc=:black, msw=0.5, ms=3.5, label="0.45 × semana A (coincide)")
    scatter!(p, 1:30, s(b), c=FOR, m=:diamond, ms=5, msw=0, label="semana B (otra forma)")
end

function fig_area()
    h = 0:23
    t = range(0, 1; length=24)
    casos = (("Pico breve sobre cuerda baja (Aᵗˣ < 0)", @. 0.1 + exp(-((h - 19) / 1.5)^2)),
             ("Valle breve bajo cuerda alta (Aᵗˣ > 0)", @. 1 - 0.9exp(-((h - 4) / 2.0)^2)))
    P = map(casos) do (n, w)
        x = normalizar(w); S = signatura4(x)
        c = @. x[1] + (x[end] - x[1]) * t
        m = S[5] + x[1]
        p = plot(t, c, fillrange=x, fillalpha=0.25, c=FOR, lw=0, label="área cuerda − perfil")
        plot!(p, t, x, c=FOR, lw=2.2, label="perfil x̃(t)")
        plot!(p, t, c, c=:black, ls=:dash, label="cuerda inicio–final")
        hline!(p, [m], c=MAG, ls=:dot, lw=2, label="factor relativo m = ∫x̃ dt",
               title="$n\nm = $(r3(m)),  Aᵗˣ = ½(x̃₀+x̃₁)−m = $(r3((S[4] - S[5]) / 2))",
               xlabel="tiempo normalizado t ∈ [0, 1]", ylims=(-0.05, 1.48))
    end
    plot(P..., size=(740, 305), titlefontsize=8, legendfontsize=6, legend=:topleft, bottom_margin=4Plots.mm)
end

function fig_reconstruccion()
    x = normalizar(semana(MersenneTwister(8))[1:24])
    v = range(0, 1; length=24)
    p = plot(0:23, x, c=:black, lw=2.4, label="perfil diario original x̃(t)", xlabel="hora del día", ylabel="x̃(t)",
             title="Teorema de Stone–Weierstrass: reconstrucción L² con los momentos Sˣᵗ⋯ᵗ")
    for (n, c) in ((4, FOR), (10, VERDE), (20, MAG))
        B = Matrix(qr([(2s - 1)^j for s in v, j in 0:n-2]).Q)
        pr = B * (B' * x)
        plot!(p, 0:23, pr, c=c, lw=1.8, label="nivel n = $n (error L² rel. $(r3(norm(x - pr) / norm(x))))")
    end
    p
end

"NUEVA FIGURA: Por qué Aᵗˣ es par bajo inversión temporal en (t, x̃) mientras que Sˣᵗᵗ en el nivel 3 es impar."
function fig_paridad_tiempo()
    t = range(0, 1; length=201)
    x = normalizar(@. exp(-((t - 0.78) / 0.10)^2) + 0.25exp(-((t - 0.25) / 0.08)^2))
    x[end] = x[1]
    xr = reverse(x)
    ker = @. 1.0 - 2.0 * t
    pal = ["t", "x", "tt", "tx", "xt", "xx", "ttt", "ttx", "txt", "txx", "xtt", "xtx", "xxt", "xxx"]
    d = signatura4(x)[1:14] - signatura4(xr)[1:14]

    p1 = plot(t, x, fillrange=x[1], fillalpha=0.18, c=FOR, lw=2.2, label="original x̃(t) (pico tarde)",
              xlabel="t ∈ [0, 1]", ylabel="x̃", title="(a) Niveles 1–2: m y Aᵗˣ no cambian al invertir", legend=:topleft, legendfontsize=6, ylims=(-0.05, 1.28))
    plot!(p1, t, xr, fillrange=x[1], fillalpha=0.15, c=MAG, lw=2.0, ls=:dash, label="invertido x̃(1−t) (pico temprano)")

    p2 = plot(t, (x .- x[1]) .* ker, fillrange=0, fillalpha=0.28, c=FOR, lw=2, label="(x̃(t)−x̃₀)(1−2t) < 0",
              xlabel="t ∈ [0, 1]", ylabel="integrando de ΔSˣᵗᵗ", title="(b) Núcleo impar (1−2t) del nivel 3", legend=:topleft, legendfontsize=6, ylims=(-0.75, 0.75))
    plot!(p2, t, (xr .- x[1]) .* ker, fillrange=0, fillalpha=0.22, c=MAG, lw=1.8, ls=:dash, label="al invertir: cambia de signo (> 0)")
    plot!(p2, t, 0.5 .* ker, c=:black, ls=:dot, lw=1.3, label="peso ½(1−2t)")
    hline!(p2, [0.0], c=:gray50, label="")

    p3 = bar(1:14, d, c=vcat(fill(MAG, 6), fill(FOR, 8)), lw=0, label="",
             title="(c) Diferencia S(x̃) − S(x̃∘R) término a término: nula en niveles 1 y 2, activa en el nivel 3",
             xticks=(1:14, pal), ylabel="ΔS", xlabel="coordenadas hasta nivel 3 (niveles 1–2 a la izquierda de la línea | nivel 3 a la derecha)")
    vline!(p3, [6.5], c=:black, ls=:dash, lw=1.5, label="")

    plot(p1, p2, p3, layout=@layout([a b; c{0.44h}]), size=(740, 470), titlefontsize=9, bottom_margin=5Plots.mm)
end

function fig_giro()
    acum(X, Y) = vcat(0.0, cumsum((X[1:end-1] .* diff(Y) .- Y[1:end-1] .* diff(X)) ./ 2))
    r(a, s) = difusion(parabola, a, 40.0, MersenneTwister(s))
    c = Dict(2.0 => MAG, -2.0 => FOR)
    cam(a, n) = (Z = r(a, 7); plot(Z[1][1:400], Z[2][1:400], c=c[a], lw=1, label="", title=n, aspect_ratio=1, xlabel="X_t", ylabel="Y_t"))
    h = plot(title="Densidad estacionaria marginal: idéntica", yticks=false, xlabel="X_t")
    for a in (2.0, -2.0)
        stephist!(h, reduce(vcat, [r(a, s)[1] for s in 1:60]), bins=-4:0.2:4, normalize=:pdf, c=c[a], lw=2, label=a > 0 ? "giro +a" : "giro −a")
    end
    A = plot(title="Área de Lévy 2D acumulada: signo opuesto", xlabel="tiempo t", legend=:topleft)
    for a in (2.0, -2.0), s in 1:6
        plot!(A, 0:0.02:39.98, acum(r(a, s)...), c=c[a], lw=1.3, label=s == 1 ? (a > 0 ? "giro +a" : "giro −a") : "")
    end
    plot(cam(2.0, "Difusión con deriva +a (antihoraria)"), cam(-2.0, "Difusión con deriva −a (horaria)"), h, A, layout=(2, 2), size=(720, 540), titlefontsize=9)
end

function fig_paridad(sim)
    p = plot(ylabel="AUC ROC (P_a frente a P_{-a})", ylims=(0.4, 1.03), xticks=(1:3, [c.nombre for c in sim.paridad]),
             title="Teorema de Paridad: 12 rasgos pares ciegos (AUC = ½) vs área de Lévy 2D impar", legend=:right)
    for (i, c) in enumerate(sim.paridad)
        scatter!(p, i .+ range(-0.25, 0.25; length=12), c.auc[1:12], c=MAG, ms=4.5, label=i == 1 ? "12 rasgos g-pares (I_φ(0) = 0)" : "")
        scatter!(p, [i], [c.auc[13]], c=FOR, ms=8, m=:diamond, label=i == 1 ? "área de Lévy 2D (g-impar)" : "")
    end
    hline!(p, [0.5], c=:gray50, ls=:dash, label="azar (AUC = 0.50)")
end

function fig_umbral_giro(sim)
    p = plot(xscale=:log10, yscale=:log10, xlabel="horizonte de observación T", ylabel="intensidad mínima detectable a₀.₇₅",
             title="Escalamiento asintótico de rasgos impares: a asymp T⁻¹/²",
             xticks=([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"]),
             yticks=([0.1, 0.2, 0.4], ["0.1", "0.2", "0.4"]))
    for (u, c) in zip(sim.umbral_giro, (MAG, FOR))
        plot!(p, u.Ts, u.a75, m=:circle, lw=2, c=c, label="$(u.nombre): pendiente $(round(u.pend; digits=2))")
    end
    T = sim.umbral_giro[1].Ts
    plot!(p, T, sim.umbral_giro[1].a75[1] .* sqrt.(T[1] ./ T), c=:gray45, ls=:dash, lw=1.6, label="teoría T⁻¹/² (pendiente −0.50)")
end

function fig_esquina()
    rng = MersenneTwister(2); n = 1500; q = cuantil_normal(0.9)
    x, e = randn(rng, n), randn(rng, n)
    o = (; ms=1.8, msw=0, label="")
    P = map((0.0, 0.5, 0.95)) do ρ
        y = ρ .* x .+ √(1 - ρ^2) .* e
        A, B = x .> q, y .> q
        u, d = xor.(A, B), A .& B
        p = scatter(x, y; c=:gray82, title="ρ = $ρ  →  J = $(r3(jaccard_limite(ρ, 0.1)))", xlabel="s_A", ylabel=ρ == 0 ? "s_B" : "", aspect_ratio=1, lims=(-3.6, 3.6), o...)
        scatter!(p, x[u], y[u]; c=:goldenrod, o...)
        scatter!(p, x[d], y[d]; c=ROJO, o...)
        vline!(p, [q], c=:black, label=""); hline!(p, [q], c=:black, label="")
    end
    ρs = 0:0.01:0.99
    k = plot(ρs, jaccard_limite.(ρs, 0.1), c=ROJO, lw=2.2, label="límite exacto J(ρ) en p = 0.10", xlabel="correlación ρ de la cópula gaussiana", ylabel="J", legend=:topleft)
    hline!(k, [jaccard_ind(0.1, 0.1)], c=:gray45, ls=:dash, label="independencia J_ind = 1/19 ≈ 0.053")
    plot(P..., k, layout=@layout([a b c; d{0.42h}]), size=(740, 520), titlefontsize=9)
end

function fig_velocidad(sim)
    p = plot(xscale=:log10, yscale=:log10, xlabel="número de ventanas N", ylabel="ECM(J_N − J)",
             title="Convergencia O(N⁻¹/²) bajo mezcla β",
             xticks=(sim.velocidad[1].Ns, string.(sim.velocidad[1].Ns)),
             yticks=([0.01, 0.02, 0.04], ["0.01", "0.02", "0.04"]), legend=:bottomleft)
    for (v, c) in zip(sim.velocidad, (MAG, FOR))
        plot!(p, v.Ns, v.ecm, m=:circle, lw=2, c=c, label="$(v.nombre): pend. $(round(v.pend; digits=2))")
    end
    N = sim.velocidad[1].Ns
    plot!(p, N, 0.9sim.velocidad[1].ecm[1] .* sqrt.(N[1] ./ N), c=:gray45, ls=:dash, label="pendiente −0.50")
    q = bar(["bootstrap i.i.d.", "bloques móviles"], 100 .* sim.cobertura, c=[:gray68, VERDE], lw=0, label="",
            ylims=(70, 100), title="Cobertura empírica del IC 95 % (%)")
    hline!(q, [95], c=:black, ls=:dash, label="nominal 95 %", legend=:topleft)
    plot(p, q, size=(740, 300), titlefontsize=9, bottom_margin=4Plots.mm)
end

function fig_frechet()
    a = 10 .^ (-3:0.01:0); b = 0.1
    p = plot(a, min.(a, b) ./ max.(a, b), fillrange=max.(a .+ b .- 1, 0) ./ min.(1, a .+ b), fillalpha=0.16, c=MAG, lw=0,
             label="región factible Fréchet–Hoeffding", xscale=:log10, xlabel="tasa de detección a = DR_k(s_A) del detector de magnitud",
             ylabel="J_k", title="Foso forzado cuando el otro detector es ciego (b = 0.10)",
             xticks=([0.001, 0.002, 0.01, 0.023, 0.1, 1], ["0.001", "0.002", "0.01", "0.023", "0.1", "1"]), legend=:topleft)
    plot!(p, a, min.(a, b) ./ max.(a, b), c=MAG, lw=2.2, label="cota superior min(a,b)/max(a,b)")
    plot!(p, a, jaccard_ind.(a, b), c=:gray45, ls=:dash, lw=2, label="independencia J_ind(a, 0.10)")
    vline!(p, [0.002, 0.023], c=ROJO, ls=:dot, lw=1.6, label="SuddenDrop (0.0020) y PartialBypass (0.023)")
end

function fig_medidor(semanas; title="Consumo horario de un medidor (Wh)")
    X = reshape(semanas, 24, :)
    heatmap(1:size(X, 2), 0:23, X, c=cgrad([:white, FOR, MAG]), clims=(0, quantile(vec(X), 0.99)),
            xlabel="día del año (semanas consecutivas de 2023)", ylabel="hora del día",
            title=title, size=(720, 280), yticks=0:6:23, bottom_margin=4Plots.mm)
end

function fig_semanas(carga, ref)
    t = [carga["ventanas"][m] for m in MESES] ./ 1000
    r = Float64.(ref.repetidas["por_mes"]) ./ 1000
    p = bar(1:11, t, c=MAG, lw=0, label="semanas válidas del archivo mensual", xticks=(1:11, first.(MESES, 3)),
            ylabel="miles de semanas", title="Ventanas semanales por archivo mensual y solapamiento entre cortes", legend=:topleft, size=(720, 300))
    bar!(p, 1:11, r, c=:goldenrod, fillstyle=:/, lw=0, label="semanas ya presentes en el corte anterior (446 100)")
end

function fig_anomalias(ref)
    w = ref.semana_ejemplo
    P = reduce(vcat, map(TIPOS) do t
        a = anomalia(t, w, MersenneTwister(1))
        c = t in TIPOS[1:3] ? MAG : FOR
        o = (; label="", xticks=0:24:168, tickfontsize=6)
        p = plot(w; c=:gray70, title="$t — magnitud (Wh)", o...); plot!(p, a; c, lw=1.4, label="")
        q = plot(normalizar(w); c=:gray70, title="$t — forma normalizada x̃", ylims=(-0.05, 1.05), o...); plot!(q, normalizar(a); c, lw=1.4, label="")
        [p, q]
    end)
    plot(P..., layout=(7, 2), size=(740, 860), titlefontsize=8)
end

function fig_representaciones(ref)
    w = reshape(ref.semana_ejemplo, :, 1)
    v = Vistas(ref.semanas_base)(w)
    o = (; label="", tickfontsize=6)
    P = [
        plot(w; c=:gray40, title="1. Ventana cruda w (Wh)", o...),
        plot(v.aug[1:168]; c=MAG, title="2a. Vista aug (escalado IQR)", o...),
        bar(vec(v.pca); c=MAG, lw=0, title="3a. Vista pca (10 comp.)", o...),
        plot(w; c=:gray40, title="1. Ventana cruda w (Wh)", o...),
        plot(normalizar(vec(w)); c=FOR, title="2b. Camino normalizado x̃ ∈ [0,1]", o...),
        bar(vec(v.sig4) .* vcat(fill(1, 2), fill(2, 4), fill(6, 8), fill(24, 16)); c=FOR, lw=0, title="3b. Signatura sig4 (30 coord. × k!)", o...),
    ]
    plot(P..., layout=(2, 3), size=(740, 340), titlefontsize=8)
end

function fig_detectores()
    rng = MersenneTwister(4)
    nube(a, b) = hcat([0.5, 0.5] .* randn(rng, 2, a), [3.0, 1.5] .+ [0.35, 0.9] .* randn(rng, 2, b))
    X, X2 = nube(350, 250), nube(1400, 1000)
    g = h = -2.5:0.12:5.0
    Q = reduce(hcat, [[a, b] for b in h for a in g])
    F = (
        "RobustZMAD" => zmad(X), "PCAT2Q (Mahalanobis global)" => t2(X), "KDE" => kde(X, rng),
        "GMM (BIC)" => gmm(X, rng), "KMeans" => kmeansdet(X, rng), "OPTICS (1-NN submuestra)" => opticsdet(X, rng),
        "IForest" => bosque(X, rng), "OCSVM" => ocsvm(X, rng), "SigMaHaKNN (k = 20)" => (f = sigmaha(X, rng; ks=(20,)); Z -> vec(f(Z))),
    )
    P = map(collect(F)) do (n, f)
        z = reshape(f(Q) .> quantile(vec(f(X2)), 0.9), length(g), length(h))'
        p = heatmap(g, h, Float64.(z), c=cgrad([:white, colorant"#f2c4bf"]), clims=(0, 1), colorbar=false, title=n, ticks=false)
        scatter!(p, X[1, :], X[2, :], c=:gray30, ms=1.3, msw=0, label="", lims=(-2.5, 5.0))
    end
    plot(P..., layout=(3, 3), size=(720, 640), titlefontsize=8)
end

"NUEVA FIGURA: Intuición geométrica 2D de por qué un punto dentro de la base estira su propio elipsoide local en SigMaHaKNN."
function fig_geometria_maha()
    elipse(μ, Σ, r) = begin
        θ = range(0, 2π; length=160)
        E = eigen(Symmetric(Σ))
        pts = μ .+ E.vectors * ( Diagonal(sqrt.(max.(E.values, 1e-9))) * (r .* permutedims(hcat(cos.(θ), sin.(θ)))) )
        pts[1, :], pts[2, :]
    end
    # Caso 1: z dentro de la base (k = 3: z = v1 junto a v2, v3 cercanos)
    v2, v3, v4 = [0.0, 0.2], [0.3, -0.25], [-0.25, -0.15]
    z = [2.4, 1.3]
    V_in = hcat(z, v2, v3)
    μ_in = vec(mean(V_in; dims=2))
    Σ_in = (V_in .- μ_in) * (V_in .- μ_in)' ./ 2 + 1e-3I
    s_in = sqrt(dot(z - μ_in, Σ_in \ (z - μ_in)))

    V_out = hcat(v2, v3, v4)
    μ_out = vec(mean(V_out; dims=2))
    Σ_out = (V_out .- μ_out) * (V_out .- μ_out)' ./ 2 + 1e-3I
    s_out = sqrt(dot(z - μ_out, Σ_out \ (z - μ_out)))

    r_tope = 2 / √3
    ex1, ey1 = elipse(μ_in, Σ_in, r_tope)
    p1 = plot(ex1, ey1, fill=(0, 0.14, FOR), c=FOR, lw=2, label="elipse radio (k−1)/√k = 1.155",
              xlims=(-1.0, 3.1), ylims=(-1.1, 2.1), aspect_ratio=1,
              title="(a) z ∈ Base (k = 3): s(z) = $(r3(s_in)) ≤ 1.155", legend=:topleft, legendfontsize=7)
    scatter!(p1, [v2[1], v3[1]], [v2[2], v3[2]], c=MAG, ms=6, label="otros 2 vecinos")
    scatter!(p1, [z[1]], [z[2]], c=ROJO, m=:star5, ms=9, label="z es su propio vecino")
    scatter!(p1, [μ_in[1]], [μ_in[2]], c=:black, m=:xcross, ms=6, label="media μ̂₃ arrastrada")

    ex2, ey2 = elipse(μ_out, Σ_out, r_tope)
    ex2b, ey2b = elipse(μ_out, Σ_out, 3.0)
    p2 = plot(ex2, ey2, fill=(0, 0.18, MAG), c=MAG, lw=2, label="elipse radio 1.155",
              xlims=(-1.0, 3.1), ylims=(-1.1, 2.1), aspect_ratio=1,
              title="(b) z ∉ Base (k = 3): s(z) = $(round(s_out; digits=1)) ≫ 1.155", legend=:topleft, legendfontsize=7)
    plot!(p2, ex2b, ey2b, c=MAG, ls=:dash, lw=1.3, label="elipse radio 3.0")
    scatter!(p2, [v2[1], v3[1], v4[1]], [v2[2], v3[2], v4[2]], c=MAG, ms=6, label="3 vecinos de la base")
    scatter!(p2, [z[1]], [z[2]], c=ROJO, m=:star5, ms=9, label="z externo (sin tope)")
    scatter!(p2, [μ_out[1]], [μ_out[2]], c=:black, m=:xcross, ms=6, label="media μ̂₃ estable")

    plot(p1, p2, layout=(1, 2), size=(740, 320), titlefontsize=9, bottom_margin=4Plots.mm)
end

function fig_cercania(ref, replica)
    paneles = map((("annual", "Modo anual (N = 3.48 M)"), ("monthly_Enero", "Enero (N = 318 349)"))) do (m, nombre)
        a, b = ref.publicado[m].DR, replica[m].DR
        p = plot([0, 0.45], [0, 0.45], c=:gray50, ls=:dash, label="identidad", xlabel="DR publicada", ylabel="DR réplica en Julia",
                 title="$nombre: r = $(round(cor(vec(a), vec(b)); digits=4))", aspect_ratio=1, legend=:topleft)
        scatter!(p, vec(a[1:13, :]), vec(b[1:13, :]), c=MAG, ms=3.5, msw=0, label="magnitud (13×7)")
        scatter!(p, vec(a[14:25, :]), vec(b[14:25, :]), c=FOR, ms=3.5, msw=0, label="forma (12×7)")
    end
    plot(paneles..., size=(700, 340))
end

function fig_calibracion(ref, replica)
    p = plot(title="P1 verificada: 36 celdas de forma ante anomalías afines en los 13 modos",
             ylabel="DR", xticks=(1:13, replace.(MODOS, "monthly_" => "")), xrotation=45,
             legend=:outertop, legend_columns=3, size=(720, 380), bottom_margin=8Plots.mm)
    for (i, m) in enumerate(MODOS)
        ee = sqrt(0.09 / ref.publicado[m].M)
        plot!(p, [i, i], [0.1 - 3ee, 0.1 + 3ee], c=:gray80, lw=14, label=i == 1 ? "0.10 ± 3 e.e. binomial" : "")
        scatter!(p, fill(i - 0.12, 36), vec(ref.publicado[m].DR[14:25, 1:3]), c=:black, ms=2.2, msw=0, label=i == 1 ? "publicado" : "")
        scatter!(p, fill(i + 0.12, 36), vec(replica[m].DR[14:25, 1:3]), c=FOR, ms=2.2, msw=0, label=i == 1 ? "réplica Julia" : "")
    end
    hline!(p, [0.10], c=:gray45, ls=:dash, label="")
    p
end

function fig_huella(ref)
    p = plot(ylabel="desplazamiento relativo ρₖ", title="Huella en la signatura por nivel k: nula en Clase I, creciente en tipos visibles",
             xticks=(1:7, TIPOS), xtickfontsize=8, legend=:topright, size=(740, 300), bottom_margin=3Plots.mm)
    for k in 1:4
        bar!(p, (1:7) .+ 0.2(k - 2.5), [Float64(ref.huellas[t]["media"][8+k]) for t in TIPOS],
             bar_width=0.19, lw=0, c=cgrad([:navajowhite, FOR])[k / 4], label="nivel k = $k")
    end
    p
end

function mapa_calor_dr(R, titulo)
    orden = ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise", "SuddenDrop", "PartialBypass", "Smoothing"]
    M = [tasa(R, d, t) for t in orden, d in DETECTORES]
    color = cgrad([colorant"#b3261e", colorant"#f7f7f7", colorant"#1f5fa8"], [0, 0.1 / 0.4, 1])
    p = heatmap(M, c=color, clims=(0, 0.4), yflip=true,
                xticks=(1:25, replace.(DETECTORES, "SigMaHaKNN" => "SigMaHa")), xrotation=60,
                yticks=(1:7, orden), title=titulo, tickfontsize=7)
    annotate!(p, [(j, i, text(rpad(string(round(M[i, j]; digits=2)), 4, '0')[2:4], 5, M[i, j] > 0.28 ? :white : :black)) for i in 1:7 for j in 1:25])
    vline!(p, [13.5], c=:black, lw=2, label="")
    hline!(p, [4.5], c=:black, lw=1.4, label="")
end

fig_mapas(ref, replica) = plot(
    mapa_calor_dr(ref.publicado["annual"], "Publicado — modo anual (blanco = 0.10 azar; izq. magnitud | der. forma)"),
    mapa_calor_dr(replica["annual"], "Réplica desde cero en Julia — modo anual (r = 0.9978)"),
    layout=(2, 1), size=(740, 650), bottom_margin=6Plots.mm,
)

function fig_mejores(ref, replica)
    orden = ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise", "PartialBypass", "SuddenDrop", "Smoothing"]
    m_fn(R, r) = [maximum(R.DR[r, TIPO[t]]) for t in orden]
    A, B = ref.publicado["annual"], replica["annual"]
    p = bar((1:7) .- 0.2, m_fn(A, 1:13), bar_width=0.38, c=MAG, lw=0, label="mejor de magnitud (publicado)",
            xticks=(1:7, orden), xtickfontsize=8, ylabel="DR",
            title="Territorio de cada familia en el modo anual (barras: publicado; puntos: réplica)", size=(740, 310), bottom_margin=3Plots.mm)
    bar!(p, (1:7) .+ 0.2, m_fn(A, 14:25), bar_width=0.38, c=FOR, lw=0, label="mejor de forma (publicado)")
    scatter!(p, (1:7) .- 0.2, m_fn(B, 1:13), c=:white, msc=:black, msw=0.8, ms=4.5, label="réplica")
    scatter!(p, (1:7) .+ 0.2, m_fn(B, 14:25), c=:white, msc=:black, msw=0.8, ms=4.5, label="")
    hline!(p, [0.10], c=:black, ls=:dash, label="azar (AR = 0.10)")
end

function fig_energia(ref)
    ep = ref.energia_panel
    bx, by = Float64.(ep["bins_x"]), Float64.(ep["bins_y"])
    m = Float64(ep["med_log"])
    p = bar(bx, by, bar_width=0.05, c=:gray80, lc=:gray70, lw=0.4, label="panel enero (11 494 semanas > 0)",
            xlabel="log₁₀ de la energía semanal E (Wh)", ylabel="densidad",
            title="Por qué el umbral poblacional anti-detecta las derivaciones")
    for (x, n, c) in ((m, "mediana", :black), (m + log10(0.45), "mediana × 0.45 (P15.7)", MAG), (m - 1.0, "mediana × 0.10 (P5.0)", ROJO))
        vline!(p, [x], c=c, lw=2.2, label=n)
    end
    p
end

function fig_historial(ref)
    hi = ref.historial
    hx, hy = Float64.(hi["hist_x"]), Float64.(hi["hist_y"])
    qs = Float64.(hi["q_signed"])
    p = bar(hx, hy, bar_width=2.0, c=:gray76, lc=:gray66, lw=0.3, label="632 914 pares de meses consecutivos",
            xlabel="cambio relativo de energía respecto del mes previo (%)", yticks=false,
            title="Frente al propio historial (mediana |ΔE/E| = 8.5 %), la derivación sí destaca", size=(720, 300), bottom_margin=3Plots.mm)
    vspan!(p, [-70, -40], c=ROJO, alpha=0.23, label="derivación PartialBypass (−70 % a −40 %)")
    vline!(p, qs, c=:black, ls=:dash, lw=1.5, label="rango intercuartílico mensual")
end

function calor_jaccard(J, titulo; tope=0.8)
    p = heatmap(J - Diagonal(J), c=cgrad([:white, MAG]), clims=(0, tope), yflip=true, aspect_ratio=1,
                title=titulo, xticks=false, yticks=false, colorbar=false, lims=(0.5, 25.5))
    vline!(p, [13.5], c=FOR, lw=1.6, label="")
    hline!(p, [13.5], c=FOR, lw=1.6, label="")
end

function fig_jaccard_publicado(ref)
    nombres = vcat("general", TIPOS)
    paneles = [calor_jaccard(ref.publicado["annual"].J[t], (b = bloques(ref.publicado["annual"].J[t]); "$t\nC–S = $(r3(b.CS))")) for t in nombres]
    plot(paneles..., layout=(2, 4), size=(740, 400), titlefontsize=8, plot_title="Publicado: matrices de Jaccard (25×25), modo anual", plot_titlefontsize=10)
end

function fig_jaccard_replica(replica)
    nombres = vcat("general", TIPOS)
    paneles = [calor_jaccard(replica["annual"].J[t], (b = bloques(replica["annual"].J[t]); "$t\nC–S = $(r3(b.CS))")) for t in nombres]
    plot(paneles..., layout=(2, 4), size=(740, 400), titlefontsize=8, plot_title="Réplica en Julia: matrices de Jaccard (25×25), modo anual", plot_titlefontsize=10)
end

function fig_cociente(ref, replica)
    ts = vcat("general", ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise", "PartialBypass", "SuddenDrop", "Smoothing"])
    q(X, m, t) = fila_jaccard(X[m], t).cociente
    p = plot(yscale=:log10, yticks=([0.7, 1, 1.5, 2, 3, 5], ["0.7", "1", "1.5", "2", "3", "5"]),
             xticks=(1:8, ts), xtickfontsize=8, ylabel="J / J_ind",
             title="Dependencia de cola normalizada J / J_ind (1 = independencia)", legend=:topleft, size=(740, 320), bottom_margin=3Plots.mm)
    for (i, t) in enumerate(ts)
        v = [q(ref.publicado, m, t) for m in MODOS]
        plot!(p, [i, i], collect(extrema(v)), c=:gray78, lw=9, label=i == 1 ? "rango 13 modos (publicado)" : "")
    end
    scatter!(p, 1:8, [q(ref.publicado, "annual", t) for t in ts], c=:black, ms=6, label="anual publicado")
    scatter!(p, 1:8, [q(replica, "annual", t) for t in ts], c=FOR, m=:diamond, ms=6, label="anual réplica")
    hline!(p, [1.0], c=:black, ls=:dash, label="independencia (J = J_ind)")
end

function fig_red(ref, rehecho, por_escala)
    es = ("diaria", "semanal", "mensual", "anual")
    p1 = calor_jaccard(ref.original[("semanal", "Enero")].J, "Semanal enero, sin inyección (publicado)")
    p2 = calor_jaccard(rehecho[("semanal", "Enero")].J, "Semanal enero, sin inyección (réplica)")
    p3 = plot(xticks=(1:4, collect(es)), ylabel="Jaccard medio por bloque",
              title="Bloques en las 4 escalas (línea: publicado; punto: réplica)", titlefontsize=9,
              ylims=(0, 0.65), legend=:outerright, left_margin=5Plots.mm)
    for (k, n, c) in ((:CC, "magnitud–magnitud", MAG), (:SS, "forma–forma", FOR), (:CS, "cruzado C–S", :gray40))
        a, b = por_escala(ref.original, r -> bloques(r.J)[k]), por_escala(rehecho, r -> bloques(r.J)[k])
        plot!(p3, 1:4, [a[e] for e in es], c=c, lw=2.2, label=n)
        scatter!(p3, 1:4, [b[e] for e in es], c=c, ms=5, label="")
    end
    hline!(p3, [jaccard_ind(0.1, 0.1)], c=:black, ls=:dash, label="independencia (0.053)")
    plot(p1, p2, p3, layout=@layout([a b; c]), size=(720, 560))
end

function fig_cohen(ref, rehecho)
    idx = [1, 2, 3, 4, 5, 6, 7, 11]
    f(X, k) = mean(X[("semanal", m)].d[k][idx] for m in MESES)
    P = map(((:magnitud, "Solo magnitud (6.3 %)", MAG), (:forma, "Solo forma (6.1 %)", FOR), (:consenso, "Consenso (1.7 %)", VERDE))) do (k, n, c)
        p = bar(1:8, f(ref.original, k), c=c, lw=0, label="", title=n, xticks=(1:8, DESCRIPTORES[idx]),
                xrotation=55, ylims=(-1.2, 3.2), ylabel=k == :magnitud ? "d de Cohen" : "")
        scatter!(p, 1:8, f(rehecho, k), c=:white, msc=:black, msw=0.7, ms=4, label="")
        hline!(p, [0.0], c=:black, label="")
    end
    plot(P..., layout=(1, 3), size=(740, 305), titlefontsize=9, bottom_margin=8Plots.mm)
end

function fig_base(ref)
    ce = ref.ceguera_emp
    casos = ((Float64.(ce["hist_in_k3"]), Float64.(ce["hist_out_k3"]), 3, 6.0),
             (Float64.(ce["hist_in_k20"]), Float64.(ce["hist_out_k20"]), 20, 12.0))
    P = map(casos) do (a, b, k, xm)
        B = 0:xm/55:xm
        p = histogram(a, bins=B, normalize=:pdf, c=:gray60, lw=0, alpha=0.72, label="dentro de la base B",
                      title="SigMaHaKNN con k = $k (semanas reales)", xlabel="puntuación s(z)", yticks=false)
        histogram!(p, b, bins=B, normalize=:pdf, c=FOR, lw=0, alpha=0.60, label="fuera de la base B")
        vline!(p, [(k - 1) / √k], c=:black, ls=:dash, lw=1.8, label="cota exacta (k−1)/√k = $(r3((k-1)/√k))")
    end
    plot(P..., size=(740, 285), bottom_margin=4Plots.mm)
end

function fig_asimetria(ref, replica)
    meses_y_anio = vcat("monthly_" .* MESES, "annual")
    frac(R) = min(1.0, 200_000 / R.N)
    vis(R, d) = dr_vis(R)[DETECTOR[d]]
    p = plot(xlabel="fracción f = min(1, 200 000 / N) de la referencia dentro de la base k-NN",
             ylabel="DR_vis media (4 tipos no afines)",
             title="Inflación por calibración dentro de la base (hueco: publicado; lleno: réplica)", legend=:topleft)
    for (d, n, c) in (("SigMaHaKNN_d4_k3", "SigMaHa d=4, k=3 (r = 0.99)", FOR),
                      ("SigMaHaKNN_d4_k20", "SigMaHa d=4, k=20", :goldenrod),
                      ("GMM", "GMM sin vecinos (r = −0.23)", MAG))
        scatter!(p, [frac(ref.publicado[m]) for m in meses_y_anio], [vis(ref.publicado[m], d) for m in meses_y_anio], c=:white, msc=c, ms=4.5, label="")
        scatter!(p, [frac(replica[m]) for m in meses_y_anio], [vis(replica[m], d) for m in meses_y_anio], c=c, ms=3.8, msw=0, label=n)
    end
    f = 0:0.01:0.78
    plot!(p, f, 0.1 ./ (1 .- f), c=:gray45, ls=:dash, lw=1.6, label="cota superior azar externo 0.10/(1−f)")
end

function fig_trayectoria(ref)
    tr = ref.trayectoria
    x = vec(sum(ref.promedio_anual; dims=1))[1:40]
    esc(v, α, w0) = (y = copy(v); y[w0+1:end] .*= α; y)
    p = plot(normalizar(x), c=:gray50, lw=2.2, label="sin derivación", title="(a) Forma anual promedio (40 totales semanales)",
             xlabel="semana del año", ylabel="x̃ anual", legend=:outertop)
    plot!(p, normalizar(esc(x, 0.45, 20)), c=FOR, lw=2.2, label="derivación α = 0.45 desde sem. 20")
    q = plot(title="(b) Desplazamiento medio ρ₄ según semana de inicio", xlabel="semana de inicio w₀", ylabel="ρ₄",
             legend=:outertop, legend_columns=3)
    for (α, c) in (("0.75", :goldenrod), ("0.45", FOR), ("0.1", ROJO))
        vals = Float64.(tr["curvas_400"][α])
        plot!(q, 0:4:36, vals, c=c, m=:circle, lw=1.8, ms=3.5, label="α = $α")
    end
    plot(p, q, size=(740, 310), titlefontsize=9, bottom_margin=4Plots.mm)
end

"NUEVA FIGURA: Geometría en el cuadrado de cuantiles [0,1]² del presupuesto de inspección (un detector Q₀.₉₀ vs unión Q₀.₉₅ ∪ Q₀.₉₅)."
function fig_presupuesto_union()
    p1 = plot(xlims=(0, 1.02), ylims=(0, 1.02), aspect_ratio=1, xlabel="cuantil U_mag (magnitud)", ylabel="cuantil U_for (forma)",
              title="(a) Un solo detector a Q₀.₉₀\nPresupuesto = 10.0 % (ciego al eje vertical)", legend=:bottomleft, legendfontsize=7)
    plot!(p1, Shape([0, 1, 1, 0], [0, 0, 1, 1]), fillalpha=0.04, c=:gray, lc=:gray60, label="")
    plot!(p1, Shape([0.90, 1.0, 1.0, 0.90], [0.0, 0.0, 1.0, 1.0]), c=MAG, fillalpha=0.35, lc=MAG, lw=1.5, label="alertas magnitud (10 %)")
    annotate!(p1, [(0.45, 0.96, text("← fallas de forma puras NO vistas →", 8, ROJO))])

    p2 = plot(xlims=(0, 1.02), ylims=(0, 1.02), aspect_ratio=1, xlabel="cuantil U_mag (magnitud)", ylabel="cuantil U_for (forma)",
              title="(b) Unión ortogonal Q₀.₉₅ ∪ Q₀.₉₅\nPresupuesto = 9.4 % (cubre ambos ejes)", legend=:bottomleft, legendfontsize=7)
    plot!(p2, Shape([0, 1, 1, 0], [0, 0, 1, 1]), fillalpha=0.04, c=:gray, lc=:gray60, label="")
    plot!(p2, Shape([0.95, 1.0, 1.0, 0.95], [0.0, 0.0, 0.95, 0.95]), c=MAG, fillalpha=0.35, lc=MAG, lw=1.5, label="solo magnitud (~4.4 %)")
    plot!(p2, Shape([0.0, 0.95, 0.95, 0.0], [0.95, 0.95, 1.0, 1.0]), c=FOR, fillalpha=0.38, lc=FOR, lw=1.5, label="solo forma (~4.4 %)")
    plot!(p2, Shape([0.95, 1.0, 1.0, 0.95], [0.95, 0.95, 1.0, 1.0]), c=VERDE, fillalpha=0.55, lc=VERDE, lw=1.5, label="co-alerta (~0.6 %)")

    plot(p1, p2, layout=(1, 2), size=(740, 340), titlefontsize=9, bottom_margin=4Plots.mm)
end

function fig_final(aud)
    n = [count(x -> x.via == v && x.estado == e, aud.todas) for v in aud.vias, e in aud.estados]
    nombres_vias = [Dict(VIAS_CONTRASTE)[v] for v in aud.vias]
    p = plot(xticks=(1:6, nombres_vias), xrotation=18, ylabel="afirmaciones y cifras contrastadas",
             title="Resumen global de verificación por vía ($(length(aud.todas)) comprobaciones)", legend=:topright, size=(740, 330), bottom_margin=6Plots.mm)
    base = zeros(6)
    for (j, e) in enumerate(aud.estados)
        bar!(p, 1:6, base .+ n[:, j], fillrange=copy(base), bar_width=0.58, lw=0, c=COLOR_ESTADO[e], label=e)
        base .+= n[:, j]
    end
    p
end

function fig_fiedler()
    W = [0 0.6 0.05 0.05; 0.6 0 0.05 0.05; 0.05 0.05 0 0.5; 0.05 0.05 0.5 0]
    s = vec(sum(W; dims=2))
    e = eigen(Symmetric(I - W ./ sqrt.(s * s')))
    v = e.vectors[:, 2] .* sign(e.vectors[1, 2])
    X = [(0, 1), (0, 0), (2, 1), (2, 0)]
    p = plot(axis=false, ticks=false, legend=false, title="Grafo ponderado por Jaccard W", xlims=(-0.5, 2.5), ylims=(-0.4, 1.4))
    for i in 1:4, j in i+1:4
        plot!(p, [X[i][1], X[j][1]], [X[i][2], X[j][2]], lw=14W[i, j], c=:gray60)
    end
    scatter!(p, first.(X), last.(X), ms=16, c=[val > 0 ? MAG : FOR for val in v], msw=0)
    annotate!(p, [(X[i]..., text("$i", :white, 9)) for i in 1:4])
    q = bar(1:4, v, c=[val > 0 ? MAG : FOR for val in v], lw=0, label="",
            title="Autovector de Fiedler de L_sym (λ₂ = $(r3(e.values[2])))", xticks=1:4, xlabel="nodo (detector)")
    plot(p, q, size=(680, 255), bottom_margin=4Plots.mm)
end
