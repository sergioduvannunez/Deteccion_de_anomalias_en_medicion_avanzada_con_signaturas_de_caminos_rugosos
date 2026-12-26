# ==============================================================================
# src/auditoria.jl
# Batería completa de comprobaciones cuantitativas del artículo corregido
# a través de las cinco vías: exacta, simulación, dato, recálculo y réplica.
# ==============================================================================

function construir_auditoria(carga, ref, replica, rehecho, sim)
    publicado = ref.publicado
    original  = ref.original

    # 1. Identidad de Chen y cuadratura directa
    V_chen = let
        x = normalizar(semana(MersenneTwister(5)))
        t = range(0, 1; length=168)
        S = signatura4(x)
        corte = maximum(abs, producto(signatura4(t[1:84], x[1:84]), signatura4(t[84:end], x[84:end])) - S)
        d = normalizar(semana(MersenneTwister(5))[1:24])
        directa = maximum(abs, [integral_iterada(p, d) for p in PALABRAS] - signatura4(d))
        [
            cumple("exacta", "Chen: signatura por mitades = signatura completa", "igualdad", "error $(round(corte; sigdigits=2))", corte < 1e-12),
            cumple("exacta", "30 términos frente a cuadratura de Riemann–Stieltjes", "igualdad", "error $(round(directa; sigdigits=2))", directa < 1e-5),
            verifica("exacta", "Dimensión acumulada en niveles 2, 3 y 4 (6+14+30)", "50", 6 + 14 + length(S)),
        ]
    end

    # 2. Lectura física de niveles 1 y 2
    V_fisica = let
        e = zeros(4)
        for s in 1:200
            x = normalizar(semana(MersenneTwister(s)))
            S = signatura4(x)
            m = (sum(x) - (x[1] + x[end]) / 2) / 167
            e = max.(e, abs.([S[1] - 1, S[4] + S[5] - S[1] * S[2], S[5] - (m - x[1]), (S[4] - S[5]) / 2 - ((x[1] + x[end]) / 2 - m)]))
        end
        [cumple("exacta", n, "igualdad", "error $(round(v; sigdigits=2)) en 200 semanas", v < 1e-12) for (n, v) in
         zip(("Sᵗ = 1", "Sᵗˣ + Sˣᵗ = Sᵗ Sˣ", "Sˣᵗ = m − x̃(0)", "Área de Lévy = ½(x̃(0)+x̃(1)) − m"), e)]
    end

    # 3. Orden temporal y paridad en perfiles cerrados
    V_orden = let
        h = 0:24
        x = normalizar(@. exp(-((h - 19) / 2.5)^2) + 0.3exp(-((h - 7) / 1.5)^2))
        x[end] = x[1]
        a, b = signatura4(x), signatura4(reverse(x))
        v = range(0, 1; length=25)
        d12, d3 = maximum(abs, a[1:6] - b[1:6]), maximum(abs, a[7:14] - b[7:14])
        f = (x .- x[1]) .* (1 .- 2v)
        teoria = (sum(f) - (f[1] + f[end]) / 2) / 24
        [
            cumple("exacta", "Perfil cerrado al revés: niveles 1–2 idénticos", "1e-16", "$(round(d12; sigdigits=1))", d12 < 1e-14),
            cumple("exacta", "Perfil cerrado al revés: nivel 3 distinto", "distinto", "$(r3(d3))", d3 > 1e-2),
            cumple("exacta", "ΔSˣᵗᵗ = ∫(x̃(t)−x̃₀)(1−2t)dt (cuadratura)", "igualdad", "$(r3(a[11] - b[11])) vs $(r3(teoria))", abs(a[11] - b[11] - teoria) < 2e-3),
        ]
    end

    # 4. Simulaciones de paridad, escalamiento T^{-1/2} y ventaja/costo frente a DTW
    V_paridad = let
        ruido = 3.3 * sqrt(1 / (6 * 1500))
        pares = reduce(vcat, [c.auc[1:12] for c in sim.paridad])
        ciegas = count(abs.(pares .- 0.5) .< ruido)
        [
            cumple("simulación", "Combinaciones de rasgos pares ciegas (|AUC − ½| < 3.3 e.e.)", "36 de 36", "$ciegas de 36", ciegas == 36),
            cumple("simulación", "El rasgo impar de la signatura sí detecta (se confirma el fenómeno, no el valor)", "0.85 y 0.84", join([r3(c.auc[13]) for c in sim.paridad], ", "), all(c.auc[13] > 0.75 for c in sim.paridad)),
        ]
    end

    V_umbral = [verifica("simulación", "Pendiente log-log del umbral de giro frente a T ($(u.nombre))", art, u.pend; tol=0.06)
                for (u, art) in zip(sim.umbral_giro, ("−0.52", "−0.51"))]

    V_ventaja = vcat(
        [cumple("simulación", "Ventaja de la signatura sobre el mejor de 13 rasgos clásicos (se confirma el fenómeno, no el valor)", "+0.10 a +0.13",
                join([r3(v.signatura - v.clasico) for v in sim.ventaja], ", "), all(v.signatura - v.clasico > 0.05 for v in sim.ventaja))],
        [verifica("simulación", "Exactitud DTW ($(r3(c.dtw))) menos signatura ($(r3(c.sig))), ruido bajo σ=$(c.σ)", "0.027", c.dtw - c.sig; tol=0.05)
         for c in sim.costo_dtw if c.σ <= 0.08],
        [cumple("simulación", "Con ruido alto (σ=0.12), DTW supera a la signatura truncada", "se cumple",
                "DTW $(r3(sim.costo_dtw[3].dtw)) vs Sig $(r3(sim.costo_dtw[3].sig))", sim.costo_dtw[3].dtw > sim.costo_dtw[3].sig)],
        [cumple("simulación", "Factor de aceleración de la signatura frente a DTW (se confirma el fenómeno, no el valor)", "312",
                join([round(Int, c.veces) for c in sim.costo_dtw], ", "), all(c.veces > 50 for c in sim.costo_dtw))],
    )

    # 5. Límite de Jaccard, velocidad, bootstrap y cotas de Fréchet / métrica
    V_limite = let
        rng = MersenneTwister(11)
        z = randn(rng, 10^6)
        y = 0.5z + √0.75 * randn(rng, 10^6)
        [
            verifica("exacta", "J bajo independencia, 10 % y 10 %", "0.053", jaccard_ind(0.1, 0.1)),
            verifica("exacta", "J límite de cópula gaussiana, ρ = 0.5, p = 0.1", "0.1933", jaccard_limite(0.5, 0.1)),
            verifica("simulación", "J empírico observado con 10⁶ ventanas", "0.1933", jaccard_de(mejores(z, 0.1), mejores(y, 0.1)); tol=0.002),
        ]
    end

    V_velocidad = [
        verifica("simulación", "Pendiente del error de J, ventanas independientes", "−0.50", sim.velocidad[1].pend; tol=0.05),
        verifica("simulación", "Pendiente del error de J, dependencia de Markov", "−0.47", sim.velocidad[2].pend; tol=0.05),
        verifica("simulación", "Cobertura (%) del IC 95 % con bootstrap ingenuo", "86.8", 100sim.cobertura[1]; tol=5.0),
        verifica("simulación", "Cobertura (%) del IC 95 % con bootstrap de bloques", "93.5", 100sim.cobertura[2]; tol=3.0),
    ]

    V_cotas = let
        rng = MersenneTwister(21); n = 400
        azar() = (p = rand(rng); rand(rng, n) .< p)
        fallas_cota = count(1:2000) do _
            A, B = azar(), azar(); a, b = mean(A), mean(B); a + b == 0 && return false
            !(max(a + b - 1, 0) / min(1, a + b) - 1e-12 <= jaccard_de(A, B) <= min(a, b) / max(a, b) + 1e-12)
        end
        d_j(A, B) = count(A .| B) == 0 ? 0.0 : 1 - jaccard_de(A, B)
        fallas_tri = count(_ -> (A = azar(); B = azar(); C = azar(); d_j(A, C) > d_j(A, B) + d_j(B, C) + 1e-12), 1:20_000)
        fallas_est = count(1:300) do _
            D = Symmetric(rand(rng, 25, 25)) - Diagonal(rand(rng, 25))
            D = Matrix(D - Diagonal(D))
            P = Matrix(Symmetric(0.1rand(rng, 25, 25) .- 0.05)); P -= Diagonal(P)
            maximum(abs, enlace_simple(D + P) - enlace_simple(D)) > maximum(abs, P) + 1e-12
        end
        [
            cumple("simulación", "Cotas de Fréchet–Hoeffding, 2 000 pares", "0 violaciones", "$fallas_cota violaciones", fallas_cota == 0),
            cumple("simulación", "Desigualdad triangular de d = 1 − J, 20 000 ternas", "0 violaciones", "$fallas_tri violaciones", fallas_tri == 0),
            cumple("simulación", "Estabilidad L∞ de la ultramétrica de enlace simple, 300 matrices", "se cumple", "$fallas_est violaciones", fallas_est == 0),
            verifica("exacta", "Fracción mínima (%) de alertas normales con ρ = 0.05 y p = 0.10", "50", 100 * (1 - 0.05 / 0.10)),
        ]
    end

    # 6. Datos Conjunto A y Conjunto B
    V_datos = let
        anio = carga["filas por año"]
        filas = sum(values(anio))
        f23 = anio["2023"]
        rep_d = ref.repetidas
        ex = ref.datosA_extra
        d_fn(q, a, v; tol=0.0) = verifica("dato", q, a, v; tol)
        por_mes = ["318349", "257228", "259349", "256808", "319617", "257118", "322121", "307120", "265554", "524741", "395389"]
        vcat(
            [
                d_fn("Archivos crudos Parquet", "115", ex["n_archivos"]),
                d_fn("Tamaño total en disco (GB)", "5.0", ex["gb_archivos"]; tol=0.4),
                d_fn("Filas de energía activa", "754952217", filas),
                d_fn("Medidores del Conjunto A", "67162", carga["medidores"]),
                d_fn("Cobertura global (%): horas medidas / posibles", "97.9", 100carga["horas distintas"] / (carga["medidores"] * 334 * 24)),
                d_fn("Millones de filas fechadas en 2022", "3.74", anio["2022"] / 1e6),
                d_fn("Filas con año inválido (1971–72)", "450", anio["1971"] + anio["1972"]),
                d_fn("Lecturas saturadas en 16 383 Wh", "6618", carga["saturadas"]),
                d_fn("Semanas válidas en total", "3483394", rep_d["total"]),
                d_fn("Filas repetidas dentro del mismo mes (%)", "20.1", 100carga["repetidas en el mismo archivo mensual"] / filas),
                d_fn("Filas repetidas en 2023 entre todos los archivos (%)", "29.8", 100 * (f23 - carga["horas distintas"]) / f23),
                d_fn("Semanas repetidas entre archivos mensuales", "446100", rep_d["repetidas"]),
                d_fn("Semanas repetidas (%)", "12.8", 100rep_d["repetidas"] / rep_d["total"]),
                d_fn("Semanas distintas (medidor, lunes)", "3037294", rep_d["distintas"]),
            ],
            [d_fn("Semanas de $(lowercase(m))", a, carga["ventanas"][m]) for (m, a) in zip(MESES, por_mes)],
            [
                verifica("recálculo", "Medidores con energía reactiva", "32620", ex["reactiva_med"]; tol=5.0),
                verifica("recálculo", "Cobertura de energía reactiva (%)", "46.4", ex["reactiva_cob"]),
            ],
        )
    end

    V_conjuntoB = let
        cb = ref.conjuntoB
        d_fn(q, a, v) = verifica("dato", q, a, v)
        [
            d_fn("Conjunto B: medidores en el catálogo", "46518", cb["catalogo_med"]),
            d_fn("Conjunto B: operadores en el catálogo", "5", cb["catalogo_op"]),
            d_fn("Conjunto B: filas medidor–día", "3809197", cb["filas_dia"]),
            d_fn("Conjunto B: días válidos (≥ 20 h)", "1151511", cb["dias_validos"]),
            d_fn("Conjunto B: días válidos (%)", "30.2", 100cb["dias_validos"] / cb["filas_dia"]),
            d_fn("Conjunto B: pares medidor–mes totales", "40592", cb["pares_tot"]),
            d_fn("Conjunto B: pares con ≥ 20 días válidos", "37943", cb["pares_20d"]),
            d_fn("Conjunto B: pares con perfil completo (72 valores)", "35269", cb["pares_final"]),
            d_fn("Conjunto B: puntos de medición elegibles", "28053", cb["med_final"]),
            d_fn("Conjunto B: meses elegibles por medidor", "1.26", cb["pares_final"] / cb["med_final"]),
            d_fn("Conjunto B: meses con pares elegibles", "39", cb["meses_final"]),
            d_fn("Conjunto B: operadores tras el filtro", "3", cb["op_final"]),
            d_fn("Conjunto B: pares con energía reactiva (%)", "31.1", 100cb["reactiva_fin"] / cb["pares_final"]),
        ]
    end

    # 7. Ceguera exacta empírica, cercanía réplica vs publicado y calibración P1
    V_ceguera = let
        ce = ref.ceguera_emp
        [
            cumple("exacta", "Combinaciones afines ciegas en datos reales: AUC = ½", "todas",
                   "$(ce["n_ciegas"]) de 36 (Δmáx = $(round(ce["dif_max"]; sigdigits=1)))", ce["n_ciegas"] == 36),
            cumple("exacta", "Invariancia afín en Float32: error máximo de signatura", "1.2e-5",
                   "$(round(ce["afin32"]; sigdigits=2))", ce["afin32"] < 1e-3),
            cumple("exacta", "Cota dentro de base (k−1)/√k = 1.155 para k = 3", "se cumple",
                   "máximo dentro $(r3(ce["max_in_k3"])); mediana fuera $(r3(ce["med_out_k3"]))", ce["max_in_k3"] <= 2 / √3 + 1e-9),
        ]
    end

    cercania = map(MODOS) do m
        d = abs.(publicado[m].DR - replica[m].DR)
        p = publicado[m].DR
        n = publicado[m].M
        (; m, N=(publicado[m].N, replica[m].N), M=(n, replica[m].M),
           r=cor(vec(p), vec(replica[m].DR)), media=mean(d), maximo=maximum(d),
           azar=mean(sqrt.(2 .* p .* (1 .- p) ./ n) .* √(2 / π)))
    end

    V_cercania = vcat(
        [cumple("réplica", "$(c.m): mismo N y mismo M", "$(c.N[1]) y $(c.M[1])", "$(c.N[2]) y $(c.M[2])", c.N[1] == c.N[2] && c.M[1] == c.M[2]) for c in cercania],
        [cumple("réplica", "Correlación entre las 175 tasas publicadas y replicadas (peor de 13 modos)", "> 0.98",
                string(round(minimum(c.r for c in cercania); digits=4)), minimum(c.r for c in cercania) > 0.98)],
    )

    V_calibracion = let
        art = (
            ("annual", "0.0019", "0.096", "0.101", "0.0985", "2.37"),
            ("weekly_month", "0.0042", "0.096", "0.110", "0.1005", "2.38"),
            ("monthly_Octubre", "0.0049", "0.092", "0.110", "0.1013", "1.98"),
            ("monthly_Enero", "0.0063", "0.079", "0.119", "0.0976", "3.37"),
        )
        V = Any[]
        for (m, ee, a, b, c, z) in art
            p, r = calibracion(publicado[m]), calibracion(replica[m])
            push!(V,
                verifica("recálculo", "$m: error estándar", ee, p.ee),
                verifica("recálculo", "$m: mínimo", a, p.minimo),
                verifica("recálculo", "$m: máximo", b, p.maximo),
                verifica("recálculo", "$m: media", c, p.media),
                verifica("recálculo", "$m: |z| máximo", z, p.z),
                verifica("réplica", "$m: media", c, r.media; tol=0.01),
            )
        end
        meses = [calibracion(publicado["monthly_$x"]).media for x in MESES]
        meses_r = [calibracion(replica["monthly_$x"]).media for x in MESES]
        push!(V,
            verifica("recálculo", "Meses: media más baja", "0.094", minimum(meses)),
            verifica("recálculo", "Meses: media más alta", "0.102", maximum(meses)),
            verifica("réplica", "Meses: media más baja", "0.094", minimum(meses_r); tol=0.01),
            verifica("réplica", "Meses: media más alta", "0.102", maximum(meses_r); tol=0.01),
        )
        V
    end

    # 8. Tabla de huellas (85 celdas)
    V_huella = let
        col = ("ω", "A", "m", "H", "‖S4‖", "E", "máx/media", "CV", "ρ1", "ρ2", "ρ3", "ρ4")
        art = (
            ("PartialBypass", "1.000 1.000 1.000 1.000 1.000 0.454 1.000 1.000 0 0 0 0"),
            ("SuddenDrop",    "1.000 1.000 1.000 1.000 1.000 0.099 1.000 1.000 0 0 0 0"),
            ("Smoothing",     "1.000 1.000 1.000 1.000 1.000 1.000 0.509 0.212 0 0 0 0"),
            ("FlipSchedule",  "1.010 0.154 1.001 0.985 1.117 1.000 1.000 1.000 0.26 0.65 0.92 1.22"),
            ("SpikeEvent",    "0.510 0.025 0.445 1.022 0.670 1.111 2.056 1.692 0.13 0.28 0.41 0.55"),
            ("FlatLine",      "0.703 2.035 0.924 1.159 1.459 0.772 1.272 1.634 0.03 0.23 0.47 0.74"),
            ("SyntheticNoise","1.212 0.792 1.034 0.668 0.859 0.992 1.060 1.122 0.07 0.20 0.29 0.35"),
        )
        V = Any[verifica("recálculo", "$t: $c", a, Float64(v); tol=0.02)
                for (t, s) in art for (c, a, v) in zip(col, split(s), ref.huellas[t]["media"])]
        push!(V, verifica("recálculo", "FlipSchedule: desviación típica de ρ4", "1.61", Float64(ref.huellas["FlipSchedule"]["sd4"]); tol=0.1))
        V
    end

    # 9. Mapa de detección por tipo (P4 y P5) — actualizado con 0.214 y KMeans = 0.156
    cifras_mapa(R, S) = begin
        c, f = 1:13, 14:25
        col(t) = R.DR[:, TIPO[t]]
        F, P, K, X = col("FlatLine"), col("SpikeEvent"), col("FlipSchedule"), col("SyntheticNoise")
        grupo = [DETECTOR[d] for d in ("KDE", "GMM", "HDBSCAN", "LOF", "OPTICS")]
        sk = [DETECTOR["SigKernel_d$d"] for d in 2:4]
        [
            "FlatLine: mejor de forma (SigMaHa_d4_k20)"          => ("0.320", tasa(R, "SigMaHaKNN_d4_k20", "FlatLine")),
            "FlatLine: GMM"                                      => ("0.205", tasa(R, "GMM", "FlatLine")),
            "FlatLine: densidad y agrup. local, mínimo"          => ("0.186", minimum(F[grupo])),
            "FlatLine: densidad y agrup. local, máximo"          => ("0.205", maximum(F[grupo])),
            "FlatLine: KMeans"                                   => ("0.156", tasa(R, "KMeans", "FlatLine")),
            "FlatLine: RobustZMAD"                               => ("0.091", F[1]),
            "FlatLine: SigKernel, mínimo"                        => ("0.086", minimum(F[sk])),
            "FlatLine: SigKernel, máximo"                        => ("0.087", maximum(F[sk])),
            "FlipSchedule: mejor de forma"                       => ("0.145", maximum(K[f])),
            "FlipSchedule: HDBSCAN"                              => ("0.288", tasa(R, "HDBSCAN", "FlipSchedule")),
            "SpikeEvent: RobustZMAD"                             => ("0.381", P[1]),
            "SpikeEvent: forma, mínimo"                          => ("0.030", minimum(P[f])),
            "SpikeEvent: forma, máximo"                          => ("0.036", maximum(P[f])),
            "SyntheticNoise: máximo de todos"                    => ("0.152", maximum(X)),
            "DR visible, mejor de magnitud (annual)"             => ("0.221", maximum(dr_vis(R)[c])),
            "DR visible, mejor de forma (annual)"                => ("0.143", maximum(dr_vis(R)[f])),
            "DR visible, mejor de magnitud (weekly_month)"       => ("0.214", maximum(dr_vis(S)[c])),
            "DR visible, mejor de forma (weekly_month)"          => ("0.157", maximum(dr_vis(S)[f])),
        ]
    end
    profundidad(X) = sum(tasa(X[m], "SigMaHaKNN_d4_k$k", "FlatLine") > tasa(X[m], "SigMaHaKNN_d3_k$k", "FlatLine") > tasa(X[m], "SigMaHaKNN_d2_k$k", "FlatLine") for m in MODOS for k in (3, 10, 20))
    menor_z(R) = minimum(z2(maximum(R.DR[1:13, TIPO[t]]), maximum(R.DR[14:25, TIPO[t]]), R.M) for t in ("FlatLine", "FlipSchedule", "SpikeEvent"))

    V_mapa = let
        V = Any[verifica("recálculo", q, a, v) for (q, (a, v)) in cifras_mapa(publicado["annual"], publicado["weekly_month"])]
        append!(V, [verifica("réplica", q, a, v; tol=0.02) for (q, (a, v)) in cifras_mapa(replica["annual"], replica["weekly_month"])])
        push!(V,
            verifica("recálculo", "P4: celdas con DR(d4) > DR(d3) > DR(d2) en FlatLine (de 39)", "39", profundidad(publicado)),
            verifica("réplica", "P4: celdas con DR(d4) > DR(d3) > DR(d2) en FlatLine (de 39)", "39", profundidad(replica); tol=3.0),
            verifica("recálculo", "|z| mínimo entre mejores detectores de cada familia", "29", menor_z(publicado["annual"])),
            verifica("réplica", "|z| mínimo entre mejores detectores de cada familia", "29", menor_z(replica["annual"]); tol=0.15 * 29),
            cumple("réplica", "Los 13 detectores de magnitud superan el azar en SpikeEvent", "13 de 13",
                   "$(count(>(0.1), replica["annual"].DR[1:13, TIPO["SpikeEvent"]])) de 13", all(>(0.1), replica["annual"].DR[1:13, TIPO["SpikeEvent"]])),
        )
        V
    end

    # 10. Anti-detección y distribución de energía (11 494 semanas con consumo positivo, de las 12 000 del panel)
    V_escala = let
        ep = ref.energia_panel
        clase(R, t) = mean(R.DR[1:13, TIPO[t]])
        vcat(
            [verifica("recálculo", "$t: media de los 13 de magnitud", a, clase(publicado["annual"], t))
             for (t, a) in (("SuddenDrop", "0.0020"), ("PartialBypass", "0.023"), ("Smoothing", "0.031"))],
            [verifica("réplica", "$t: media de los 13 de magnitud", a, clase(replica["annual"], t); tol=0.01)
             for (t, a) in (("SuddenDrop", "0.0020"), ("PartialBypass", "0.023"), ("Smoothing", "0.031"))],
            [
                verifica("recálculo", "Panel enero (11 494 sem. con consumo): décadas entre P1 y P99", "3.71", Float64(ep["decadas"])),
                verifica("recálculo", "Panel enero: rango intercuartílico de log₁₀E", "0.42", Float64(ep["iqr_log"])),
                verifica("recálculo", "Panel enero: percentil al que cae la mediana × 0.10", "5.0", Float64(ep["p10"])),
                verifica("recálculo", "Panel enero: percentil al que cae la mediana × 0.45", "15.7", Float64(ep["p45"])),
                verifica("recálculo", "Panel enero: semanas (%) con factor de pico > 5", "46", Float64(ep["fp5"])),
            ],
            [verifica("réplica", "Enero completo (318 349 sem.): $q", a, Float64(ref.energia_enero[k]); tol)
             for (q, a, k, tol) in (("décadas entre P1 y P99", "3.71", "decadas", 0.05), ("rango intercuartílico de log₁₀E", "0.42", "iqr_log", 0.02),
                                    ("percentil al que cae la mediana × 0.10", "5.0", "p10", 0.5), ("percentil al que cae la mediana × 0.45", "15.7", "p45", 0.5),
                                    ("semanas (%) con factor de pico > 5", "46", "fp5", 2.0))],
        )
    end

    # 11. Variación mensual sobre los 632 914 pares consecutivos con consumo positivo
    V_historial = let
        hi = ref.historial
        q = hi["q_abs_mes"]
        [
            verifica("dato", "Pares de meses consecutivos con consumo positivo", "632914", hi["n_pares"]),
            verifica("recálculo", "Cambio mensual del mismo medidor (%): mediana", "8.5", Float64(q[2])),
            verifica("recálculo", "Cambio mensual (%): cuartil inferior", "3.8", Float64(q[1])),
            verifica("recálculo", "Cambio mensual (%): cuartil superior", "17.2", Float64(q[3])),
            verifica("recálculo", "Cambio mensual descontando días del mes (%): mediana", "7.3", Float64(hi["med_abs_dia"])),
        ]
    end

    # 12. Foso de Jaccard con anomalías inyectadas (Tabla VI completa + Fiedler)
    V_bloques = let
        res_bl(X) = (
            e = [espectro(X[m].J[t]) for m in MODOS for t in vcat("general", TIPOS)];
            (n=count(x -> x.acierto == 1, e), Q=extrema(x.Q for x in e), CS=extrema(bloques(X[m].J["general"]).CS for m in MODOS))
        )
        p, r = res_bl(publicado), res_bl(replica)
        D = publicado["annual"].DR[:, TIPO["SuddenDrop"]]
        cota = mean(min(a, b) / max(a, b) for a in D[1:13], b in D[14:25])
        [
            verifica("recálculo", "Matrices (de 104) donde Fiedler recupera las familias (sin nodos aislados)", "104", p.n),
            verifica("réplica", "Matrices (de 104) donde Fiedler recupera las familias (sin nodos aislados)", "104", r.n; tol=6.0),
            verifica("recálculo", "Modularidad Q mínima (incluyendo matriz con 8 aislados)", "0.15", p.Q[1]),
            verifica("recálculo", "Modularidad Q máxima", "0.48", p.Q[2]),
            verifica("réplica", "Modularidad Q mínima (incluyendo matriz con 8 aislados)", "0.15", r.Q[1]; tol=0.05),
            verifica("réplica", "Modularidad Q máxima", "0.48", r.Q[2]; tol=0.05),
            verifica("recálculo", "Bloque cruzado general, mínimo de 13 modos", "0.080", p.CS[1]),
            verifica("recálculo", "Bloque cruzado general, máximo de 13 modos", "0.096", p.CS[2]),
            verifica("réplica", "Bloque cruzado general, mínimo de 13 modos", "0.080", r.CS[1]; tol=0.01),
            verifica("réplica", "Bloque cruzado general, máximo de 13 modos", "0.096", r.CS[2]; tol=0.01),
            verifica("recálculo", "P3: cota de Fréchet media en SuddenDrop", "0.021", cota),
        ]
    end

    V_jaccard = let
        art = (
            ("general",        ".579 .383 .080 .058 1.38 .316", "1.32 1.51"),
            ("FlatLine",       ".538 .372 .106 .081 1.30 .395", "1.10 1.35"),
            ("FlipSchedule",   ".584 .422 .136 .092 1.48 .462", "1.27 1.54"),
            ("SpikeEvent",     ".624 .361 .029 .029 0.97 .129", "0.74 1.11"),
            ("SyntheticNoise", ".568 .360 .083 .055 1.50 .337", "1.32 1.70"),
            ("SuddenDrop",     ".392 .378 .009 .002 4.40 .048", "1.49 5.61"),
            ("PartialBypass",  ".543 .378 .058 .019 3.12 .248", "2.24 3.92"),
            ("Smoothing",      ".447 .379 .059 .023 2.59 .269", "2.43 3.47"),
        )
        col = ("magnitud–magnitud", "forma–forma", "cruzado", "J_ind", "cociente J/J_ind", "λ₂")
        V = Any[]
        for (t, s, rango) in art
            append!(V, [verifica("recálculo", "$t: $c", a, v) for (c, a, v) in zip(col, split(s), values(fila_jaccard(publicado["annual"], t)))])
            tol_fn(c, a) = occursin("cociente", c) ? 0.15parse(Float64, a) : 0.03
            append!(V, [verifica("réplica", "$t: $c", a, v; tol=tol_fn(c, a)) for (c, a, v) in zip(col, split(s), values(fila_jaccard(replica["annual"], t)))])
            q = [fila_jaccard(publicado[m], t).cociente for m in MODOS]
            append!(V, [verifica("recálculo", "$t: cociente $n de los 13 modos", a, v) for (n, a, v) in zip(("mínimo", "máximo"), split(rango), extrema(q))])
        end
        V
    end

    # 13. Red real sin inyección, d de Cohen y correlaciones de Spearman
    por_escala(X, f) = Dict(e => mean(f(X[c]) for c in CORRIDAS_ESCALA if c[1] == e) for e in ("diaria", "semanal", "mensual", "anual"))
    V_red = let
        V = Any[]
        j01 = jaccard_ind(0.1, 0.1)
        for (via, X, t) in (("recálculo", original, 0.0), ("réplica", rehecho, 1.0))
            J = por_escala(X, r -> bloques(r.J).CS)
            L = por_escala(X, r -> r.lift.CS)
            otras_e = ("semanal", "mensual", "anual")
            cc, ss = por_escala(X, r -> r.lift.CC), por_escala(X, r -> r.lift.SS)
            fam = vcat(collect(values(cc)), collect(values(ss)))
            s = [X[c] for c in CORRIDAS_ESCALA if c[1] == "semanal"]
            ac = [espectro(X[c].J).acierto for c in keys(X)]
            append!(V, [
                verifica(via, "Diaria: Jaccard cruzado", "0.052", J["diaria"]; tol=0.01t),
                verifica(via, "Diaria: lift cruzado", "0.99", L["diaria"]; tol=0.1t),
                verifica(via, "Semanal, mensual y anual: Jaccard cruzado mínimo", "0.082", minimum(J[e] for e in otras_e); tol=0.01t),
                verifica(via, "Semanal, mensual y anual: Jaccard cruzado máximo", "0.090", maximum(J[e] for e in otras_e); tol=0.01t),
                verifica(via, "Semanal, mensual y anual: lift cruzado mínimo", "1.5", minimum(L[e] for e in otras_e); tol=0.2t),
                verifica(via, "Semanal, mensual y anual: lift cruzado máximo", "1.6", maximum(L[e] for e in otras_e); tol=0.2t),
                verifica(via, "Cuatro escalas: cociente J/J_ind mínimo", "1.0", minimum(values(J)) / j01; tol=0.1t),
                verifica(via, "Cuatro escalas: cociente J/J_ind máximo", "1.7", maximum(values(J)) / j01; tol=0.1t),
                verifica(via, "Lift dentro de cada familia, mínimo", "3.4", minimum(fam); tol=0.5t),
                verifica(via, "Lift dentro de cada familia, máximo", "6.3", maximum(fam); tol=0.5t),
                cumple(via, "Corridas donde Fiedler recupera las familias", "35 de 35", "$(count(==(1), ac)) de $(length(ac))", all(==(1), ac)),
                verifica(via, "Semanas marcadas solo por magnitud (%)", "6.3", 100mean(r.frac.magnitud for r in s); tol=1.0t),
                verifica(via, "Semanas marcadas solo por forma (%)", "6.1", 100mean(r.frac.forma for r in s); tol=1.0t),
                verifica(via, "Semanas marcadas por consenso (%)", "1.7", 100mean(r.frac.consenso for r in s); tol=0.5t),
            ])
        end
        V
    end

    V_cohen = let
        idx = [1, 2, 3, 4, 5, 6, 7, 11]
        art = (
            magnitud = "+1.29 +2.06 +0.04 −0.41 −0.09 +0.06 +0.04 −0.32",
            forma    = "−0.30 −0.58 +0.68 +0.95 +0.92 +0.41 +0.07 +2.15",
            consenso = "+2.92 +1.71 −0.28 −0.23 +1.28 +1.82 −0.92 +1.95",
        )
        [verifica(via, "$k: $(DESCRIPTORES[i])", a, mean(X[("semanal", m)].d[k][i] for m in MESES); tol)
         for (via, X, tol) in (("recálculo", original, 0.0), ("réplica", rehecho, 0.3))
         for k in keys(art) for (i, a) in zip(idx, split(art[k]))]
    end

    V_spearman = let
        V = Any[]
        for (via, X, t) in (("recálculo", original, 0.0), ("réplica", rehecho, 1.0))
            R = via == "réplica" ? mean(X[("semanal", m)].rho for m in MESES) : ref.rho24
            jp, normas = via == "réplica" ? (2, 8:11) : (21, 11:14)
            dom = [argmax(abs.(R[i, :])) for i in 1:25]
            pico = [i for i in 1:13 if dom[i] == jp]
            fm = [abs(R[i, dom[i]]) for i in 14:25]
            append!(V, [
                verifica(via, "Detectores de magnitud (de 13) dominados por el pico", "11", length(pico); tol=2t),
                verifica(via, "Spearman con el pico, mínimo", "0.50", minimum(R[pico, jp]); tol=0.1t),
                verifica(via, "Spearman con el pico, máximo", "0.95", maximum(R[pico, jp]); tol=0.05t),
                verifica(via, "Detectores de forma (de 12) dominados por norma de signatura", "12", count(in(normas), dom[14:25]); tol=1t),
                verifica(via, "Spearman con esa norma, mínimo", "0.57", minimum(fm); tol=0.1t),
                verifica(via, "Spearman con esa norma, máximo", "0.82", maximum(fm); tol=0.1t),
            ])
        end
        V
    end

    # 14. Asimetría dentro/fuera de base, trayectoria anual y discusión
    meses_y_anio = vcat("monthly_" .* MESES, "annual")
    fraccion(R) = min(1.0, 200_000 / R.N)
    recta(x, y) = begin
        b = cov(x, y) / var(x)
        r = cor(x, y)
        n = length(x)
        t2_st = r^2 * (n - 2) / (1 - r^2)
        (; b, r, p=beta_inc((n - 2) / 2, 0.5, (n - 2) / (n - 2 + t2_st))[1])
    end
    visible(R, d) = dr_vis(R)[DETECTOR[d]]
    ventaja_k3(R) = (g = vec(mean(R.DR; dims=2)); maximum(g[14:25]) - maximum(g[1:13]))

    V_asimetria = let
        V = Any[]
        for (via, X, t) in (("recálculo", publicado, 0.0), ("réplica", replica, 1.0))
            f = [fraccion(X[m]) for m in meses_y_anio]
            y(d) = [visible(X[m], d) for m in meses_y_anio]
            k3, k20, g = recta(f, y("SigMaHaKNN_d4_k3")), recta(f, y("SigMaHaKNN_d4_k20")), recta(f, y("GMM"))
            δ = [ventaja_k3(X["monthly_$m"]) for m in MESES]
            ns = [X["monthly_$m"].N for m in MESES]
            ρ = spearman(ns, δ)
            ruido = [tasa(X[m], "SigMaHaKNN_d4_k3", "SyntheticNoise") for m in meses_y_anio]
            mejor = count(m -> argmax(vec(mean(X["monthly_$m"].DR; dims=2))) == DETECTOR["SigMaHaKNN_d4_k3"], MESES)
            append!(V, [
                verifica(via, "Fracción f en la base, modo anual", "0.057", f[12]),
                verifica(via, "Fracción f, mes con más ventanas", "0.38", minimum(f[1:11])),
                verifica(via, "Fracción f, mes con menos ventanas", "0.78", maximum(f[1:11])),
                verifica(via, "Cota superior del azar externo en el año", "0.106", 0.1 / (1 - f[12])),
                verifica(via, "Meses en que SigMaHa_d4_k3 gana en tasa global", "11", mejor; tol=1t),
                verifica(via, "Ventaja mensual mínima sobre mejor de magnitud", "+0.006", minimum(δ); tol=0.015t),
                verifica(via, "Ventaja mensual máxima", "+0.085", maximum(δ); tol=0.015t),
                verifica(via, "Diferencia en el modo anual", "−0.013", ventaja_k3(X["annual"]); tol=0.01t),
                verifica(via, "Spearman entre N mensual y ventaja", "−0.83", ρ; tol=0.15t),
                verifica(via, "DR visible de k = 3 frente a f: correlación r", "0.99", k3.r; tol=0.02t),
                verifica(via, "DR visible de k = 3 frente a f: pendiente", "0.23", k3.b; tol=0.03t),
                verifica(via, "Razón de pendientes (k = 3 / k = 20)", "10", k3.b / k20.b; tol=5.0),
                verifica(via, "GMM frente a f: correlación r", "−0.23", g.r; tol=0.4t),
                verifica(via, "GMM frente a f: valor p", "0.46", g.p; tol=0.5t),
                verifica(via, "SyntheticNoise con k = 3, año", "0.092", ruido[12]; tol=0.02t),
                verifica(via, "SyntheticNoise con k = 3, meses: mínimo", "0.15", minimum(ruido[1:11]); tol=0.03t),
                verifica(via, "SyntheticNoise con k = 3, meses: máximo", "0.29", maximum(ruido[1:11]); tol=0.03t),
            ])
        end
        V
    end

    V_trayectoria = let
        tr = ref.trayectoria
        [
            verifica("recálculo", "Trayectorias anuales evaluadas", "3000", tr["n"]),
            cumple("recálculo", "ρ₄ con escalón todo el año (α = 0.45)", "0", "$(round(Float64(tr["orig_0"]); sigdigits=1))", Float64(tr["orig_0"]) < 1e-9),
            verifica("recálculo", "ρ₄ con α = 0.75 desde mitad de año", "0.53", Float64(tr["orig_75_20"])),
            verifica("recálculo", "ρ₄ con α = 0.45 desde mitad de año", "0.93", Float64(tr["orig_45_20"])),
            verifica("recálculo", "ρ₄ con α = 0.45 desde primer cuarto", "1.06", Float64(tr["orig_45_10"])),
            verifica("recálculo", "ρ₄ con α = 0.10 desde mitad de año", "1.29", Float64(tr["orig_10_20"])),
            cumple("réplica", "ρ₄ sin semanas repetidas, escalón todo el año", "0", "$(round(Float64(tr["sin_0"]); sigdigits=1))", Float64(tr["sin_0"]) < 1e-9),
            verifica("réplica", "ρ₄ sin semanas repetidas, α = 0.75 mitad de año", "0.55", Float64(tr["sin_75_20"])),
            verifica("réplica", "ρ₄ sin semanas repetidas, α = 0.45 mitad de año", "0.96", Float64(tr["sin_45_20"])),
            verifica("réplica", "ρ₄ sin semanas repetidas, α = 0.45 primer cuarto", "1.10", Float64(tr["sin_45_10"])),
            verifica("réplica", "ρ₄ sin semanas repetidas, α = 0.10 mitad de año", "1.34", Float64(tr["sin_10_20"])),
        ]
    end

    V_discusion = let
        u = replica["annual"].union95["referencia"][1:13, 14:25]
        v_ene = ref.verificacion_ene
        a_ann, b_sin = replica["annual"], replica["annual_sin_repetir"]
        d_rep = abs.(a_ann.DR - b_sin.DR)
        [
            verifica("exacta", "Unión estimada al 5 % + 5 % con lift 1.6", "0.096", 0.1 - 0.0025 * 1.6),
            verifica("exacta", "Unión estimada al 5 % + 5 % con lift 1.0", "0.098", 0.1 - 0.0025 * 1.0; tol=0.001),
            verifica("réplica", "Unión medida directamente a Q₀.₉₅ (media 156 pares)", "0.094", mean(u)),
            verifica("exacta", "Tramo congelado: pérdida mínima (%) de energía mensual", "1.5", 100 * 0.9 * 12 / 744),
            verifica("exacta", "Tramo congelado: pérdida máxima (%) de energía mensual", "7", 100 * 48 / 672),
            verifica("recálculo", "Reejecución original de enero: diferencia máxima", "0.013", maximum(abs, v_ene[1] - v_ene[2])),
            verifica("recálculo", "Reejecución original de enero: correlación", "0.985", cor(v_ene[1], v_ene[2])),
            verifica("réplica", "Efecto de semanas repetidas en DR anual: media", "0.004", mean(d_rep)),
            verifica("réplica", "Efecto de semanas repetidas en DR anual: máximo", "0.035", maximum(d_rep)),
            verifica("réplica", "Jaccard cruzado anual con repetidas", "0.079", bloques(a_ann.J["general"]).CS),
            verifica("réplica", "Jaccard cruzado anual sin repetidas", "0.080", bloques(b_sin.J["general"]).CS),
        ]
    end

    V_sinmaterial = [
        sin_material("Correlación de Mantel en consumo sintético (invariancias vs familia)", "0.49 y −0.01", "experimento previo de soporte; código externo al repositorio"),
        sin_material("Correlación de Mantel en 23 series públicas (geometría vs familia)", "0.36 y −0.05", "experimento previo de soporte; series externas al repositorio"),
        sin_material("Millones de filas crudas antes del filtro del Conjunto B", "31.2", "se conservan las tablas intermedias auditables del embudo"),
    ]

    todas = vcat(
        V_chen, V_fisica, V_orden, V_paridad, V_umbral, V_ventaja, V_limite, V_velocidad, V_cotas,
        V_datos, V_conjuntoB, V_ceguera, V_cercania, V_calibracion, V_huella, V_mapa, V_escala,
        V_historial, V_jaccard, V_bloques, V_red, V_cohen, V_spearman, V_asimetria, V_trayectoria,
        V_discusion, V_sinmaterial,
    )

    estados = ("exacto", "cercano", "se cumple", "difiere", "sin material")
    vias = ("exacta", "simulación", "dato", "recálculo", "réplica", "—")
    resumen_global = tabla(
        vcat("Vía", marca.(estados)..., "Total"),
        vcat(
            [vcat(Dict(VIAS_CONTRASTE)[v], [count(x -> x.via == v && x.estado == e, todas) for e in estados], count(x -> x.via == v, todas)) for v in vias],
            [vcat("<b>Total</b>", ["<b>$(count(x -> x.estado == e, todas))</b>" for e in estados], "<b>$(length(todas))</b>")],
        ),
    )

    (
        V_chen=V_chen, V_fisica=V_fisica, V_orden=V_orden, V_paridad=V_paridad, V_umbral=V_umbral,
        V_ventaja=V_ventaja, V_limite=V_limite, V_velocidad=V_velocidad, V_cotas=V_cotas,
        V_datos=V_datos, V_conjuntoB=V_conjuntoB, V_ceguera=V_ceguera, cercania=cercania,
        V_cercania=V_cercania, V_calibracion=V_calibracion, V_huella=V_huella, cifras_mapa=cifras_mapa,
        V_mapa=V_mapa, V_escala=V_escala, V_historial=V_historial, V_bloques=V_bloques,
        V_jaccard=V_jaccard, por_escala=por_escala, V_red=V_red, V_cohen=V_cohen, V_spearman=V_spearman,
        V_asimetria=V_asimetria, V_trayectoria=V_trayectoria, V_discusion=V_discusion,
        V_sinmaterial=V_sinmaterial, todas=todas, estados=estados, vias=vias, resumen_global=resumen_global,
    )
end
