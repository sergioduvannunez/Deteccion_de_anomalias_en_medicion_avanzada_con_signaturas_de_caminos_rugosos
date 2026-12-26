# ==============================================================================
# src/datos.jl
# Ingesta desde Parquet crudos con DuckDB, construcción de caminos multiescala y
# capa de portabilidad pública para GitHub (`cache/referencia_publicada.json`),
# de modo que el cuaderno funcione en cualquier computador sin rutas locales fijas
# ni necesidad de distribuir los 5 GB de Parquet confidenciales o el binario de 2.3 GB.
# ==============================================================================

const MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre"]
const MODOS = vcat("annual", "weekly_month", "monthly_" .* MESES)
const H0 = DateTime(2023, 1, 1)   # Domingo 1 de enero de 2023, 00:00

horas_desde(t) = Dates.value(Hour(t - H0))
inicio(m) = DateTime(2023, m, 1) - Month(2)
ruta_sql(r) = replace(r, "\\" => "/")
archivos(crudos_dir, mes) = sort(filter(f -> startswith(basename(f), "ACTIVE_$(mes)_"), readdir(crudos_dir; join=true)))

function volcar!(A, visto, est, k, h, v, desde)
    @inbounds for j in eachindex(k)
        v[j] === missing && continue
        kk, hh, vv = Int(k[j]), Int(h[j]), v[j]
        r = hh - desde + 1
        est["saturadas"] += vv == 16383
        0 <= hh < size(visto, 1) && (visto[hh+1, kk] = true)
        1 <= r <= size(A, 1) && (isnan(A[r, kk]) ? (A[r, kk] = vv) : (est["repetidas en el mismo archivo mensual"] += 1))
    end
end

function leer_mes(con, crudos_dir, m, nmed, est, visto)
    A = fill(NaN32, horas_desde(DateTime(2023, m, 1) + Month(1)) - horas_desde(inicio(m)), nmed)
    for f in archivos(crudos_dir, MESES[m])
        q = """SELECT i.k AS k, TRY_CAST(Value AS FLOAT) AS v,
                 CAST(datediff('day', DATE '2023-01-01', make_date(Year::INT, Month::INT, Day::INT)) * 24 + Hour AS INTEGER) AS h
               FROM read_parquet('$(ruta_sql(f))') t JOIN ids i ON i.ID = CAST(t.ID AS VARCHAR)"""
        for p in DuckDB.Tables.partitions(DBInterface.execute(con, q, DuckDB.StreamResult))
            volcar!(A, visto, est, p.tbl.k, p.tbl.h, p.tbl.v, horas_desde(inicio(m)))
        end
    end
    A
end

@inline function lectura(A, desdeA, B, desdeB, h, k)
    r = h - desdeA + 1
    x = 1 <= r <= size(A, 1) ? @inbounds(A[r, k]) : NaN32
    isnan(x) || return x
    s = h - desdeB + 1
    1 <= s <= size(B, 1) ? @inbounds(B[s, k]) : NaN32
end

function interpolar!(w)
    i = 1
    while i <= length(w)
        isnan(w[i]) || (i += 1; continue)
        j = i
        while j <= length(w) && isnan(w[j]); j += 1; end
        if i > 1
            for t in i:j-1
                w[t] = j <= length(w) ? w[i-1] + (w[j] - w[i-1]) * Float32(t - i + 1) / Float32(j - i + 1) : w[i-1]
            end
        end
        i = j
    end
end

function semanas(A, desdeA, B, desdeB, k)
    v = Tuple{Int32,Vector{Float32}}[]
    a = findfirst(!isnan, @view A[:, k])
    a === nothing && return v
    fin = findlast(!isnan, @view A[:, k]) + desdeA
    dia = fld(a - 1 + desdeA, 24) * 24
    lunes = 24 + cld(dia - 24, 168) * 168
    while lunes <= fin
        w = Float32[lectura(A, desdeA, B, desdeB, lunes + j, k) for j in 0:167]
        faltan = count(isnan, w)
        if faltan <= 16
            0 < faltan <= 3 && interpolar!(w)
            push!(v, (lunes, replace(x -> isnan(x) ? 0f0 : x, w)))
        end
        lunes += 168
    end
    v
end

function preparar(crudos_dir, destino)
    mkpath(destino)
    con = DBInterface.connect(DuckDB.DB)
    todos = "read_parquet('$(ruta_sql(crudos_dir))/ACTIVE_*.parquet', union_by_name=true)"
    DBInterface.execute(con, "SET memory_limit='4GB'")
    DBInterface.execute(con, "CREATE TABLE ids AS SELECT ID, (row_number() OVER (ORDER BY ID))::INTEGER k FROM (SELECT DISTINCT CAST(ID AS VARCHAR) ID FROM $todos)")
    nmed = first(DBInterface.execute(con, "SELECT count(*) c FROM ids")).c
    anios = Dict(string(r.y) => r.c for r in DBInterface.execute(con, "SELECT Year::INT y, count(*) c FROM $todos GROUP BY 1"))
    est = Dict("saturadas" => 0, "repetidas en el mismo archivo mensual" => 0)
    visto = zeros(Bool, 334 * 24, nmed)
    conteo = Dict{String,Int}()
    open(joinpath(destino, "ventanas_2023.f32"), "w") do fv
        open(joinpath(destino, "indice_2023.i32"), "w") do fi
            A = leer_mes(con, crudos_dir, 1, nmed, est, visto)
            for m in 1:11
                B = m < 11 ? leer_mes(con, crudos_dir, m + 1, nmed, est, visto) : fill(NaN32, 0, nmed)
                v = Vector{Any}(undef, nmed)
                Threads.@threads for k in 1:nmed
                    v[k] = semanas(A, horas_desde(inicio(m)), B, horas_desde(inicio(m + 1)), k)
                end
                for k in 1:nmed, (lunes, w) in v[k]
                    write(fv, w)
                    write(fi, Int32[m, k, lunes])
                end
                conteo[MESES[m]] = sum(length, v)
                A = B
                GC.gc()
            end
        end
    end
    open(joinpath(destino, "resumen_carga.json"), "w") do io
        JSON.print(io, merge(est, Dict("medidores" => nmed, "horas distintas" => count(visto), "filas por año" => anios, "ventanas" => conteo)))
    end
end

abrir_ventanas(cache_dir) = get(ENV, "AMI_SOLO_CACHE", "0") == "1" ? nothing : (f = joinpath(cache_dir, "ventanas_2023.f32"); isfile(f) ? mmap(f, Matrix{Float32}, (168, filesize(f) ÷ 672)) : nothing)
abrir_indice(cache_dir)   = get(ENV, "AMI_SOLO_CACHE", "0") == "1" ? nothing : (f = joinpath(cache_dir, "indice_2023.i32");   isfile(f) ? mmap(f, Matrix{Int32}, (3, filesize(f) ÷ 12)) : nothing)

function columnas(modo, ix)
    modo == "annual" && return 1:size(ix, 2)
    startswith(modo, "monthly_") && return searchsorted(ix[1, :], findfirst(==(modo[9:end]), MESES))
    visto = Set{NTuple{2,Int32}}()
    c = Int[]
    for j in axes(ix, 2)
        k = modo == "weekly_month" ? (ix[2, j], ix[1, j]) : (ix[2, j], ix[3, j])
        k in visto || (push!(visto, k); push!(c, j))
    end
    c
end

function guardado(f, cache_dir, nombre)
    ruta = joinpath(cache_dir, nombre * ".json")
    if !isfile(ruta)
        r = f()
        open(ruta * ".tmp", "w") do io; JSON.print(io, r); end
        mv(ruta * ".tmp", ruta; force=true)
    end
    JSON.parsefile(ruta)
end

# --- Descriptores físicos y de forma, y caminos multiescala ---

const DESCRIPTORES = ["E", "pico", "ω", "A", "m", "H", "cruces", "‖S1‖", "‖S2‖", "‖S3‖", "‖S4‖"]
const RETARDOS = Dict("diaria" => [1,2,3,4,6,8], "semanal" => [1,2,3,4,6,8,12], "mensual" => [1,2,3], "anual" => [1,2,3,4,6,8])

function descriptores(w, retardos)
    x = normalizar(Float64.(w))
    L = length(x)
    d = diff(x)
    dt = 1 / (L - 1)
    m = (sum(x) - (x[1] + x[end]) / 2) * dt
    l = log.(retardos)
    y = [log(max(mean(abs, x[1+r:end] .- x[1:end-r]), 1e-12)) for r in retardos]
    H = sum((l .- mean(l)) .* y) / sum(abs2, l .- mean(l))
    S = signatura4(x)
    n(r) = norm(S[r])
    [sum(Float64, w), maximum(w), sum(hypot.(dt, d)), (x[1] + x[end]) / 2 - m, m, H,
     count(!=(0), diff(sign.(x .- mean(x)))), n(1:2), n(3:6), n(7:14), n(15:30)]
end

function tabla_descriptores(W, retardos)
    D = Matrix{Float64}(undef, 11, size(W, 2))
    Threads.@threads for i in axes(W, 2)
        D[:, i] = descriptores(W[:, i], retardos)
    end
    D
end

function caminos(escala, W, k, h)
    escala == "diaria" && return reshape(W, 24, :)
    escala == "semanal" && return W
    X = Vector{Float32}[]
    n = size(W, 2)
    if escala == "mensual"
        D = dropdims(sum(reshape(W, 24, 7, :); dims=1); dims=1)
        i = 1
        while i + 3 <= n
            k[i+3] == k[i] && h[i+3] - h[i] == 3 * 168 ? (push!(X, vec(D[:, i:i+3])); i += 4) : (i += 1)
        end
    else
        T = vec(sum(W; dims=1))
        i = 1
        while i <= n
            j = searchsortedlast(k, k[i])
            j - i >= 39 && push!(X, T[i:i+39])
            i = j + 1
        end
    end
    reduce(hcat, X)
end

function sin_inyeccion(P, D)
    A = P .> [quantile(r, 0.90) for r in eachrow(P)]
    N = size(A, 2)
    J = jaccard(A)
    f = filas_bit(A)
    L = [dot(a, b) * N / (sum(a) * sum(b)) for a in f, b in f]
    vm = vec(sum(A[1:13, :]; dims=1))
    vf = vec(sum(A[14:25, :]; dims=1))
    conj = (magnitud=(vm .>= 6) .& (vf .== 0), forma=(vf .>= 6) .& (vm .== 0), consenso=(vm .>= 6) .& (vf .>= 6))
    (
        N    = N,
        J    = J,
        lift = bloques(L),
        frac = map(mean, conj),
        d    = map(c -> [cohen(D[i, c], D[i, .!c]) for i in axes(D, 1)], conj),
        rho  = [spearman(P[i, :], D[j, :]) for i in 1:25, j in axes(D, 1)],
    )
end

function replicar_escala(X, retardos; semilla=42, tope=12_000)
    size(X, 2) > tope && (X = X[:, randperm(MersenneTwister(semilla), size(X, 2))[1:tope]])
    puntuar, _ = ajustar(X; semilla=semilla + 1)
    sin_inyeccion(puntuar(X), tabla_descriptores(X, retardos))
end

# --- Carga de réplicas desde cache/*.json ---

lista_f64(v) = Float64.(v)
matriz_f64(v) = reduce(hcat, lista_f64.(v))

function cargar_replicas(cache_dir, ventanas, indice)
    Dict(map(vcat(MODOS, "annual_sin_repetir")) do modo
        r = guardado(cache_dir, "replica_$modo") do
            @assert ventanas !== nothing && indice !== nothing "Falta cache/replica_$modo.json y no está disponible ventanas_2023.f32"
            replicar(view(ventanas, :, columnas(modo, indice)))
        end
        modo => (
            DR      = reduce(hcat, [lista_f64(r["DR"][t]) for t in TIPOS]),
            J       = Dict(k => matriz_f64(v) for (k, v) in r["J"]),
            union95 = Dict(k => matriz_f64(v) for (k, v) in r["union95"]),
            AR      = lista_f64(r["AR"]),
            N       = Int(r["N"]),
            M       = Int(r["M"]),
        )
    end)
end

const CORRIDAS_ESCALA = vcat([(e, m) for e in ("diaria", "semanal", "mensual") for m in MESES], [("anual", "")])
nombre_corrida((e, m)) = isempty(m) ? e : "$(e)_$m"

function cargar_escalas_rehechas(cache_dir, ventanas, indice)
    panel = indice === nothing ? Set{Int}() : Set(randperm(MersenneTwister(42), Int(maximum(indice[2, :])))[1:8000])
    Dict(map(CORRIDAS_ESCALA) do (e, m)
        r = guardado(cache_dir, "escala_" * nombre_corrida((e, m))) do
            @assert ventanas !== nothing && indice !== nothing "Falta cache/escala_$(nombre_corrida((e, m))).json"
            c = filter(j -> indice[2, j] in panel, isempty(m) ? axes(indice, 2) : columnas("monthly_$m", indice))
            c = c[sortperm([(indice[2, j], indice[3, j]) for j in c])]
            replicar_escala(caminos(e, ventanas[:, c], indice[2, c], indice[3, c]), RETARDOS[e])
        end
        nt(d, ks) = NamedTuple{ks}(Tuple(d[string(k)] for k in ks))
        ks = (:magnitud, :forma, :consenso)
        (e, m) => (
            N    = Int(r["N"]),
            J    = matriz_f64(r["J"]),
            lift = nt(r["lift"], (:CC, :SS, :CS)),
            frac = nt(r["frac"], ks),
            d    = map(lista_f64, nt(r["d"], ks)),
            rho  = matriz_f64(r["rho"]),
        )
    end)
end

# --- Capa de portabilidad pública: `referencia_publicada.json` ---

"Semanas del medidor `k` en orden y sin repetir (168 × n). Sólo funciona con los datos locales."
function semanas_medidor(ventanas, indice, k)
    js = findall(==(k), @view indice[2, :])
    ventanas[:, js[unique(i -> indice[3, js[i]], sortperm(indice[3, js]))]]
end

"Consumo horario promedio (168 × semanas) de los medidores que tienen todas las semanas de 2023, y cuántos son."
function promedio_anual(ventanas, indice)
    primera = Dict{NTuple{2,Int32},Int}()                    # las semanas se repiten entre cortes mensuales
    for j in axes(indice, 2)
        indice[3, j] >= 0 && get!(primera, (indice[2, j], indice[3, j]), j)
    end
    lunes = sort!(unique(last.(keys(primera))))
    n = Dict{Int32,Int}()
    for (k, _) in keys(primera); n[k] = get(n, k, 0) + 1; end
    S = zeros(168, length(lunes))
    for ((k, h), j) in sort!(collect(primera); by=last)      # en orden de disco
        n[k] == length(lunes) && (S[:, searchsortedfirst(lunes, h)] .+= @view ventanas[:, j])
    end
    m = count(==(length(lunes)), values(n))
    S ./ m, m
end

"""
    cargar_referencia_publicada(cache_dir; tesis_dir="", previo_dir="", ventanas=nothing, indice=nothing)

Si existen las carpetas originales del estudio (`tesis_dir` y `previo_dir`) y aún no existe
`cache/referencia_publicada.json`, extrae todos los agregados publicados a un único JSON
ligero apto para Git, que no contiene curvas de medidores individuales: esas curvas se leen de
`ventanas` si están los datos locales y, si no, se simulan. Si el cuaderno se ejecuta en otro equipo
(p. ej. tras clonar el repositorio público en GitHub sin los Parquet privados), lee directamente
`cache/referencia_publicada.json`.
"""
function cargar_referencia_publicada(cache_dir; tesis_dir="", previo_dir="", ventanas=nothing, indice=nothing)
    ruta = joinpath(cache_dir, "referencia_publicada.json")
    if !isfile(ruta)
        crudos_dir = joinpath(tesis_dir, "Raw_Processed")
        tablas_dir = joinpath(tesis_dir, "outputs", "tablas_framework")
        multi_dir  = joinpath(tesis_dir, "outputs", "multiescala")
        @assert isdir(tablas_dir) && isdir(multi_dir) && isdir(previo_dir) "No existe $ruta ni las rutas locales originales para generarlo."

        # 1. Tablas publicadas con inyección (13 modos)
        pub = Dict{String,Any}()
        for modo in MODOS
            L = [split(strip(l), ',') for l in readlines(joinpath(tablas_dir, "metricas_pu_$modo.csv"))[2:end]]
            v = Dict((l[1], l[6]) => (parse(Float64, l[7]), parse(Int, l[8]), parse(Int, l[9])) for l in L)
            jac(t) = (M = [split(strip(l), ',') for l in readlines(joinpath(tablas_dir, "jaccard_$(t)_$modo.csv"))];
                      [[parse(Float64, M[i+1][j+1]) for i in 1:25] for j in 1:25])
            pub[modo] = Dict(
                "DR" => [[v[(d, t)][1] for d in DETECTORES] for t in TIPOS],
                "J"  => Dict(t => jac(t) for t in vcat("general", TIPOS)),
                "M"  => v[("GMM", "FlatLine")][2],
                "N"  => v[("GMM", "FlatLine")][3],
            )
        end

        # 2. Corridas sin inyección originales (35 corridas) + rho24
        todas_corr = vcat(CORRIDAS_ESCALA, [("semanal", "agrupado")])
        orig = Dict{String,Any}()
        for c in todas_corr
            nom = nombre_corrida(c)
            z = npzread(joinpath(multi_dir, "crudo_$nom.npz"), ["puntajes", "descriptores"])
            s = sin_inyeccion(Float64.(z["puntajes"]), permutedims(Float64.(z["descriptores"][:, [19, 21, 6, 5, 4, 9, 18, 11, 12, 13, 14]])))
            orig[nom] = Dict(
                "N"    => s.N,
                "J"    => [s.J[:, j] for j in 1:25],
                "lift" => Dict("CC"=>s.lift.CC, "SS"=>s.lift.SS, "CS"=>s.lift.CS),
                "frac" => Dict("magnitud"=>s.frac.magnitud, "forma"=>s.frac.forma, "consenso"=>s.frac.consenso),
                "d"    => Dict("magnitud"=>s.d.magnitud, "forma"=>s.d.forma, "consenso"=>s.d.consenso),
            )
        end
        rho24 = mean(MESES) do m
            z = npzread(joinpath(multi_dir, "crudo_semanal_$m.npz"), ["puntajes", "descriptores"])
            D = replace(z["descriptores"], NaN32 => 0f0)
            P, Q = [rangos(z["puntajes"][i, :]) for i in 1:25], [rangos(D[:, j]) for j in 1:24]
            [std(q) == 0 ? 0.0 : cor(p, q) for p in P, q in Q]
        end

        # 3. Huellas sobre 10 medidores de enero
        Lp = [split(l, r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)") for l in readlines(joinpath(tesis_dir, "outputs", "series", "pares_series.csv"))]
        h0_col = findfirst(==("h0"), Lp[1])
        serie = Dict((parse(Int, l[1]), l[2]) => parse.(Float64, l[h0_col:h0_col+167]) for l in Lp[2:end])
        ρ_niv(a, b) = [norm(x - y) / norm(y) for (x, y) in zip(niveles(a), niveles(b))]
        huellas = Dict(t => begin
            D_fn(tp) = [(x = serie[(i, tp)]; vcat(descriptores(x, RETARDOS["semanal"])[[3, 4, 5, 6, 11]], sum(x), maximum(x) / mean(x), std(x; corrected=false) / mean(x))) for i in 0:9]
            P_fn = [ρ_niv(signatura4(normalizar(serie[(i, t)])), signatura4(normalizar(serie[(i, "normal")]))) for i in 0:9]
            Dict(
                "media" => vcat(mean(D_fn(t)) ./ mean(D_fn("normal")), mean(P_fn)),
                "sd4" => std([p[4] for p in P_fn]; corrected=false),
                "area_min" => minimum(a[2] / w[2] for (a, w) in zip(D_fn(t), D_fn("normal"))),
                "area_max" => maximum(a[2] / w[2] for (a, w) in zip(D_fn(t), D_fn("normal"))),
            )
        end for t in TIPOS)

        # 4. Distribución de energía en enero (panel de 12 000 y mes completo de 318 349)
        z_ene = npzread(joinpath(multi_dir, "crudo_semanal_Enero.npz"), ["descriptores"])["descriptores"]
        E_pan, P_pan = Float64.(z_ene[:, 19]), Float64.(z_ene[:, 21])
        stats_energia(E_v, P_v) = begin
            c = E_v .> 0; e = E_v[c]; l = log10.(e); med = median(e)
            edges = collect(2.0:0.05:7.0)
            cnts = [count(edges[k] .<= l .< edges[k+1]) for k in 1:length(edges)-1]
            dens = cnts ./ (length(l) * 0.05)
            Dict(
                "decadas" => quantile(l, 0.99) - quantile(l, 0.01),
                "iqr_log" => quantile(l, 0.75) - quantile(l, 0.25),
                "p10"     => 100mean(e .<= 0.10med),
                "p45"     => 100mean(e .<= 0.45med),
                "fp5"     => 100mean(P_v[c] ./ (e ./ 168) .> 5),
                "med_log" => median(l),
                "bins_x"  => edges[1:end-1] .+ 0.025,
                "bins_y"  => dens,
            )
        end
        cols_ene = columnas("monthly_Enero", indice)
        E_mes = Float64.(vec(sum(view(ventanas, :, cols_ene); dims=1)))
        P_mes = Float64.(vec(maximum(view(ventanas, :, cols_ene); dims=1)))

        # 5. Variación mensual sobre los 632 914 pares consecutivos con consumo positivo
        D1 = joinpath(previo_dir, "fase1_2023", "intermedios")
        Em = Float64.(npzread(joinpath(D1, "energia_mes.npy")))
        dias_mes = [31.0, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]
        pares_pos(X) = [X[i, m+1] / X[i, m] - 1 for i in axes(X, 1), m in 1:10 if isfinite(X[i, m]) && isfinite(X[i, m+1]) && X[i, m] > 0 && X[i, m+1] > 0]
        cm_mes = pares_pos(Em)
        cm_dia = pares_pos(Em ./ dias_mes')
        edges_h = collect(-100.0:2.0:100.0)
        cm_filt = 100 .* filter(x -> abs(x) < 1, cm_mes)
        prob_h = [count(edges_h[k] .<= cm_filt .< edges_h[k+1]) / length(cm_filt) for k in 1:length(edges_h)-1]
        historial = Dict(
            "n_pares"     => length(cm_mes),
            "q_abs_mes"   => collect(100 .* quantile(abs.(cm_mes), (0.25, 0.50, 0.75))),
            "med_abs_dia" => 100median(abs.(cm_dia)),
            "q_signed"    => collect(100 .* quantile(cm_mes, (0.25, 0.75))),
            "en_franja"   => 100mean(-0.70 .<= cm_mes .<= -0.40),
            "hist_x"      => edges_h[1:end-1] .+ 1.0,
            "hist_y"      => prob_h,
        )

        # 6. Conjunto B (2017–2021) y reactiva Conjunto A
        con = DBInterface.connect(DuckDB.DB)
        B_dir = ruta_sql(joinpath(previo_dir, "fase2_2017_2021", "intermedios"))
        tb(n) = "read_parquet('$B_dir/$n.parquet')"
        nq(q) = Int(first(first(DBInterface.execute(con, q))))
        DBInterface.execute(con, "CREATE TABLE apto AS SELECT m.* FROM $(tb("medidor_mes")) m JOIN $(tb("catalogo")) c USING (id_medidor) WHERE m.mes_apto AND c.tipo_usuario = 'regulado_residencial'")
        DBInterface.execute(con, "CREATE TABLE final AS SELECT a.* FROM apto a JOIN (SELECT id_medidor, anio, mes FROM $(tb("perfil_medidor_mes")) WHERE kwh_h IS NOT NULL GROUP BY ALL HAVING count(*) = 72) p USING (id_medidor, anio, mes)")
        conjuntoB = Dict(
            "catalogo_med" => nq("SELECT count(*) FROM $(tb("catalogo"))"),
            "catalogo_op"  => nq("SELECT count(DISTINCT operador) FROM $(tb("catalogo"))"),
            "filas_dia"    => nq("SELECT count(*) FROM $(tb("energia_dia"))"),
            "dias_validos" => nq("SELECT count(*) FROM $(tb("energia_dia")) WHERE valido"),
            "pares_tot"    => nq("SELECT count(*) FROM $(tb("medidor_mes"))"),
            "pares_20d"    => nq("SELECT count(*) FROM $(tb("medidor_mes")) WHERE mes_apto"),
            "pares_final"  => nq("SELECT count(*) FROM final"),
            "med_final"    => nq("SELECT count(DISTINCT id_medidor) FROM final"),
            "meses_final"  => nq("SELECT count(DISTINCT ym) FROM final"),
            "op_final"     => nq("SELECT count(DISTINCT operador) FROM final"),
            "reactiva_fin" => nq("SELECT count(*) FROM final f JOIN (SELECT DISTINCT id_medidor, anio, mes FROM $(tb("reactiva_mes"))) USING (id_medidor, anio, mes)"),
        )
        Qr = npzread(joinpath(D1, "reactiva_diaria.npy"))
        meta1 = JSON.parsefile(joinpath(D1, "panel_meta.json"))
        arch_crudos = isdir(crudos_dir) ? filter(f -> startswith(f, "ACTIVE_"), readdir(crudos_dir)) : String[]
        datosA_extra = Dict(
            "n_archivos"     => isempty(arch_crudos) ? 115 : length(arch_crudos),
            "gb_archivos"    => isempty(arch_crudos) ? 5.29 : sum(f -> filesize(joinpath(crudos_dir, f)), arch_crudos) / 1e9,
            "reactiva_med"   => count(any(isfinite, Qr; dims=2)),
            "reactiva_cob"   => 100 * Float64(meta1["diagnostico"]["reactiva"]["cobertura_global"]),
        )

        # 7. Trayectorias anuales (originales 3 000 y sin semanas repetidas 3 000)
        Xa = Float64.(npzread(joinpath(multi_dir, "crudo_anual.npz"), ["ventanas"])["ventanas"])
        calc_rho4(M_tr, α, w0) = begin
            v = Vector{Float64}(undef, size(M_tr, 1))
            Threads.@threads for i in axes(M_tr, 1)
                x = M_tr[i, :]; y = copy(x); y[w0+1:end] .*= α
                a, b = signatura4(normalizar(y))[15:30], signatura4(normalizar(x))[15:30]
                v[i] = norm(a - b) / max(norm(b), 1e-12)
            end
            mean(v)
        end
        # Construir 3 000 trayectorias sin semanas repetidas
        por_med = Dict{Int32,Dict{Int32,Int}}()
        for j in axes(indice, 2)
            d = get!(por_med, indice[2, j], Dict{Int32,Int}())
            haskey(d, indice[3, j]) || (d[indice[3, j]] = j)
        end
        tr_dedup = Vector{Float64}[]
        for m_id in sort!(collect(keys(por_med)))
            hs = sort!(collect(keys(por_med[m_id])))
            if length(hs) >= 40
                push!(tr_dedup, [sum(Float64, @view ventanas[:, por_med[m_id][h]]) for h in hs[1:40]])
                length(tr_dedup) == 3000 && break
            end
        end
        Xd = permutedims(reduce(hcat, tr_dedup))
        curvas_rho = Dict(string(α) => [calc_rho4(Xa[1:400, :], α, w) for w in 0:4:36] for α in (0.75, 0.45, 0.10))
        trayectoria = Dict(
            "n"          => size(Xa, 1),
            "orig_0"     => calc_rho4(Xa, 0.45, 0),
            "orig_75_20" => calc_rho4(Xa, 0.75, 20),
            "orig_45_20" => calc_rho4(Xa, 0.45, 20),
            "orig_45_10" => calc_rho4(Xa, 0.45, 10),
            "orig_10_20" => calc_rho4(Xa, 0.10, 20),
            "sin_0"      => calc_rho4(Xd, 0.45, 0),
            "sin_75_20"  => calc_rho4(Xd, 0.75, 20),
            "sin_45_20"  => calc_rho4(Xd, 0.45, 20),
            "sin_45_10"  => calc_rho4(Xd, 0.45, 10),
            "sin_10_20"  => calc_rho4(Xd, 0.10, 20),
            "curvas_400" => curvas_rho,
            "orig_dup_pct" => 100mean(any(j -> r[j] == r[j-1] > 0, 2:40) for r in eachrow(Xa)),
        )

        # 8. Reejecución original de enero y diagnóstico de semanas repetidas
        ver_ene = Dict{String,Vector{Float64}}()
        for (k_etiq, dir_v) in (("tab", tablas_dir), ("ver", joinpath(tesis_dir, "outputs", "verificacion")))
            mp = Dict(l[1] => parse(Float64, l[3]) for l in split.(readlines(joinpath(dir_v, "metricas_pu_monthly_Enero.csv"))[2:end], ','))
            ver_ene[k_etiq] = [mp[d] for d in DETECTORES]
        end

        vista_rep = Dict{Tuple{Int32,Int32},Int}()
        por_mes_rep = zeros(Int, 11)
        iguales_rep = 0
        for j in axes(indice, 2)
            c = (indice[2, j], indice[3, j])
            a = get(vista_rep, c, 0)
            a == 0 ? (vista_rep[c] = j) : (por_mes_rep[indice[1, j]] += 1; iguales_rep += view(ventanas, :, a) == view(ventanas, :, j))
        end
        wm_cols = columnas("weekly_month", indice)
        fuera_wm = 100mean(j -> month(H0 + Hour(indice[3, j])) != indice[1, j], wm_cols)

        promedio, n_promedio = promedio_anual(ventanas, indice)

        # 9. Comprobación exacta de invariancia y cota (k-1)/√k
        rng_c = MersenneTwister(31)
        W_c = Float64.(muestra(rng_c, view(ventanas, :, 1:Int(JSON.parsefile(joinpath(cache_dir, "resumen_carga.json"))["ventanas"]["Enero"])), 7000))
        base_c, nueva_c = signaturas(W_c[:, 1:6000]), W_c[:, 6001:7000]
        dets_c = [(n, f, r) for (r, n) in ((1:6, 2), (1:14, 3), (1:30, 4)) for f in (sigkernel(base_c[r, :], rng_c), sigmaha(base_c[r, :], rng_c))]
        puntos_c(X) = (S = signaturas(X); reduce(vcat, [reshape(f(S[r, :]), :, size(X, 2)) for (_, f, r) in dets_c]))
        P0_c = puntos_c(nueva_c)
        difs_c, areas_c = Float64[], Float64[]
        for t in TIPOS[1:3]
            P_t = puntos_c(reduce(hcat, [anomalia(t, w, rng_c) for w in eachcol(nueva_c)]))
            append!(difs_c, maximum(abs.(P_t - P0_c); dims=2))
            append!(areas_c, [auc(round.(P_t[i, :]; digits=6), round.(P0_c[i, :]; digits=6)) for i in 1:12])
        end
        afin32 = let x = Float32.(nueva_c); a = 0.1f0 .+ 3rand(rng_c, Float32, 1, 1000); b = 500rand(rng_c, Float32, 1, 1000)
            n32(M) = (m = minimum(M; dims=1); (M .- m) ./ max.(maximum(M; dims=1) .- m, 1f-12))
            maximum(maximum(abs, signatura4(u) - signatura4(v)) for (u, v) in zip(eachcol(n32(x)), eachcol(n32(a .* x .+ b))))
        end
        f3_c = sigmaha(base_c, rng_c; ks=(3, 20))
        dentro_c, fuera_c = f3_c(base_c[:, 1:3000]), f3_c(signaturas(nueva_c))
        ceguera_emp = Dict(
            "n_ciegas"  => count(==(0.5), areas_c),
            "dif_max"   => maximum(difs_c),
            "afin32"    => Float64(afin32),
            "max_in_k3" => maximum(dentro_c[1, :]),
            "med_out_k3"=> median(fuera_c[1, :]),
            "hist_in_k3"  => dentro_c[1, 1:1000],
            "hist_out_k3" => fuera_c[1, :],
            "hist_in_k20" => dentro_c[2, 1:1000],
            "hist_out_k20"=> fuera_c[2, :],
        )

        todo_json = Dict(
            "publicado"       => pub,
            "original"        => orig,
            "rho24"           => [rho24[:, j] for j in 1:24],
            "huellas"         => huellas,
            "energia_panel"   => stats_energia(E_pan, P_pan),
            "energia_enero"   => stats_energia(E_mes, P_mes),
            "historial"       => historial,
            "conjuntoB"       => conjuntoB,
            "datosA_extra"    => datosA_extra,
            "trayectoria"     => trayectoria,
            "verificacion_ene"=> ver_ene,
            "repetidas"       => Dict("total"=>size(indice,2), "distintas"=>length(vista_rep), "repetidas"=>size(indice,2)-length(vista_rep), "por_mes"=>por_mes_rep, "iguales"=>iguales_rep, "fuera_wm"=>fuera_wm),
            "promedio_anual"  => Dict("medidores" => n_promedio, "wh" => [round.(c; digits=1) for c in eachcol(promedio)]),
            "ceguera_emp"     => ceguera_emp,
        )
        open(ruta * ".tmp", "w") do io; JSON.print(io, todo_json); end
        mv(ruta * ".tmp", ruta; force=true)
    end

    # Curvas individuales: no se guardan en el JSON
    semana_real = ventanas !== nothing && indice !== nothing
    semana_ejemplo, semanas_base = if semana_real
        ene = view(ventanas, :, columnas("monthly_Enero", indice))
        Float64.(ene[:, findfirst(w -> 3e4 < sum(w) < 5e4 && maximum(w) < 1200, eachcol(ene))]), Float64.(muestra(MersenneTwister(31), ene, 500))
    else
        rng = MersenneTwister(3)
        round.(semana(rng)), reduce(hcat, [semana(rng) for _ in 1:500])
    end

    raw = JSON.parsefile(ruta)
    pub_parsed = Dict(m => (
        DR = reduce(hcat, [lista_f64(v) for v in raw["publicado"][m]["DR"]]),
        J  = Dict(t => matriz_f64(raw["publicado"][m]["J"][t]) for t in vcat("general", TIPOS)),
        M  = Int(raw["publicado"][m]["M"]),
        N  = Int(raw["publicado"][m]["N"]),
    ) for m in MODOS)

    nt3(d, ks) = NamedTuple{ks}(Tuple(Float64(d[string(k)]) for k in ks))
    ks_c = (:magnitud, :forma, :consenso)
    todas_corr = vcat(CORRIDAS_ESCALA, [("semanal", "agrupado")])
    orig_parsed = Dict(c => (
        r = raw["original"][nombre_corrida(c)];
        (
            N    = Int(r["N"]),
            J    = matriz_f64(r["J"]),
            lift = nt3(r["lift"], (:CC, :SS, :CS)),
            frac = nt3(r["frac"], ks_c),
            d    = NamedTuple{ks_c}(Tuple(lista_f64(r["d"][string(k)]) for k in ks_c)),
        )
    ) for c in todas_corr)

    (
        publicado        = pub_parsed,
        original         = orig_parsed,
        rho24            = matriz_f64(raw["rho24"]),
        huellas          = raw["huellas"],
        energia_panel    = raw["energia_panel"],
        energia_enero    = raw["energia_enero"],
        historial        = raw["historial"],
        conjuntoB        = raw["conjuntoB"],
        datosA_extra     = raw["datosA_extra"],
        trayectoria      = raw["trayectoria"],
        verificacion_ene = (lista_f64(raw["verificacion_ene"]["tab"]), lista_f64(raw["verificacion_ene"]["ver"])),
        repetidas        = raw["repetidas"],
        promedio_anual   = matriz_f64(raw["promedio_anual"]["wh"]),
        n_promedio       = Int(raw["promedio_anual"]["medidores"]),
        semana_real, semana_ejemplo, semanas_base,
        ceguera_emp      = raw["ceguera_emp"],
    )
end
