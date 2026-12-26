# ==============================================================================
# src/signatura.jl
# Cálculo exacto de la signatura truncada de caminos rugosos (hasta nivel 4),
# cuadratura directa de integrales iteradas, cópulas gaussianas y métricas base.
# ==============================================================================

"Semana residencial sintética (168 h): nivel base, pico matutino, pico nocturno y ruido lognormal."
function semana(rng)
    nivel = 100 * exp(0.6randn(rng))
    a, b = rand(rng), 1 + rand(rng)
    h1, h2 = 6 + 3rand(rng), 18 + 4rand(rng)
    dia(h) = 0.3 + a * exp(-((h - h1) / 1.5)^2) + b * exp(-((h - h2) / 2.2)^2)
    [nivel * dia(mod(j, 24)) * exp(0.25randn(rng)) for j in 0:167]
end

"""
    normalizar(w)

Normalización afín mín–máx por ventana: `x̃_j = (w_j - min w) / (max w - min w) ∈ [0, 1]`.
Las ventanas constantes (`max w - min w ≤ 1e-12`) se envían idénticamente a `0`.
"""
function normalizar(w)
    a, b = extrema(w)
    b - a > 1e-12 ? (w .- a) ./ (b - a) : zero(float.(w))
end

"""
    signatura4(u, v)
    signatura4(x)

Signatura truncada a profundidad `n = 4` (`2 + 4 + 8 + 16 = 30` coordenadas) del camino
plano lineal a trozos `X = (u, v) : [0, 1] → ℝ²`. Se evalúa en tiempo `O(L)` acumulando
tramo a tramo la exponencial tensorial mediante la identidad algebraica de Chen:
`S(X * Y) = S(X) ⊗ S(Y)`, donde un segmento recto de incremento `e` aporta `e^{⊗k} / k!`.
Con un solo argumento `x`, el primer canal es el tiempo uniforme `t ∈ [0, 1]`.
"""
function signatura4(u, v)
    S1 = @SVector zeros(2)
    S2 = @SVector zeros(4)
    S3 = @SVector zeros(8)
    S4 = @SVector zeros(16)
    @inbounds for j in 1:length(u)-1
        e1 = SVector(Float64(u[j+1] - u[j]), Float64(v[j+1] - v[j]))
        e2 = kron(e1, e1) / 2
        e3 = kron(e2, e1) / 3
        e4 = kron(e3, e1) / 4
        S4 += kron(S3, e1) + kron(S2, e2) + kron(S1, e3) + e4
        S3 += kron(S2, e1) + kron(S1, e2) + e3
        S2 += kron(S1, e1) + e2
        S1 += e1
    end
    vcat(S1, S2, S3, S4)
end
signatura4(x) = signatura4(range(0, 1; length=length(x)), x)

"Calcula en paralelo la matriz `30 × N` de signaturas normalizadas para las columnas de `W`."
function signaturas(W)
    S = Matrix{Float64}(undef, 30, size(W, 2))
    Threads.@threads for i in axes(W, 2)
        S[:, i] = signatura4(normalizar(Float64.(@view W[:, i])))
    end
    S
end

niveles(S) = (S[1:2], S[3:6], S[7:14], S[15:30])

"Producto tensorial truncado `S ⊗ T` en el álgebra tensorial `T^{(4)}(ℝ²)`."
function producto(S, T)
    s, z = ([1.0], niveles(S)...), ([1.0], niveles(T)...)
    vcat([sum(kron(s[j+1], z[k-j+1]) for j in 0:k) for k in 1:4]...)
end

"Cuadratura directa de Riemann–Stieltjes por regla del trapecio subdividiendo cada tramo en `m` subintervalos."
function integral_iterada(palabra, x; m=400)
    L = length(x)
    fino = range(1, L; length=(L - 1) * m + 1)
    tramo(s) = (j = min(floor(Int, s), L - 1); x[j] + (s - j) * (x[j+1] - x[j]))
    canales = (collect(range(0, 1; length=length(fino))), tramo.(fino))
    I = ones(length(fino))
    for letra in palabra
        d = diff(canales[letra])
        I = vcat(0.0, cumsum((I[1:end-1] .+ I[2:end]) ./ 2 .* d))
    end
    I[end]
end

const PALABRAS = [reverse(Tuple(p)) for k in 1:4 for p in Iterators.product(ntuple(_ -> 1:2, k)...)]

# --- Cópula gaussiana, límite de Jaccard, rangos y ultramétrica ---

Φ(x) = erfc(-x / √2) / 2
cuantil_normal(p) = √2 * erfinv(2p - 1)

"Probabilidad conjunta de cola superior `π = Pr(Z₁ > q_{1-p}, Z₂ > q_{1-p})` en una cópula gaussiana con correlación `ρ`."
function coalerta(ρ, p)
    q = cuantil_normal(1 - p)
    x = range(q, q + 9; length=20_001)
    f = @. exp(-x^2 / 2) / √(2π) * Φ((ρ * x - q) / √(1 - ρ^2))
    step(x) * (sum(f) - (f[1] + f[end]) / 2)
end

jaccard_limite(ρ, p) = (c = coalerta(ρ, p); c / (2p - c))
jaccard_ind(a, b) = a + b > 0 ? a * b / (a + b - a * b) : 0.0
jaccard_de(a, b) = (i = count(a .& b); u = count(a) + count(b) - i; u > 0 ? i / u : 0.0)
mejores(s, p) = s .> quantile(s, 1 - p)

"Rangos con promedio en caso de empates (mid-ranks)."
function rangos(v)
    o = sortperm(v)
    r = zeros(length(v))
    i = 1
    while i <= length(v)
        j = i
        while j < length(v) && v[o[j+1]] == v[o[i]]
            j += 1
        end
        r[o[i:j]] .= (i + j) / 2
        i = j + 1
    end
    r
end

spearman(a, b) = cor(rangos(a), rangos(b))

"Área bajo la curva ROC exacta por estadístico de Mann–Whitney–Wilcoxon (empates = 1/2)."
function auc(p, n)
    r = rangos(vcat(p, n))
    (sum(r[1:length(p)]) - length(p) * (length(p) + 1) / 2) / (length(p) * length(n))
end

"Ultramétrica de enlace simple mediante camino minimax (algoritmo de Floyd–Warshall en el semianillo `(min, max)`)."
function enlace_simple(D)
    U = copy(D)
    for k in axes(D, 1), i in axes(D, 1), j in axes(D, 1)
        U[i, j] = min(U[i, j], max(U[i, k], U[k, j]))
    end
    U
end
