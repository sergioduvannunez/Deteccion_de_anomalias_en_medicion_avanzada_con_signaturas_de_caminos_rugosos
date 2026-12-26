### A Pluto.jl notebook ###
# v1.1.2

#> [frontmatter]
#> title = "Detección de anomalías en medición avanzada: magnitud y forma de la curva de carga con signaturas de caminos rugosos"
#> language = "es"

using Markdown
using InteractiveUtils

# ╔═╡ 85d38543-3aee-5998-943b-5364b26e6330
begin
	import Pkg
	Pkg.activate(joinpath(@__DIR__, "entorno"); io=devnull)
	Pkg.instantiate(; io=devnull)
	using Statistics, LinearAlgebra, Random, Dates, Mmap
	using StaticArrays, NearestNeighbors, SpecialFunctions
	using DuckDB, NPZ, JSON, Plots, PlutoUI
	BLAS.set_num_threads(1)   # el paralelismo se distribuye por ventanas
	gr(size=(720, 330), legendfontsize=8, guidefontsize=9, tickfontsize=8, titlefontsize=10, dpi=160, fmt=:png)
end;

# ╔═╡ fc5cd52e-c796-51c4-a3d9-d822f5d839bc
module NucleoReplica
	using Markdown, InteractiveUtils
	using Statistics, LinearAlgebra, Random, Dates, Mmap
	using StaticArrays, NearestNeighbors, SpecialFunctions
	using DuckDB, NPZ, JSON, Plots
	include(joinpath(@__DIR__, "src", "verificacion.jl"))
	include(joinpath(@__DIR__, "src", "signatura.jl"))
	include(joinpath(@__DIR__, "src", "simulaciones.jl"))
	include(joinpath(@__DIR__, "src", "detectores.jl"))
	include(joinpath(@__DIR__, "src", "datos.jl"))
	include(joinpath(@__DIR__, "src", "auditoria.jl"))
	include(joinpath(@__DIR__, "src", "figuras.jl"))
end

# ╔═╡ c752390b-ffa1-51dd-a6fb-30a14b5cbd8a
TableOfContents(title="Contenido", depth=3)

# ╔═╡ d86a6d0c-76f9-58dc-8784-98e5c599a029
md"""
**Configuración de rutas (portable para GitHub).** En cualquier computador público sin acceso a los 5 GB de archivos Parquet confidenciales de la empresa distribuidora, el cuaderno carga los resultados agregados de `cache/*.json` y ejecuta todas las pruebas y figuras en segundos. Esos archivos no contienen lecturas de ningún medidor: sin los datos locales, la semana de ejemplo es simulada. Si se dispone de los Parquet crudos, basta definir `AMI_TESIS_DIR` y `AMI_PREVIO_DIR` (o editar la celda siguiente) para reconstruir desde los datos primarios:
"""

# ╔═╡ 222079ec-c11d-5979-b9e2-a6b2055ee90a
begin
	const CACHE  = joinpath(@__DIR__, "cache")
	const TESIS  = get(ENV, "AMI_TESIS_DIR",  "")
	const PREVIO = get(ENV, "AMI_PREVIO_DIR", "")
	const CRUDOS = isempty(TESIS) ? "" : joinpath(TESIS, "Raw_Processed")
end;

# ╔═╡ 89e75c4b-6916-5e4f-8415-bbac15b61974
import .NucleoReplica:
	MAG, FOR, VERDE, ROJO, VIAS_CONTRASTE, r3, r4,
	verifica, cumple, sin_material, tabla, marcador, resumen, tarjeta,
	semana, normalizar, signatura4, signaturas, niveles, producto, integral_iterada, PALABRAS,
	Φ, cuantil_normal, coalerta, jaccard_limite, jaccard_ind, jaccard_de, mejores,
	rangos, spearman, auc, enlace_simple,
	correr_simulaciones_marco,
	TIPOS, VISIBLES, CLASICOS, DE_FORMA, DETECTORES, DETECTOR, TIPO,
	anomalia, inyectar, Vistas, ajustar, evaluar, replicar,
	bloques, cohen, espectro, fila_jaccard, tasa, dr_vis, z2, calibracion,
	MESES, MODOS, DESCRIPTORES, RETARDOS, CORRIDAS_ESCALA,
	preparar, abrir_ventanas, abrir_indice, columnas, semanas_medidor,
	cargar_replicas, cargar_escalas_rehechas, cargar_referencia_publicada,
	construir_auditoria,
	fig_lectura, fig_idea, fig_umbral, fig_chen_simplex, fig_caminos, fig_treinta,
	fig_area, fig_reconstruccion, fig_paridad_tiempo, fig_giro, fig_paridad,
	fig_umbral_giro, fig_esquina, fig_velocidad, fig_frechet, fig_medidor,
	fig_semanas, fig_anomalias, fig_representaciones, fig_detectores,
	fig_geometria_maha, fig_cercania, fig_calibracion, fig_huella, fig_mapas,
	fig_mejores, fig_energia, fig_historial, fig_jaccard_publicado,
	fig_jaccard_replica, fig_cociente, fig_red, fig_cohen, fig_base,
	fig_asimetria, fig_trayectoria, fig_presupuesto_union, fig_final, fig_fiedler

# ╔═╡ 774d147c-1173-5788-84fa-eb5cd20be4bc
fig_lectura()

# ╔═╡ ff3f23f4-99e7-5f44-865d-1761fba76907
begin
	isfile(joinpath(CACHE, "resumen_carga.json")) || preparar(CRUDOS, CACHE)
	carga    = JSON.parsefile(joinpath(CACHE, "resumen_carga.json"))
	ventanas = abrir_ventanas(CACHE)
	indice   = abrir_indice(CACHE)
	sim      = correr_simulaciones_marco(CACHE)
	replica  = cargar_replicas(CACHE, ventanas, indice)
	rehecho  = cargar_escalas_rehechas(CACHE, ventanas, indice)
	ref      = cargar_referencia_publicada(CACHE; tesis_dir=TESIS, previo_dir=PREVIO, ventanas=ventanas, indice=indice)
	aud      = construir_auditoria(carga, ref, replica, rehecho, sim)
	nothing
end;

# ╔═╡ 76a7f7e9-3a9d-515a-8dfe-6ef6037eae67
md"""
# Detección de anomalías en medición avanzada: magnitud y forma de la curva de carga con signaturas de caminos rugosos
### Cuaderno de demostraciones y réplica verificable

**Sergio Duvan Nuñez Sanchez, Javier Alveiro Rosero García, Juan Carlos Galvis Arrieta** — *Universidad Nacional de Colombia*

Este documento acompaña al artículo principal con dos objetivos complementarios:

1. **Demostraciones rigurosas e intuitivas (nivel de Análisis Real):** cada proposición, lema y teorema del artículo se presenta con su intuición geométrica, sus hipótesis analíticas exactas (integración de Riemann–Stieltjes sobre símplices, integración por partes, teorema de Stone–Weierstrass, diferenciabilidad en media cuadrática en ``L^2``, teorema ergódico de Birkhoff, cotas de Fréchet–Hoeffding y proyecciones ortogonales) y su demostración completa paso a paso.
2. **Auditoría y réplica computacional independiente desde cero en Julia:** los 25 detectores no supervisados (13 de magnitud y 12 de signaturas), las 7 anomalías sintéticas y el preprocesamiento de las ``3\,483\,394`` ventanas semanales se reimplementaron íntegramente en Julia y se contrastan contra todas las cifras del artículo mediante **cinco vías independientes**.

### Arquitectura abierta en Git (`src/` y `cache/`)

Para mantener este cuaderno ágil y legible como documento matemático sin ocultar una sola línea de implementación, los algoritmos fundamentales se ejecutan en vivo aquí y la ingeniería completa reside en módulos limpios y auditables dentro de [`src/`](src/):

| Módulo en Git | Contenido auditable |
|:--|:--|
| [`src/signatura.jl`](src/signatura.jl) | Signatura truncada ``S^{(4)}(X)`` en ``O(L)`` por identidad de Chen, cuadratura de Riemann–Stieltjes, cópula gaussiana y ultramétrica minimax. |
| [`src/simulaciones.jl`](src/simulaciones.jl) | Difusiones de Langevin 2D no reversibles, escalamiento ``T^{-1/2}``, comparación frente a DTW y bootstrap de bloques móviles bajo mezcla ``\beta``. |
| [`src/detectores.jl`](src/detectores.jl) | Las 7 anomalías físicas, las 5 vistas (`aug`, `pca`, `sig2..4`), los 25 detectores desde cero, calibración ``\mathrm{AR}=0.10`` y corte espectral de Fiedler. |
| [`src/datos.jl`](src/datos.jl) | Ingesta con DuckDB desde Parquet crudos, caminos en 4 escalas y capa portable `cache/referencia_publicada.json` para ejecución pública sin datos privados. |
| [`src/auditoria.jl`](src/auditoria.jl) | Contraste automatizado de las **$(length(aud.todas)) afirmaciones y cifras** del artículo. |
| [`src/figuras.jl`](src/figuras.jl) | Diagramas geométricos de las demostraciones y gráficos comparativos publicado vs. réplica. |
"""

# ╔═╡ c34115ec-7197-585e-8c27-96e8544e2f7f
md"""
### Síntesis cuantitativa de la verificación ($(length(aud.todas)) comprobaciones)

Cada cifra o afirmación del artículo se evalúa por una o varias vías:
- **Valor exacto**: identidad matemática verificada a precisión de punto flotante (`Float64`/`Float32`);
- **Simulación**: experimento Monte Carlo con semilla determinista;
- **Conteo directo**: consulta exacta sobre los registros horarios y catálogos;
- **Tablas originales**: recálculo directo a partir de las matrices y puntuaciones guardadas por el estudio original;
- **Desde cero (Julia)**: reejecución completa del protocolo con los 25 detectores reescritos en Julia y un generador aleatorio independiente.

Los marcadores distinguen coincidencia en todos los decimales impresos (**✓ exacto**), diferencia dentro de la tolerancia predefinida o una unidad del último decimal (**≈ cercano**), afirmación confirmada sin comparar la cifra (**✓ se cumple**: respalda el fenómeno, no el valor) y discrepancia fuera de tolerancia (**✗ difiere**).

$(aud.resumen_global)
"""

# ╔═╡ 7e135b6f-aa55-5bf1-af0a-e4dfcc7f879c
md"""
# $(HTML("<a id='s1'></a>"))1. Separación entre magnitud y forma de la curva de carga

Una semana de medición horaria AMI es un vector ``w = (w_0, \dots, w_{L-1}) \in \mathbb{R}^L`` con ``L = 168`` lecturas de energía activa en Wh. Esta trayectoria admite una descomposición natural en dos componentes con significado físico y operativo distinto:

- **Magnitud** (``w`` en Wh, junto con su energía semanal ``E = \sum_{j=0}^{L-1} w_j`` y su pico ``\max_j w_j``): gobierna la facturación, el balance energético del transformador y la detección de sobrecargas o caídas abruptas.
- **Forma** (el perfil normalizado por mín–máx en ``[0, 1]^L``): captura la geometría temporal del hábito de consumo tras cocientar el grupo afín creciente ``w \mapsto a w + b\mathbf{1}`` (``a > 0``):

```math
\tilde{x}_j = \frac{w_j - \min_i w_i}{\max_i w_i - \min_i w_i}, \qquad (\text{con } \tilde{x} \equiv 0 \text{ si } \max_i w_i = \min_i w_i).
```

Todo detector no supervisado opera como una composición ``s = f \circ R``, donde ``R: \mathbb{R}^L \to \mathcal{Z}`` es la **representación** y ``f: \mathcal{Z} \to \mathbb{R}`` es el **puntuador**. Si una perturbación física ``T`` (por ejemplo, una derivación proporcional ``T(w) = \alpha w`` con ``\alpha \in (0.30, 0.60)``) deja invariante a ``R``, ningún algoritmo ``f`` —por sofisticado que sea— podrá distinguir ``T(w)`` de ``w``.
"""

# ╔═╡ 78217642-666f-5fb6-b6ef-db6cc6691f0d
fig_idea()

# ╔═╡ 3c48ffeb-6db7-5233-abfb-70570a99fa38
# Comprobación en vivo sobre la semana de ejemplo (168 h; real con los datos locales, simulada sin ellos):
let w = ref.semana_ejemplo
	w_derivada = 0.45 .* w .+ 120.0   # transformación afín creciente a·w + b (a = 0.45 > 0)
	error_forma     = norm(normalizar(w) - normalizar(w_derivada), Inf)
	error_signatura = norm(signatura4(normalizar(w)) - signatura4(normalizar(w_derivada)), Inf)
	(; error_max_forma = error_forma, error_max_signatura_30D = error_signatura)
end

# ╔═╡ 85a199bc-3bce-5b4f-831f-a96b1ad92e61
md"""
# $(HTML("<a id='s2'></a>"))2. Fundamentos matemáticos y demostraciones completas

Esta sección desarrolla con rigor analítico y respaldo visual los teoremas que gobiernan todo el artículo. Suponemos familiaridad con análisis real básico (integración de Riemann–Stieltjes, integración por partes, teorema de Fubini, aproximación de Stone–Weierstrass en ``C([0,1])``, espacios ``L^2`` y proyecciones ortogonales).

---

## $(HTML("<a id='s2.1'></a>"))2.1 Grupos de invariancia, ceguera exacta, ceguera en ley y fusión

Sea ``(\mathcal{W}, \mathcal{B}(\mathcal{W}), \mathbb{P}_{\mathrm{ref}})`` el espacio de probabilidad de las ventanas de referencia con ``\mathcal{W} = \mathbb{R}^L``. Un detector es una función medible ``s = f \circ R : \mathcal{W} \to \mathbb{R}`` acompañada de un umbral ``\tau \in \mathbb{R}`` calibrado para fijar la **tasa de alerta** ``\mathrm{AR} = \mathbb{P}_{\mathrm{ref}}(s(W) > \tau) = p`` (en todo el estudio, ``p = 0.10``). Dada una transformación medible ``T: \mathcal{W} \to \mathcal{W}`` (o transformación aleatoria ``T_\Theta`` independiente de ``W``), su **tasa de detección** es ``\mathrm{DR}(T) = \mathbb{P}(s(T(W)) > \tau)``.
"""

# ╔═╡ b879634b-608e-5647-8c7b-af1dbf7b35f1
fig_umbral()

# ╔═╡ 76a7411d-1c53-5796-bea8-28628e05ff0d
tarjeta("teorema", "Definición 1 y Proposiciones 1–3 (Ceguera y Fusión)", """
Sea <i>G<sub>R</sub></i> = {<i>T</i> : ℝ<sup><i>L</i></sup> → ℝ<sup><i>L</i></sup> biyectiva y medible | <i>R</i> ∘ <i>T</i> = <i>R</i>} el <b>grupo de invariancia</b> de la representación <i>R</i>.<br>
<b>1. Ceguera exacta (Prop. 1):</b> Si <i>T</i> ∈ <i>G<sub>R</sub></i> (o <i>T<sub>Θ</sub></i> ∈ <i>G<sub>R</sub></i> c.s. con <i>Θ</i> ⊥ <i>W</i>), entonces <i>s</i>(<i>T</i>(<i>w</i>)) = <i>s</i>(<i>w</i>) para todo <i>w</i> ∈ ℝ<sup><i>L</i></sup> y todo puntuador <i>f</i>. En consecuencia, DR(<i>T</i>) = AR, y en una muestra independiente de tamaño <i>M</i> la tasa empírica satisface E[DR<sub><i>M</i></sub>] = AR con desviación típica √(AR(1 − AR)/<i>M</i>).<br>
<b>2. Ceguera en ley (Prop. 2):</b> Si <i>T</i><sub>*</sub>ℙ<sub>ref</sub> = ℙ<sub>ref</sub> (es decir, <i>T</i>(<i>W</i>) tiene la misma distribución que <i>W</i>), entonces para <i>cualquier</i> representación y puntuador medible <i>s</i>, el área bajo la curva ROC (contando empates con peso ½) vale exactamente AUC(<i>s</i>) = ½.<br>
<b>3. Fusión de representaciones (Prop. 3):</b> Para el par conjunto <i>R</i><sub>12</sub>(<i>w</i>) = (<i>R</i><sub>1</sub>(<i>w</i>), <i>R</i><sub>2</sub>(<i>w</i>)), se cumple <i>G</i><sub>(<i>R</i><sub>1</sub>,<i>R</i><sub>2</sub>)</sub> = <i>G</i><sub><i>R</i><sub>1</sub></sub> ∩ <i>G</i><sub><i>R</i><sub>2</sub></sub>.
""")

# ╔═╡ 09fead45-48fe-526f-9993-97b035b3b020
md"""
**Demostración (Análisis Real).**

1. *Estructura de grupo y ceguera exacta:* Si ``T_1, T_2 \in G_R``, entonces ``R \circ (T_1 \circ T_2) = (R \circ T_1) \circ T_2 = R \circ T_2 = R``, y al ser ``T_1`` biyectiva, ``R = R \circ T_1 \circ T_1^{-1} = R \circ T_1^{-1}``, luego ``G_R`` es un subgrupo de biyecciones medibles. Para ``T_\theta \in G_R``, la identidad puntual ``s(T_\theta(w)) = f(R(T_\theta(w))) = f(R(w)) = s(w)`` implica ``\mathbf{1}_{\{s(T_\theta(w)) > \tau\}} = \mathbf{1}_{\{s(w) > \tau\}}`` para todo ``w`` (sin importar si la distribución de ``s(W)`` posee átomos en ``\tau``). Integrando respecto a ``\mathbb{P}_{\mathrm{ref}} \otimes \mathbb{P}_\Theta`` mediante el teorema de Fubini–Tonelli:
   ```math
   \mathrm{DR} = \int \left(\int \mathbf{1}_{\{s(T_\theta(w)) > \tau\}}\,\mathrm{d}\mathbb{P}_{\mathrm{ref}}(w)\right)\mathrm{d}\mathbb{P}_\Theta(\theta) = \int \mathrm{AR}\,\mathrm{d}\mathbb{P}_\Theta(\theta) = \mathrm{AR}.
   ```
   Para ``M`` realizaciones i.i.d. ``W_1^*, \dots, W_M^* \sim \mathbb{P}_{\mathrm{ref}}``, las variables ``\mathbf{1}_{\{s(T_{\Theta_m}(W_m^*)) > \tau\}}`` son Bernoulli i.i.d. de parámetro ``\mathrm{AR}``, cuya media tiene varianza ``\mathrm{AR}(1-\mathrm{AR})/M``.
2. *Ceguera en ley:* Sean ``W, W' \sim \mathbb{P}_{\mathrm{ref}}`` independientes. Como ``T_* \mathbb{P}_{\mathrm{ref}} = \mathbb{P}_{\mathrm{ref}}``, las variables reales ``U = s(T(W))`` y ``V = s(W')`` son independientes e idénticamente distribuidas. En particular, la medida producto de ``(U, V)`` en ``\mathbb{R}^2`` es invariante bajo la reflexión ``(u, v) \mapsto (v, u)``, por lo que ``\Pr(U > V) = \Pr(V > U)``. De la partición disjunta ``\mathbb{R}^2 = \{u > v\} \sqcup \{u < v\} \sqcup \{u = v\}`` resulta ``2\Pr(U > V) + \Pr(U = V) = 1``, es decir,
   ```math
   \mathrm{AUC}(s) := \Pr(U > V) + \tfrac{1}{2}\Pr(U = V) = \tfrac{1}{2}.
   ```
3. *Fusión:* Dos pares ordenados coinciden en ``\mathcal{Z}_1 \times \mathcal{Z}_2`` si y sólo si coinciden coordenada a coordenada: ``(R_1(Tw), R_2(Tw)) = (R_1(w), R_2(w)) \; \forall w \iff (R_1 \circ T = R_1 \;\wedge\; R_2 \circ T = R_2)``. ``\blacksquare``
"""

# ╔═╡ 2d5c8d04-7d1a-5b15-ad9b-55a26c8cb1ac
md"""
---

## $(HTML("<a id='s2.2'></a>"))2.2 La signatura truncada en ``BV([0,1]; \mathbb{R}^2)``: Chen, unicidad y orden temporal

Dada la ventana normalizada ``\tilde{x} \in [0, 1]^L``, construimos la interpolación lineal a trozos con canal temporal monótono ``X = (X^t, X^x) : [0, 1] \to \mathbb{R}^2`` que une los nodos ``X(j/(L-1)) = (j/(L-1), \tilde{x}_j)`` para ``j = 0, \dots, L-1``.

Como ``X`` es continua y lineal a trozos, pertenece al espacio de variación acotada ``C([0,1]; \mathbb{R}^2) \cap BV([0,1]; \mathbb{R}^2)`` (de hecho, es absolutamente continua con derivada constante a trozos ``\dot{X} \in L^\infty([0,1]; \mathbb{R}^2)``). Por tanto, para cada palabra ``I = (i_1, \dots, i_k) \in \{t, x\}^k``, la integral iterada sobre el ``k``-símplex abierto ``\Delta_k[0,1] = \{0 < u_1 < \cdots < u_k < 1\}``,

```math
S^{i_1 \cdots i_k}(X) = \int_{\Delta_k[0,1]} \mathrm{d}X^{i_1}_{u_1} \cdots \mathrm{d}X^{i_k}_{u_k} = \int_{0 < u_1 < \cdots < u_k < 1} \dot{X}^{i_1}(u_1) \cdots \dot{X}^{i_k}(u_k)\,\mathrm{d}u_1 \cdots \mathrm{d}u_k,
```

está definida sin ambigüedad en sentido clásico de Riemann–Stieltjes y de Lebesgue (no requiere elección Itô vs. Stratonovich porque la variación cuadrática es idénticamente nula y las diagonales ``\{u_r = u_{r+1}\}`` tienen medida de Lebesgue nula en ``\mathbb{R}^k``). Truncada al nivel ``n``, vive en ``\bigoplus_{k=1}^n (\mathbb{R}^2)^{\otimes k}`` de dimensión ``D_n = \sum_{k=1}^n 2^k = 2^{n+1} - 2`` (``6, 14, 30`` para ``n = 2, 3, 4``).
"""

# ╔═╡ c1f05ad4-5df2-5ed9-96ad-7d944575e252
fig_caminos()

# ╔═╡ 46a8af57-c8da-5921-ace7-795dfd1d8f07
md"""
### Identidad de Chen: geometría de Fubini sobre el símplex

¿Por qué una colección de ``30`` integrales múltiples acopladas puede calcularse en una sola pasada lineal ``O(L)`` sobre la ventana? La razón analítica es que partir el intervalo de tiempo ``[0, 1]`` en ``c \in (0, 1)`` descompone el símplex ``\Delta_k[0, 1]`` en productos cartesianos de símplices de menor dimensión donde las variables quedan **desacopladas**, permitiendo aplicar el teorema de Fubini.
"""

# ╔═╡ c15a7165-e03a-5849-b55e-41a8d09ef3bc
fig_chen_simplex()

# ╔═╡ c08266cc-88ca-58af-83e6-862c736f26fd
md"""
**Proposición 4(i) (Identidad de Chen y exponencial de un tramo recto).** *Si ``X : [a, b] \to \mathbb{R}^d`` es continua de variación acotada y para ``c \in (a, b)`` denotamos ``Y = X|_{[a,c]}`` y ``Z = X|_{[c,b]}``, entonces en el álgebra tensorial ``T((\mathbb{R}^d))`` (con ``S^{(0)} \equiv 1``) se cumple ``S(X) = S(Y) \otimes S(Z)``, esto es:*

```math
S^{(k)}(X) = \sum_{j=0}^k S^{(j)}(Y) \otimes S^{(k-j)}(Z).
```

*Además, si ``X`` es afín en ``[a,b]`` con incremento ``e = X_b - X_a \in \mathbb{R}^d``, entonces ``S^{(k)}(X) = e^{\otimes k} / k!``.*

**Demostración.**
1. *Partición del símplex salvo medida nula:* Para todo ``(u_1, \dots, u_k) \in \Delta_k[a, b]`` fuera de la unión finita de hiperplanos ``H_c = \bigcup_{m=1}^k \{u_m = c\}``, existe un único índice ``j \in \{0, 1, \dots, k\}`` tal que ``a < u_1 < \cdots < u_j < c < u_{j+1} < \cdots < u_k < b``. Como ``X`` es continua, las medidas de Lebesgue–Stieltjes ``\mu_{i_m} = \mathrm{d}X^{i_m}`` son no atómicas (``\mu_{i_m}(\{c\}) = 0``), por lo que la medida producto ``\mu_{i_1} \otimes \cdots \otimes \mu_{i_k}`` asigna masa cero a ``H_c``. Así,
   ```math
   \Delta_k[a, b] \setminus H_c = \bigsqcup_{j=0}^k \Big(\Delta_j[a, c] \times \Delta_{k-j}[c, b]\Big).
   ```
2. *Factorización por Fubini:* Sobre la ``j``-ésima pieza ``\Delta_j[a, c] \times \Delta_{k-j}[c, b]``, las primeras ``j`` coordenadas y las últimas ``k-j`` varían en dominios independientes. Por el teorema de Fubini para medidas signadas finitas (variación total finita al estar ``X \in BV``):
   ```math
   \int_{\Delta_j[a,c] \times \Delta_{k-j}[c,b]} \mathrm{d}X^{i_1}_{u_1}\cdots \mathrm{d}X^{i_k}_{u_k} = \left(\int_{\Delta_j[a,c]} \mathrm{d}Y^{i_1}_{u_1}\cdots \mathrm{d}Y^{i_j}_{u_j}\right)\left(\int_{\Delta_{k-j}[c,b]} \mathrm{d}Z^{i_{j+1}}_{u_{j+1}}\cdots \mathrm{d}Z^{i_k}_{u_k}\right).
   ```
   Sumando sobre ``j = 0, \dots, k`` para cada multiíndice ``(i_1, \dots, i_k)`` se obtiene ``S^{(k)}(X) = \sum_{j=0}^k S^{(j)}(Y) \otimes S^{(k-j)}(Z)``.
3. *Tramo recto:* Si ``X(u) = X_a + \frac{u-a}{b-a} e``, el cambio afín ``v_m = \frac{u_m - a}{b - a}`` da ``\mathrm{d}X_u = e\,\mathrm{d}v`` y ``S^{(k)}(X) = e^{\otimes k} \mathrm{Vol}(\Delta_k[0,1])``. El grupo simétrico ``\mathfrak{S}_k`` particiona ``(0,1)^k`` (salvo diagonales de medida nula) en ``k!`` símplices isométricos ``\{0 < v_{\sigma(1)} < \cdots < v_{\sigma(k)} < 1\}``, luego ``\mathrm{Vol}(\Delta_k[0,1]) = 1/k!``. ``\blacksquare``
"""

# ╔═╡ 0558f041-0e49-5a05-b328-e584c24db984
# Verificación numérica en vivo de Chen y de las 30 integrales iteradas:
marcador(aud.V_chen)

# ╔═╡ 5c63d168-1744-5119-b3aa-b6e13cdc17be
fig_treinta()

# ╔═╡ 0223996a-4817-572c-acc8-af8751d60d46
md"""
### Lectura física de los niveles 1 y 2: integración por partes y área cuerda–perfil

Sea ``m = \int_0^1 \tilde{x}(t)\,\mathrm{d}t \in [0, 1]`` el *factor de carga relativo* (fracción media del rango valle–pico en que permanece la semana).

**Proposición 4(iii).** *Para todo camino continuo de variación acotada ``X(t) = (t, \tilde{x}(t))`` en ``[0, 1]``:*
1. ``S^t = 1`` *y* ``S^x = \tilde{x}(1) - \tilde{x}(0)``;
2. ``S^{xt} = m - \tilde{x}(0)`` *y* ``S^{tx} = \tilde{x}(1) - m``, *cumpliendo la relación shuffle* ``S^{tx} + S^{xt} = S^t S^x``;
3. *El área de Lévy vale* ``A^{tx} = \tfrac{1}{2}(S^{tx} - S^{xt}) = \tfrac{1}{2}\big(\tilde{x}(0) + \tilde{x}(1)\big) - m = \int_0^1 \big[\ell_{\mathrm{cuerda}}(t) - \tilde{x}(t)\big]\,\mathrm{d}t``, *donde ``\ell_{\mathrm{cuerda}}(t) = (1-t)\tilde{x}(0) + t\tilde{x}(1)``.*

**Demostración.** El nivel 1 es el teorema fundamental para integrales de Stieltjes: ``S^t = \int_0^1 \mathrm{d}t = 1`` y ``S^x = \int_0^1 \mathrm{d}\tilde{x}(t) = \tilde{x}(1) - \tilde{x}(0)``. En el nivel 2:
- ``S^{xt} = \int_0^1 \big(\int_0^{u_2} \mathrm{d}\tilde{x}(u_1)\big)\,\mathrm{d}u_2 = \int_0^1 \big(\tilde{x}(u_2) - \tilde{x}(0)\big)\,\mathrm{d}u_2 = m - \tilde{x}(0)``.
- Para ``S^{tx} = \int_0^1 \big(\int_0^{u_2} \mathrm{d}u_1\big)\,\mathrm{d}\tilde{x}(u_2) = \int_0^1 u\,\mathrm{d}\tilde{x}(u)``, aplicamos la fórmula de integración por partes de Riemann–Stieltjes (válida porque ``u`` y ``\tilde{x}`` son continuas y de variación acotada):
  ```math
  S^{tx} = \big[u\,\tilde{x}(u)\big]_0^1 - \int_0^1 \tilde{x}(u)\,\mathrm{d}u = \tilde{x}(1) - m.
  ```
Sumando y restando ambas expresiones se obtienen ``S^{tx} + S^{xt} = \tilde{x}(1) - \tilde{x}(0)`` y ``A^{tx} = \tfrac{1}{2}(\tilde{x}(0) + \tilde{x}(1)) - m``. Como ``\int_0^1 \ell_{\mathrm{cuerda}}(t)\,\mathrm{d}t = \tfrac{1}{2}(\tilde{x}(0) + \tilde{x}(1))``, ``A^{tx}`` es exactamente el área con signo entre la cuerda y el perfil (negativa cuando la curva se sostiene por encima de su cuerda). ``\blacksquare``
"""

# ╔═╡ 725bec48-5498-5a87-a80f-ca85588734a1
fig_area()

# ╔═╡ 87bf216c-e9b8-558c-92f6-3b24a5986e30
marcador(aud.V_fisica)

# ╔═╡ 57047433-06d6-521a-bdb2-31baad60e4d6
md"""
### Unicidad con canal temporal: una demostración elemental vía Stone–Weierstrass

El teorema general de Hambly y Lyons (2010) prueba que la signatura determina cualquier camino de variación acotada salvo equivalencia arbórea (*tree-like equivalence*). Cuando una coordenada es estrictamente monótona como el tiempo ``t``, no existen excursiones arbóreas y podemos dar una demostración directa y constructiva usando únicamente análisis real clásico.

**Proposición 4(ii) (Unicidad).** *Sean ``\tilde{x}^{(1)}, \tilde{x}^{(2)} \in C([0,1]) \cap BV([0,1])`` dos perfiles normalizados por mín–máx en ``[0, 1]``. Si ``S(t, \tilde{x}^{(1)}) = S(t, \tilde{x}^{(2)})`` en todos los niveles, entonces ``\tilde{x}^{(1)}(t) = \tilde{x}^{(2)}(t)`` para todo ``t \in [0, 1]``.*

**Demostración.**
1. *Extracción de momentos polinomiales:* Para cada ``k \ge 1``, consideremos la coordenada de nivel ``k+1`` asociada a la palabra ``x \underbrace{t \cdots t}_{k}``. Fijado ``v = u_1 \in (0, 1)``, las ``k`` variables temporales restantes recorren el símplex ``\{v < u_2 < \cdots < u_{k+1} < 1\}``, cuyo volumen es ``(1-v)^k / k!``. Integrando por partes respecto a ``\tilde{x}(v) - \tilde{x}(0)`` (los términos de frontera en ``v=0`` y ``v=1`` se anulan idénticamente):
   ```math
   S^{x t \cdots t}(X) = \int_0^1 \frac{(1-v)^k}{k!}\,\mathrm{d}\big(\tilde{x}(v) - \tilde{x}(0)\big) = \left[\frac{(1-v)^k}{k!}\big(\tilde{x}(v)-\tilde{x}(0)\big)\right]_0^1 + \int_0^1 \big(\tilde{x}(v) - \tilde{x}(0)\big)\frac{(1-v)^{k-1}}{(k-1)!}\,\mathrm{d}v.
   ```
2. *Ortogonalidad a todo polinomio:* Definiendo ``y^{(r)}(v) = \tilde{x}^{(r)}(v) - \tilde{x}^{(r)}(0) \in C([0,1])``, la igualdad ``S(t, \tilde{x}^{(1)}) = S(t, \tilde{x}^{(2)})`` implica que ``\delta(v) := y^{(1)}(v) - y^{(2)}(v)`` satisface ``\int_0^1 \delta(v)(1-v)^j\,\mathrm{d}v = 0`` para todo entero ``j = k-1 \ge 0``. Como ``\{(1-v)^j\}_{j \ge 0}`` genera el álgebra ``\mathbb{R}[v]`` de todos los polinomios, por linealidad ``\int_0^1 \delta(v) p(v)\,\mathrm{d}v = 0`` para todo ``p \in \mathbb{R}[v]``.
3. *Paso al límite uniforme (Weierstrass):* Como ``\delta \in C([0,1])``, por el teorema de aproximación de Weierstrass existe una sucesión ``(p_n) \subset \mathbb{R}[v]`` tal que ``\|p_n - \delta\|_\infty \to 0``. Entonces:
   ```math
   \int_0^1 \delta(v)^2\,\mathrm{d}v = \int_0^1 \delta(v)\big(\delta(v) - p_n(v)\big)\,\mathrm{d}v \le \|\delta\|_\infty \|\delta - p_n\|_\infty \xrightarrow[n\to\infty]{} 0.
   ```
   Como ``\delta^2 \ge 0`` es continua en ``[0, 1]`` y su integral es nula, ``\delta \equiv 0``, luego ``y^{(1)} \equiv y^{(2)}``.
4. *Recuperación del valor inicial:* Si ``y^{(1)} \equiv 0``, ambos perfiles son constantes y la normalización los envía a ``0``. Si no son constantes, ambos perfiles normalizados cumplen ``\min_{v \in [0,1]} \tilde{x}^{(r)}(v) = 0``, de donde ``\tilde{x}^{(r)}(0) = -\min_{v \in [0,1]} y^{(r)}(v)`` también coincide, probando ``\tilde{x}^{(1)} \equiv \tilde{x}^{(2)}``. ``\blacksquare``
"""

# ╔═╡ 17e50832-5af2-539a-9a18-4e9530102736
fig_reconstruccion()

# ╔═╡ 0f4cb916-2597-5ef0-8593-fb3795a8e742
md"""
### Por qué el área de Lévy ``A^{tx}`` es par y el sentido del recorrido nace en el nivel 3

Sea ``(\mathcal{R}\tilde{x})(t) = \tilde{x}(1 - t)`` el operador involutivo de inversión temporal del perfil (``\mathcal{R}^2 = \mathrm{id}``). Un punto sutil y fundamental del artículo es que **en ``X = (t, \tilde{x}(t))`` el tiempo ``t`` sigue avanzando de ``0`` a ``1`` mientras sólo se invierte ``\tilde{x}``**. Por ello:

- ``A^{tx}(\mathcal{R}\tilde{x}) = \tfrac{1}{2}\big(\tilde{x}(1) + \tilde{x}(0)\big) - \int_0^1 \tilde{x}(1-t)\,\mathrm{d}t = A^{tx}(\tilde{x})``: **el área de Lévy ``A^{tx}`` es exactamente par** para cualquier perfil (cerrado o abierto).
- Si además el perfil es cerrado (``\tilde{x}(0) = \tilde{x}(1)``, típico de un ciclo diario o semanal que empieza y termina de madrugada), entonces ``S^x = 0``, ``S^{xx} = 0``, y **todas las coordenadas de los niveles 1 y 2 son ``\mathcal{R}``-pares**.
- En cambio, en el nivel 3 la fórmula de momentos con ``k = 2`` entrega ``S^{xtt}(\tilde{x}) = \int_0^1 (\tilde{x}(t) - \tilde{x}(0))(1 - t)\,\mathrm{d}t``. Haciendo el cambio ``u = 1 - t`` en ``S^{xtt}(\mathcal{R}\tilde{x})`` y restando:

```math
S^{xtt}(\tilde{x}) - S^{xtt}(\mathcal{R}\tilde{x}) = \int_0^1 \big(\tilde{x}(t) - \tilde{x}(0)\big)(1 - 2t)\,\mathrm{d}t.
```

El núcleo ``P_1(t) = 1 - 2t`` es el primer polinomio de Legendre antisimétrico en ``[0, 1]``: pesa con signo positivo la primera mitad de la ventana y con signo negativo la segunda. Por tanto, ``u(\tilde{x}) = S^{(3)}(\tilde{x}) - S^{(3)}(\mathcal{R}\tilde{x})`` es un **rasgo ``\mathcal{R}``-impar** (``u \circ \mathcal{R} = -u``) que distingue el sentido temporal siempre que el perfil no tenga simetría temporal equilibrada.
"""

# ╔═╡ 31044b07-97df-5b75-9aa4-e81c1e988495
fig_paridad_tiempo()

# ╔═╡ bc7948af-587d-5097-8f85-47fe534dbbe2
marcador(aud.V_orden)

# ╔═╡ 63d13234-5877-5ac0-b539-1dc861350758
md"""
---

## $(HTML("<a id='s2.3'></a>"))2.3 Teorema de paridad, información de Fisher nula y velocidad ``T^{-1/2}``

Los descriptores espectrales (módulo de la DFT / periodograma), distribucionales (histograma, cuantiles, momentos marginales) y de autocovarianza ``\gamma(h)`` son invariantes bajo la inversión temporal ``g`` (son ``g``-pares: ``\varphi \circ g = \varphi``). El siguiente teorema explica rigurosamente qué pierden.
"""

# ╔═╡ 44507cdc-bff1-5b91-a9a0-91855e1f2175
tarjeta("teorema", "Teorema 1 (Paridad e Información de Fisher Nula) y Escalamiento Asintótico", """
Sea <i>g</i> : 𝒲 → 𝒲 una involución medible (<i>g</i> ∘ <i>g</i> = id) y {<i>P<sub>a</sub></i>}<sub><i>a</i>∈(−ε,ε)</sub> una familia de medidas de probabilidad dominadas por una medida σ-finita ν tal que <i>g</i><sub>*</sub><i>P<sub>a</sub></i> = <i>P<sub>−a</sub></i>. Sea φ : 𝒲 → 𝒴 una representación <i>g</i>-par (φ ∘ <i>g</i> = φ).<br>
<b>(i) Indistinguibilidad de signo:</b> φ<sub>*</sub><i>P<sub>a</sub></i> = φ<sub>*</sub><i>P<sub>−a</sub></i> para todo <i>a</i>.<br>
<b>(ii) Información de Fisher nula en el origen:</b> Si {<i>P<sub>a</sub></i>} es diferenciable en media cuadrática (DQM) en <i>a</i> = 0, la información de Fisher sobre <i>a</i> en <i>a</i> = 0 contenida en φ(<i>W</i>) es idénticamente nula: <i>I</i><sub>φ</sub>(0) = 0.<br>
<b>(iii) Umbral de detección en ventanas largas <i>T</i>:</b> Para promedios ergódicos con TCL (varianza <i>O</i>(<i>T</i><sup>−1</sup>)), un rasgo <i>g</i>-impar con derivada no nula en 0 detecta asimetrías de orden <i>a</i> ≍ <i>T</i><sup>−1/2</sup>, mientras que cualquier rasgo <i>g</i>-par requiere <i>a</i> ≍ <i>T</i><sup>−1/4</sup>.
""")

# ╔═╡ c465debc-c19f-5a04-9472-1cdc40eef524
md"""
**Demostración.**
1. *Igualdad de leyes imagen:* Para todo medible ``B \subseteq \mathcal{Y}``, como ``\varphi^{-1}(B) = (\varphi \circ g)^{-1}(B) = g^{-1}(\varphi^{-1}(B))``, tenemos
   ```math
   (\varphi_* P_a)(B) = P_a\big(\varphi^{-1}(B)\big) = P_a\big(g^{-1}(\varphi^{-1}(B))\big) = (g_* P_a)\big(\varphi^{-1}(B)\big) = P_{-a}\big(\varphi^{-1}(B)\big) = (\varphi_* P_{-a})(B).
   ```
2. *Anulación en ``L^2`` de la derivada de Hellinger:* La diferenciabilidad en media cuadrática de ``\{P_a\}`` en ``a = 0`` se preserva bajo cualquier aplicación medible ``\varphi`` (por desigualdad de Cauchy–Schwarz / contracción ``L^2`` de la esperanza condicional del *score*, cf. van der Vaart, 1998, Lema 7.6). Sea ``p_a = \mathrm{d}(\varphi_* P_a)/\mathrm{d}\mu`` la densidad respecto a ``\mu = \varphi_* \nu`` (o medida dominante en ``\mathcal{Y}``). Existe ``h \in L^2(\mu)`` tal que
   ```math
   \left\|\sqrt{p_a} - \sqrt{p_0} - a h\right\|_{L^2(\mu)} = o(|a|), \qquad a \to 0.
   ```
   Por (i), ``p_a = p_{-a}`` ``\mu``-c.t.p., luego ``\sqrt{p_a} = \sqrt{p_{-a}}`` en ``L^2(\mu)``. Restando las expansiones en ``+a`` y ``-a`` por desigualdad triangular:
   ```math
   2|a|\,\|h\|_{L^2(\mu)} = \left\|(\sqrt{p_a} - \sqrt{p_0} - a h) - (\sqrt{p_{-a}} - \sqrt{p_0} + a h)\right\|_{L^2(\mu)} = o(|a|).
   ```
   Dividiendo por ``|a| > 0`` y haciendo ``a \to 0`` se sigue ``\|h\|_{L^2(\mu)} = 0``, por lo que ``I_\varphi(0) = 4\|h\|_{L^2(\mu)}^2 = 0``.
3. *Escalamiento ``T^{-1/2}`` vs. ``T^{-1/4}``:* Sea ``\bar{U}_T`` un estadístico promedio en ``[0, T]`` con media ``\mu(a) = \mathbb{E}_a[\bar{U}_T]`` de clase ``C^2`` cerca de ``0`` y desviación típica ``\sigma_T \asymp T^{-1/2}``. Si ``\bar{U}_T`` es ``g``-impar, ``\mu(-a) = -\mu(a) \implies \mu(0) = 0`` y ``\mu(a) = \mu'(0) a + O(a^3)``; cuando ``\mu'(0) \neq 0``, la razón señal-ruido ``|\mu(a)|/\sigma_T \asymp \sqrt{T}|a|`` es ``O(1)`` para ``a \asymp T^{-1/2}``. Si ``\bar{U}_T`` es ``g``-par, ``\mu(-a) = \mu(a) \implies \mu'(0) = 0`` y ``\mu(a) - \mu(0) = \tfrac{1}{2}\mu''(0) a^2 + O(a^4)``, exigiendo ``\sqrt{T} a^2 \asymp 1 \iff a \asymp T^{-1/4}``. ``\blacksquare``

**Verificación en difusiones de Langevin no reversibles.** Simulamos en ``\mathbb{R}^2`` la EDE ``\mathrm{d}Z_t = (-\nabla U(Z_t) + a R\nabla U(Z_t))\,\mathrm{d}t + \sqrt{2}\,\mathrm{d}B_t``, donde ``R(x,y) = (-y, x)``. Como ``\operatorname{div}(R\nabla U \, e^{-U}) = e^{-U}(\operatorname{div}(R\nabla U) - \langle R\nabla U, \nabla U\rangle) = 0`` (por igualdad de derivadas cruzadas ``-\partial_{xy}U + \partial_{yx}U = 0`` y ortogonalidad ``R\nabla U \perp \nabla U``), la ley estacionaria marginal es ``\propto e^{-U(z)}`` para **todo** ``a``, mientras que invertir el tiempo envía ``P_a \mapsto P_{-a}``. En un camino espacial 2D ``(X_t, Y_t)`` ambos canales se invierten, por lo que el área de Lévy espacial ``A^{XY} = \tfrac{1}{2}(S^{XY} - S^{YX})`` sí es ``g``-impar.
"""

# ╔═╡ 0091353a-1385-5670-ada4-42f7843d2ad6
fig_giro()

# ╔═╡ 940d57d2-a807-5b2f-910f-1704d26a5963
fig_paridad(sim)

# ╔═╡ a9212339-4def-5611-8aa2-da0fa6e88747
marcador(aud.V_paridad)

# ╔═╡ 35bca566-1f2c-5cbf-a0ef-78001bd01f69
fig_umbral_giro(sim)

# ╔═╡ bacca462-270a-5594-9eb9-73a954a7c48c
marcador(vcat(aud.V_umbral, aud.V_ventaja))

# ╔═╡ 5f0c3b52-7a0e-5d11-9c55-2f6d1b8a4e01
let u(v) = join(string.(v), ", ", " y ")
	Markdown.parse("""
**Qué confirman estas dos tablas y qué no.** El código de estos experimentos del artículo no está entre los archivos del estudio, así que cada enunciado se repite aquí con un experimento propio. En tres filas se confirma el fenómeno, **no el valor**:

- **Rasgo impar:** detecta el giro con un AUC de $(u(r3(c.auc[13]) for c in sim.paridad)); el artículo da 0.85 y 0.84.
- **Ventaja sobre los rasgos clásicos:** aquí es de $(u(r3(v.signatura - v.clasico) for v in sim.ventaja)); el artículo da de +0.10 a +0.13.
- **Rapidez frente a DTW:** aquí la signatura es $(u(round(Int, c.veces) for c in sim.costo_dtw)) veces más rápida; el artículo da 312. Este factor depende del equipo, de la implementación y de la longitud de la serie.
""")
end

# ╔═╡ 501415b8-c4b2-542c-abd7-48559b24189a
md"""
---

## $(HTML("<a id='s2.4'></a>"))2.4 El foso de Jaccard: límite ergódico vía cópulas y cotas de Fréchet–Hoeffding

Dados dos detectores ``s_A, s_B`` que marcan las fracciones ``p_A, p_B \in (0, 1)`` de puntuaciones más altas en ``N`` ventanas (conjuntos ``\mathcal{D}_A, \mathcal{D}_B`` de tamaños ``\lceil p_A N \rceil, \lceil p_B N \rceil``), el índice de Jaccard ``J_N = |\mathcal{D}_A \cap \mathcal{D}_B| / |\mathcal{D}_A \cup \mathcal{D}_B|`` mide el acuerdo exclusivamente en la cola operativa.
"""

# ╔═╡ 966ca381-9d4a-5877-8254-f5f9ea7472ba
tarjeta("teorema", "Teoremas 2–4 y Proposición 5 (Estructura Asintótica del Índice de Jaccard)", """
<b>1. Límite como cola de una cópula (Teo. 2):</b> Si (<i>W<sub>t</sub></i>)<sub><i>t</i>≥1</sub> es estacionaria y ergódica, y las funciones de distribución marginales <i>F<sub>A</sub>, F<sub>B</sub></i> de (<i>s<sub>A</sub></i>(<i>W</i>), <i>s<sub>B</sub></i>(<i>W</i>)) son continuas y estrictamente crecientes en sus cuantiles <i>q<sub>A</sub> = F<sub>A</sub></i><sup>−1</sup>(1−<i>p<sub>A</sub></i>) y <i>q<sub>B</sub> = F<sub>B</sub></i><sup>−1</sup>(1−<i>p<sub>B</sub></i>), con cópula conjunta <i>C</i>, entonces casi seguramente:<br>
&emsp;<i>J<sub>N</sub></i> → <i>J</i> = π / (<i>p<sub>A</sub></i> + <i>p<sub>B</sub></i> − π), &emsp;donde &emsp;π = <i>p<sub>A</sub></i> + <i>p<sub>B</sub></i> − 1 + <i>C</i>(1 − <i>p<sub>A</sub></i>, 1 − <i>p<sub>B</sub></i>).<br>
Bajo independencia <i>C</i>(<i>u, v</i>) = <i>uv</i>, π = <i>p<sub>A</sub>p<sub>B</sub></i> y <i>J</i><sub>ind</sub> = <i>p<sub>A</sub>p<sub>B</sub></i> / (<i>p<sub>A</sub></i> + <i>p<sub>B</sub></i> − <i>p<sub>A</sub>p<sub>B</sub></i>) (para <i>p<sub>A</sub> = p<sub>B</sub> = 0.10</i>, <i>J</i><sub>ind</sub> = 1/19 ≈ 0.0526).<br>
<b>2. Normalidad asintótica y bootstrap de bloques (Teo. 3):</b> Si además (<i>W<sub>t</sub></i>) es β-mezclante con decaimiento geométrico y <i>C</i> es <i>C</i><sup>1</sup> en un entorno de (1−<i>p<sub>A</sub></i>, 1−<i>p<sub>B</sub></i>), entonces √<i>N</i>(<i>J<sub>N</sub> − J</i>) converge en ley a una normal centrada y el bootstrap de bloques móviles es consistente.<br>
<b>3. Cotas de Fréchet–Hoeffding por tipo y foso forzado (Teo. 4):</b> Sobre un subconjunto de anomalías con tasas <i>a</i> = DR<sub><i>k</i></sub>(<i>s<sub>A</sub></i>) y <i>b</i> = DR<sub><i>k</i></sub>(<i>s<sub>B</sub></i>) (<i>a + b > 0</i>), se cumple (<i>a + b − 1</i>)<sup>+</sup> / min(1, <i>a + b</i>) ≤ <i>J<sub>k</sub></i> ≤ min(<i>a, b</i>) / max(<i>a, b</i>). Si <i>s<sub>B</sub></i> es ciego (<i>b = p<sub>B</sub></i>) y <i>a ≥ p<sub>B</sub></i>, entonces <i>J<sub>k</sub> ≤ p<sub>B</sub> / a</i>.
""")

# ╔═╡ efd81ba1-e8cd-5278-adbb-d1be8df5b95e
md"""
**Demostración.**
1. *Convergencia ergódica y teorema de Sklar:* Por el teorema ergódico puntual de Birkhoff, para todo ``(x, y) \in \mathbb{Q}^2`` (y por monotonía y continuidad para todo ``(x, y) \in \mathbb{R}^2``), la distribución empírica bivariada converge c.s. a ``F(x, y) = \Pr(s_A(W) \le x, s_B(W) \le y) = C(F_A(x), F_B(y))``. Como ``F_A, F_B`` son estrictamente crecientes en ``q_A, q_B``, los cuantiles empíricos ``\hat{q}_{A,N}, \hat{q}_{B,N}`` convergen c.s. a ``q_A, q_B``. Dado ``\delta > 0``, para ``N`` suficientemente grande ``|\hat{q}_{A,N} - q_A| < \delta`` y ``|\hat{q}_{B,N} - q_B| < \delta``, lo que encierra la frecuencia empírica de co-alerta ``\pi_N = |\mathcal{D}_A \cap \mathcal{D}_B|/N`` entre las frecuencias de ``\{s_A > q_A + \delta, s_B > q_B + \delta\}`` y ``\{s_A > q_A - \delta, s_B > q_B - \delta\}``. Haciendo ``N \to \infty`` por Birkhoff y luego ``\delta \downarrow 0`` por continuidad de ``F_A, F_B`` y Lipschitz-continuidad de toda cópula ``C``, resulta ``\pi_N \to \pi = \Pr(s_A > q_A, s_B > q_B)`` c.s. Por inclusión–exclusión:
   ```math
   \pi = 1 - \Pr(s_A \le q_A) - \Pr(s_B \le q_B) + \Pr(s_A \le q_A, s_B \le q_B) = p_A + p_B - 1 + C(1 - p_A, 1 - p_B).
   ```
   Como ``|\mathcal{D}_A \cup \mathcal{D}_B|/N = |\mathcal{D}_A|/N + |\mathcal{D}_B|/N - \pi_N \to p_A + p_B - \pi > 0``, el cociente converge c.s. a ``\pi/(p_A + p_B - \pi)``.
2. *Velocidad y método delta:* Bajo mezcla ``\beta`` con decaimiento geométrico y derivadas parciales continuas de ``C`` cerca de ``(1-p_A, 1-p_B)``, el proceso empírico de cópulas ``\sqrt{N}(C_N - C)`` converge débilmente a un proceso gaussiano límite (Segers, 2012; Bücher y Volgushev, 2013). La aplicación ``h(\pi) = \pi / (p_A + p_B - \pi)`` es ``C^\infty`` en ``[0, \min(p_A, p_B)]`` con derivada estrictamente positiva ``h'(\pi) = (p_A + p_B)/(p_A + p_B - \pi)^2 > 0``; el método delta funcional transfiere tanto la normalidad asintótica como la consistencia del bootstrap de bloques móviles (Künsch, 1989).
3. *Cotas de Fréchet–Hoeffding:* Toda probabilidad conjunta ``\pi_k = \Pr(A \cap B)`` con marginales ``a, b`` cumple ``\max(0, a + b - 1) \le \pi_k \le \min(a, b)``. Como ``h'(\pi_k) > 0``, ``J_k = h(\pi_k)`` alcanza su máximo en ``\pi_k = \min(a, b)``, dando ``\min(a,b)/(a + b - \min(a,b)) = \min(a,b)/\max(a,b)``, y su mínimo en ``\pi_k = (a + b - 1)^+``, que vale ``0`` si ``a + b \le 1`` y ``(a + b - 1)/1`` si ``a + b > 1``, es decir, ``(a + b - 1)^+ / \min(1, a + b)``. ``\blacksquare``
"""

# ╔═╡ d49faf73-9b86-5110-95bb-48f8abe1478a
fig_esquina()

# ╔═╡ b089ae8b-811c-5603-aad1-fa9e2565becb
marcador(aud.V_limite)

# ╔═╡ d540dde3-b243-5d52-9785-0bf43804db43
fig_velocidad(sim)

# ╔═╡ a5724500-c843-51eb-b602-22f848972111
marcador(aud.V_velocidad)

# ╔═╡ 268a00a7-7168-5771-ba73-1031af792b26
fig_frechet()

# ╔═╡ a33717d0-3372-543f-8d7c-862712dfb9c2
md"""
---

## $(HTML("<a id='s2.5'></a>"))2.5 Métrica de Marczewski–Steinhaus y estabilidad ``L^\infty`` de los bloques

**Proposición 6 (Métrica de Jaccard y estabilidad del enlace simple).**
1. *Sobre la familia de subconjuntos finitos (definiendo ``d_J(\emptyset, \emptyset) = 0``), ``d_J(A, B) = 1 - J(A, B) = |A \triangle B| / |A \cup B|`` es una métrica.*
2. *Sea ``u_D(i, j) = \min_{\gamma: i \leadsto j} \max_{e \in \gamma} D_e`` la ultramétrica de enlace simple asociada a una matriz de disimilitud ``D``. Para cualesquiera ``D, E``, ``\|u_D - u_E\|_\infty \le \|D - E\|_\infty``.*

**Demostración.**
1. *Desigualdad triangular de ``d_J``:* Si alguno de los pares tiene ambos conjuntos vacíos (p. ej. ``A = B = \emptyset``), ``d_J(A, C) = d_J(B, C) = d_J(A,B) + d_J(B,C)``; si ``A = C = \emptyset`` y ``B \neq \emptyset``, ``0 \le 1 + 1``. Supongamos uniones no vacías y denotemos ``\rho(X, Y) = |X \triangle Y|``, que satisface ``r := \rho(A, C) \le \rho(A, B) + \rho(B, C) =: p + q``. De la identidad ``2|X \cup Y| = |X| + |Y| + \rho(X, Y)`` se tiene ``d_J(X, Y) = \frac{2\rho(X, Y)}{|X| + |Y| + \rho(X, Y)}``. Como ``t \mapsto \frac{t}{c + t}`` es creciente en ``[0, \infty)`` para ``c = |A| + |C| > 0``:
   ```math
   \frac{r}{|A| + |C| + r} \le \frac{p + q}{|A| + |C| + p + q} = \frac{p}{|A| + |C| + p + q} + \frac{q}{|A| + |C| + p + q}.
   ```
   Observando que ``|B| \le |C| + |B \triangle C| = |C| + q`` y ``|B| \le |A| + |A \triangle B| = |A| + p``, sustituimos los denominadores por cantidades menores o iguales (``|A| + |B| + p`` en el primer sumando y ``|B| + |C| + q`` en el segundo), obteniendo ``d_J(A, C) \le d_J(A, B) + d_J(B, C)`` tras multiplicar por ``2``.
2. *No expansividad minimax:* Sea ``\varepsilon = \|D - E\|_\infty`` y sea ``\gamma^*`` un camino entre ``i`` y ``j`` que realiza el mínimo ``u_D(i, j) = \max_{e \in \gamma^*} D_e``. Para cada arista ``e \in \gamma^*``, ``E_e \le D_e + \varepsilon``, luego ``u_E(i, j) \le \max_{e \in \gamma^*} E_e \le \max_{e \in \gamma^*} D_e + \varepsilon = u_D(i, j) + \varepsilon``. Por simetría entre ``D`` y ``E``, ``|u_D(i, j) - u_E(i, j)| \le \varepsilon``. ``\blacksquare``
"""

# ╔═╡ 66266355-e7fb-5ea7-aa9f-6c77e2cfe78e
marcador(aud.V_cotas)

# ╔═╡ 10b3c888-9b4b-5323-a01c-83f2aee6e5d9
md"""
### Cinco predicciones falsables antes de observar los datos (P1–P5)

| Código | Predicción deductiva del marco | Origen matemático | Contraste empírico |
|:--:|:--|:--|:--|
| **P1** | Todo detector de forma da ``\mathrm{DR} = 0.10 \pm \sqrt{0.09/M}`` en las 3 anomalías afines | Corolario 1 + Prop. 1 | [Sección 5.1](#s5.1) |
| **P2** | Emergencia no supervisada de dos bloques diagonales en las matrices de Jaccard | Grupos ``G_R`` disjuntos en escala | [Sección 5.5](#s5.5) y [5.6](#s5.6) |
| **P3** | Foso cruzado forzado ``J_k \le 0.10 / a`` (o ``a / 0.10``) en anomalías con ceguera unilateral | Teorema 4 (Fréchet) | [Sección 5.5](#s5.5) |
| **P4** | Monotonía ``\mathrm{DR}(d=4) > \mathrm{DR}(d=3) > \mathrm{DR}(d=2)`` en cambios de recorrido | Prop. 4(iv) (orden desde nivel 3) | [Sección 5.3](#s5.3) |
| **P5** | Sensibilidad ``\mathrm{DR} > 0.10`` de la forma ante desfase horario pese a conservar la energía | ``\text{FlipSchedule} \notin G_{R_{\mathrm{for}}}`` | [Sección 5.3](#s5.3) |
"""

# ╔═╡ a8d13f6c-6541-5c3d-a4ac-652a25cb4a71
md"""
# $(HTML("<a id='s3'></a>"))3. Datos AMI a escala de red y reconstrucción exacta de ventanas

El análisis de detección se realiza sobre el **Conjunto A** (`1 ene – 30 nov 2023`, 334 días, un operador de distribución, ``67\,162`` medidores, ``115`` archivos Parquet con ``754\,952\,217`` filas de energía activa horaria en Wh y cobertura del ``97.9\,\%``). El **Conjunto B** (`feb 2017 – may 2021`, etapa de pilotos de 5 operadores, ``46\,518`` medidores en catálogo) aporta el contexto de despliegue: tras el filtro en cascada de cuatro pasos —(i) días con ``\ge 20`` h, (ii) pares medidor–mes con ``\ge 20`` días válidos, (iii) usuarios regulados residenciales y (iv) **perfil horario típico completo de ``3 \times 24 = 72`` valores**— restan ``35\,269`` pares de ``28\,053`` puntos de medición (``1.26`` meses por medidor), insuficientes para seguimiento continuo semanal.

En [`src/datos.jl`](src/datos.jl), DuckDB reconstruye desde cero las ventanas semanales no solapadas de lunes 00:00 a domingo 23:00 (``L = 168`` h) aplicando las reglas exactas del protocolo: primera lectura por par `(medidor, hora)`, búsqueda de cierre semanal en el corte siguiente, interpolación lineal cuando faltan ``\le 3`` horas en total, relleno con cero para ``4\text{--}16`` horas faltantes y descarte cuando faltan ``> 16`` horas.

**El mapa siguiente es un promedio, no una casa.** Promedia hora por hora los $(ref.n_promedio) medidores que tienen completas las $(size(ref.promedio_anual, 2)) semanas de 2023; ninguno aporta más del 1 % de una hora. Se toma el promedio por **prudencia**: el mapa anual de un solo medidor mostraría los horarios, las ausencias y las vacaciones de un hogar, y una curva puede reconocerse aunque no lleve identificador. La réplica no pierde nada: con los datos locales, `fig_medidor(semanas_medidor(ventanas, indice, k))` dibuja el mapa de cualquier medidor `k`.

**Cómo leerlo.** Cada columna es un día y cada fila, una hora; el color oscuro indica más consumo.
"""

# ╔═╡ 1e89c283-00b1-583b-85c7-5ef0326b49c7
fig_medidor(ref.promedio_anual; title="Consumo horario promedio de $(ref.n_promedio) medidores (Wh)")

# ╔═╡ 8560f521-132f-5c39-be72-479ad7ab57b9
fig_semanas(carga, ref)

# ╔═╡ 0142dfba-3847-5863-917d-a4c6e15d55dd
marcador(filter(v -> !startswith(v.que, "Semanas de "), aud.V_datos))

# ╔═╡ 13953029-d18e-56c9-9244-a0107b2146f5
marcador(aud.V_conjuntoB)

# ╔═╡ c93a04b0-31d7-5bbd-969a-aa9877f0d18d
md"""
# $(HTML("<a id='s4'></a>"))4. Implementación sobre datos AMI: anomalías, vistas y los 25 detectores

## $(HTML("<a id='s4.1'></a>"))4.1 Siete anomalías sintéticas agrupadas por clase de invariancia

Las siete transformaciones (implementadas en [`src/detectores.jl`](src/detectores.jl)) modelan modos físicos documentados de pérdidas no técnicas o fallas de telemedida, divididas en **Clase I afín creciente** (`PartialBypass`, `SuddenDrop`, `Smoothing`, invisibles por construcción para la forma) y **Clases II–V no afines** (`FlipSchedule`, `SpikeEvent`, `FlatLine`, `SyntheticNoise`).
"""

# ╔═╡ abaad907-348d-5c03-a846-2b0773ad2b3f
fig_anomalias(ref)

# ╔═╡ ae17d5ee-1f0d-57db-9439-c31d29953d17
md"""
## $(HTML("<a id='s4.2'></a>"))4.2 Las cinco vistas y los 25 detectores no supervisados

- **Representación de magnitud (13 detectores, familias A–D):** vista `aug` (las 168 lecturas horarias concatenadas con ``\log(1 + E)`` y ``\log(1 + \max w)``, escaladas por mediana y RIC) para `RobustZMAD`, `LOF`, `IForest`, `OCSVM`, `Autoencoder`, `RobustPCA` y `Conformal`; y vista `pca` (10 primeras componentes principales de las lecturas escaladas) para `PCAT2Q`, `KDE`, `GMM`, `KMeans`, `HDBSCAN` y `OPTICS` (distancia 1-NN en submuestra de ``3\,000`` ventanas).
- **Representación de forma (12 detectores, familia E):** signatura truncada `sig2` (6D), `sig3` (14D) y `sig4` (30D) evaluada con `SigKernel` (OCSVM con núcleo coseno) y `SigMaHaKNN` (distancia de Mahalanobis local con ``k \in \{3, 10, 20\}``, ``\lambda = 10^{-4}`` y base de hasta ``200\,000`` ventanas).
"""

# ╔═╡ dbcecea9-c0f9-52ab-89dc-d5208fa485c9
fig_representaciones(ref)

# ╔═╡ 4be4694b-d2d7-5352-85e0-8346efcab5fc
fig_detectores()

# ╔═╡ 5b11f3f3-56f5-5f0c-bb7b-e68d60d3d7ae
md"""
## $(HTML("<a id='s4.3'></a>"))4.3 Geometría espectral de `SigMaHaKNN`: por qué un punto de la base nunca supera ``(k-1)/\sqrt{k}``

Un hallazgo metodológico clave del estudio es que cuando una ventana ``z`` pertenece a la propia base de vecinos ``B`` de `SigMaHaKNN`, uno de sus ``k`` vecinos más cercanos es ella misma (``v_1 = z``). Al incluirse en la estimación de ``\hat{\mu}_k`` y ``\hat{\Sigma}_k``, ``z`` arrastra el centroide y estira el elipsoide de covarianza exactamente en su propia dirección, imponiendo una cota algebraica rígida independiente de cuán atípica sea la ventana.
"""

# ╔═╡ b02f8dde-380d-57c8-b062-a0bccc1a36f9
fig_geometria_maha()

# ╔═╡ f3b939eb-4aad-5294-9f8b-b838c7830c3a
md"""
**Proposición (Cota exacta dentro de la base de vecinos).** *Si ``z \in B`` es uno de sus propios ``k \ge 2`` vecinos ``\{u_1, \dots, u_k\}`` (con ``u_1 = z``), entonces para todo ``\lambda > 0`` su puntuación en `SigMaHaKNN` cumple estrictamente:*

```math
s(z) = \left[(z - \hat{\mu}_k)^\top \big(\hat{\Sigma}_k + \lambda I\big)^{-1} (z - \hat{\mu}_k)\right]^{1/2} \le \frac{k - 1}{\sqrt{k}} \qquad \big(1.155,\; 2.846,\; 4.249 \text{ para } k = 3, 10, 20\big).
```

**Demostración (Proyecciones ortogonales).** Sea ``\hat{\mu}_k = \frac{1}{k}\sum_{m=1}^k u_m`` y sea ``V = [u_1 - \hat{\mu}_k, \dots, u_k - \hat{\mu}_k] \in \mathbb{R}^{D \times k}``, de modo que ``\hat{\Sigma}_k = \frac{1}{k-1} V V^\top``, ``V \mathbf{1}_k = 0`` y ``z - \hat{\mu}_k = V e_1``. Si ``V = U_r \Sigma_r W_r^\top`` es la DVS reducida de ``V`` (``\Sigma_r \succ 0``), como ``\lambda > 0``:

```math
s(z)^2 = e_1^\top W_r \Sigma_r \left(\frac{1}{k-1}\Sigma_r^2 + \lambda I_r\right)^{-1} \Sigma_r W_r^\top e_1 = (k-1)\sum_{m=1}^r \frac{\sigma_m^2}{\sigma_m^2 + (k-1)\lambda}(W_r^\top e_1)_m^2 \le (k-1)\|W_r^\top e_1\|_2^2.
```

La matriz ``H = W_r W_r^\top = V^\top (V V^\top)^+ V \in \mathbb{R}^{k \times k}`` es el proyector ortogonal sobre ``\operatorname{im}(V^\top)``. Como ``V \mathbf{1}_k = 0``, ``\operatorname{im}(V^\top) \perp \operatorname{span}(\mathbf{1}_k)``, por lo que ``H + \frac{1}{k}\mathbf{1}_k \mathbf{1}_k^\top`` es también un proyector ortogonal en ``\mathbb{R}^k``. Todo proyector ortogonal ``\Pi`` satisface ``\Pi_{11} = \|\Pi e_1\|_2^2 \le \|e_1\|_2^2 = 1``, luego ``H_{11} + \frac{1}{k} \le 1 \implies \|W_r^\top e_1\|_2^2 = H_{11} \le \frac{k-1}{k}``, y por tanto ``s(z)^2 \le \frac{(k-1)^2}{k}``. ``\blacksquare``
"""

# ╔═╡ 08338771-38fb-52bf-95cc-ad37faa9dd8b
marcador(aud.V_ceguera)

# ╔═╡ aa3ebac8-6ab2-50b9-958e-e4362b811b72
md"""
# $(HTML("<a id='s5'></a>"))5. Resultados empíricos: tablas publicadas frente a réplica desde cero

## $(HTML("<a id='s5.0'></a>"))5.0 Fidelidad global de la réplica en los 13 modos de referencia

Comparamos las ``25 \times 7 = 175`` tasas de detección de cada uno de los 13 modos entre las tablas originales del estudio y la reimplementación completa en Julia (que sortea nuevas ventanas alteradas y nuevas submuestras de entrenamiento). En el modo anual (``N = 3\,483\,394``, ``M = 24\,881``), la correlación es ``r = 0.9978`` con diferencia absoluta media de ``0.004`` frente a ``0.002`` esperada únicamente por muestreo binomial.
"""

# ╔═╡ 7f1e89c9-cce0-55a5-97f7-3648b6000771
fig_cercania(ref, replica)

# ╔═╡ e8fbe388-7da1-5cd8-8020-2efa1240cc20
tabla(
	("Modo", "N idéntico", "M idéntico", "Pearson r", "Dif. media", "Esperada por azar", "Dif. máx."),
	[(c.m, c.N[1] == c.N[2] ? "sí ($(c.N[1]))" : "no", c.M[1] == c.M[2] ? "sí ($(c.M[1]))" : "no",
	  round(c.r; digits=4), r3(c.media), r3(c.azar), r3(c.maximo)) for c in aud.cercania]
)

# ╔═╡ cc7c2b77-79f7-53f2-b661-7cd0ef531377
md"""
## $(HTML("<a id='s5.1'></a>"))5.1 Calibración interna en anomalías afines (P1)

Las 36 combinaciones de la familia E ante la Clase I (`12 detectores × 3 anomalías de escala`) confirman ``\mathrm{DR} = 0.10`` dentro de la fluctuación muestral ``\sqrt{0.09/M}`` en los 13 modos (media anual ``0.0985`` en las tablas originales y ``0.0979`` en la réplica).
"""

# ╔═╡ 6966c89b-6798-5477-802a-a9f742edb536
fig_calibracion(ref, replica)

# ╔═╡ cd2aed91-e663-5e2e-bfd9-ff934b29c076
marcador(filter(v -> occursin("media", v.que) || occursin("|z|", v.que), aud.V_calibracion))

# ╔═╡ c72da33e-2d75-57e8-a960-27a30146d9e8
md"""
## $(HTML("<a id='s5.2'></a>"))5.2 Huella física y geométrica por anomalía (Tabla V: 85 de 85 celdas exactas)

Los cocientes de medias (alterada/original) sobre los 10 medidores residenciales de enero muestran ``\rho_k = 0`` idéntico en las tres anomalías afines y crecimiento monótono ``\rho_1 < \rho_2 < \rho_3 < \rho_4`` en las cuatro anomalías visibles. En `FlipSchedule`, la energía, el factor de pico y el CV permanecen exactamente en ``1.000`` mientras la signatura sufre su mayor desplazamiento (``\rho_4 = 1.22``).
"""

# ╔═╡ 9903da79-a209-5258-8468-0db8e8173da2
fig_huella(ref)

# ╔═╡ 183a80f7-8197-5d8a-9f52-15e7ba70f501
marcador([cumple("recálculo", "Celdas de la Tabla V (huellas) que coinciden al último decimal", "85 de 85",
	"$(count(v -> v.estado == "exacto", aud.V_huella)) de $(length(aud.V_huella))", all(v.estado == "exacto" for v in aud.V_huella))])

# ╔═╡ aa805575-6812-5fa3-b218-e6617f50cfd6
md"""
## $(HTML("<a id='s5.3'></a>"))5.3 Mapa de detección tipo por tipo (P4 y P5)

- **Tramo congelado (`FlatLine`):** domina la forma (`SigMaHa_d4_k20` alcanza ``0.320`` frente a ``0.205`` de `GMM`; densidad y agrupamiento local quedan en ``0.186\text{--}0.205`` y `KMeans` en ``0.156``). La predicción **P4** (``\mathrm{DR}(d4) > \mathrm{DR}(d3) > \mathrm{DR}(d2)``) se cumple en **39 de 39** combinaciones `(modo, k)` tanto en lo publicado como en la réplica. `SigKernel` cae ligeramente bajo el azar (``0.086\text{--}0.087``) porque normalizar por ``\|S\|`` suprime el acortamiento de longitud ``\omega``.
- **Desfase horario (`FlipSchedule`):** la forma confirma **P5** (``0.145 > 0.10`` sin cambio de energía), y la magnitud alcanza ``0.288`` (`HDBSCAN`) al comparar cada hora fija contra su perfil habitual.
- **Pico breve (`SpikeEvent`):** domina la magnitud (`RobustZMAD` ``0.381``) y la forma lo anti-detecta (``0.030\text{--}0.036``) por la compresión global mín–máx descrita en la Observación 1.
"""

# ╔═╡ 161e1903-60d6-58f7-925d-1bd28f3f94eb
fig_mapas(ref, replica)

# ╔═╡ 1f597c04-774b-532a-8cb9-01ac2a17ef65
fig_mejores(ref, replica)

# ╔═╡ 7499c10d-168b-5573-a0e1-a5564e1ee622
marcador(aud.V_mapa)

# ╔═╡ 7a40ea81-c354-5113-841e-0fc02b5bb5b9
md"""
## $(HTML("<a id='s5.4'></a>"))5.4 Anti-detección poblacional de derivaciones frente a comparación con el propio historial

En las anomalías de escala, los 13 detectores de magnitud caen muy por debajo del azar (`SuddenDrop`: ``0.0020``; `PartialBypass`: ``0.023``; `Smoothing`: ``0.031``). La razón estadística es la heterogeneidad transversal de la red: en las ``11\,494`` semanas con consumo positivo, de las ``12\,000`` del panel de enero, ``\log_{10} E`` abarca ``3.71`` décadas entre ``P_1`` y ``P_{99}`` (RIC ``0.42``), por lo que multiplicar la mediana por ``0.45`` o ``0.10`` desplaza la semana hacia los percentiles ``15.7`` y ``5.0``, densamente poblados por usuarios pequeños normales.

Por el contrario, en los **``632\,914`` pares de meses consecutivos con consumo positivo** de un mismo medidor en 2023, la mediana de ``|\Delta E / E|`` es apenas **``8.5\,\%``** (RIC ``3.8\text{--}17.2\,\%``; **``7.3\,\%``** al descontar el número de días de cada mes), muy lejos del escalón de ``-40\,\%`` a ``-70\,\%`` de una derivación.
"""

# ╔═╡ ed556e83-6807-5b98-a537-a376d39f813d
fig_energia(ref)

# ╔═╡ 802ded16-45ad-5bfb-96f6-8439f558ef57
fig_historial(ref)

# ╔═╡ 302f2250-1bac-53eb-a647-56a13fe53d38
marcador(vcat(aud.V_escala, aud.V_historial))

# ╔═╡ 96095ac1-c60b-500f-a105-5f4270128b6b
md"""
## $(HTML("<a id='s5.5'></a>"))5.5 El foso de Jaccard con anomalías inyectadas (P2 y P3)

En las **104 matrices** (`13 modos × 8 agregaciones`), el autovector de Fiedler del laplaciano normalizado ``L_{\mathrm{sym}}`` recupera sin supervisión las dos familias con exactitud ``1.000`` una vez excluidos los nodos aislados de grado nulo en ``W = J - \operatorname{diag}(J)`` (detectores clásicos sin alertas o con una única alerta sin co-alertas en `SuddenDrop` / `Smoothing`).

Al normalizar por ``J_{\mathrm{ind}}``, el solapamiento cruzado en los tipos visibles queda cerca de la independencia (`0.97` a `1.50` en el año; `0.74` a `1.70` en los 13 modos, y `1.32` a `1.51` en el agregado `General`), mientras que el valor absoluto ``J = 0.009`` de `SuddenDrop` responde a la cota de Fréchet ``\bar{J}_{\max} = 0.021`` (**P3**).
"""

# ╔═╡ e323eb1d-4a39-5948-b514-1f774258b9ac
fig_fiedler()

# ╔═╡ ec541def-110d-5208-b01e-90f423b8e247
fig_jaccard_publicado(ref)

# ╔═╡ 7a8c1a40-731f-5aa1-a5e2-d2a89d1c5518
fig_jaccard_replica(replica)

# ╔═╡ c131a130-35a8-50e3-bf0c-592204436e47
fig_cociente(ref, replica)

# ╔═╡ 25e36079-4fc0-5aaf-b65d-8258cd06d860
marcador(vcat(aud.V_bloques, filter(v -> occursin("cociente J", v.que), aud.V_jaccard)))

# ╔═╡ 6c9da319-2ce5-5652-8ade-d75a4e9a6790
md"""
## $(HTML("<a id='s5.6'></a>"))5.6 El foso en la red real sin inyección: cuatro escalas y ``d`` de Cohen

Sobre el panel de ``8\,000`` medidores sin ninguna perturbación sintética (35 corridas originales; 34 replicadas en Julia), la separación espectral vuelve a ser ``1.000`` en todas las corridas. A escala diaria el cruce es estadísticamente independiente (``J = 0.052``, *lift* ``0.99``, ``J/J_{\mathrm{ind}} = 0.99``); en semanal, mensual y anual el *lift* cruzado queda en ``1.5\text{--}1.6`` (``J/J_{\mathrm{ind}}`` entre ``1.56`` y ``1.71``), frente a *lifts* internos de ``3.4\text{--}6.3`` dentro de cada familia.

Los tamaños de efecto ``d`` de Cohen confirman territorios físicos ortogonales: **solo magnitud** (`6.3 %`) captura semanas de energía y pico muy altos (`+1.29`, `+2.06`) con forma ordinaria; **solo forma** (`6.1 %`) captura semanas de energía ligeramente inferior a la media (`−0.30`) pero recorrido anormalmente sostenido cerca de su propio máximo (`‖S⁴‖` `+2.15`, `A` `+0.95`, `m` `+0.92`).
"""

# ╔═╡ 4b94bcb1-0f5c-590d-9ca8-b491331ce414
fig_red(ref, rehecho, aud.por_escala)

# ╔═╡ 0c942689-4337-5f85-bd6c-f6a0601da39f
fig_cohen(ref, rehecho)

# ╔═╡ a0089fff-d8fe-53b2-ac23-48bafeea1ea2
marcador(vcat(aud.V_red, aud.V_spearman))

# ╔═╡ 9626171b-ab63-537a-8fe4-7eb26c75fcea
resumen(aud.V_cohen)

# ╔═╡ e9a964c0-11e8-5640-bdbf-8264d4368421
md"""
## $(HTML("<a id='s5.7'></a>"))5.7 Diagnóstico de validez: asimetría dentro/fuera de la base en `SigMaHaKNN`

Como probamos en la [Sección 4.3](#s4.3), toda ventana perteneciente a la base ``B`` de `SigMaHaKNN` tiene su puntuación topada por ``(k-1)/\sqrt{k}``. Si una fracción ``f = \min(1, 200\,000/N)`` de la referencia pertenece a ``B`` y el umbral ``\tau = Q_{0.90}`` se calibra sobre toda la referencia, la ecuación de mezcla ``f\,p_{\mathrm{in}} + (1-f)\,p_{\mathrm{out}} = 0.10`` fuerza (bajo ``p_{\mathrm{in}} \le p_{\mathrm{out}}``) que la tasa de falsa alarma efectiva sobre cualquier ventana externa satisfaga:

```math
0.10 \le p_{\mathrm{out}} \le \frac{0.10}{1 - f}.
```

En los modos mensuales (``f \in [0.38, 0.78]``), ``\mathrm{DR}_{\mathrm{vis}}`` de `SigMaHa_d4_k3` crece linealmente con ``f`` (``r = 0.99``, pendiente ``0.23``), mientras que en el modo anual (``f = 0.057 \implies p_{\mathrm{out}} \le 0.106``) el sesgo desaparece y `GMM` supera ligeramente a `SigMaHa` en media global (`−0.013`). Consecuencia operativa: **los umbrales de detectores basados en vecinos deben calibrarse siempre sobre una partición disjunta de la base ``B`` (calibración conformal dividida)**.
"""

# ╔═╡ d5c2ea6e-bf0d-5d22-a696-e8f290842dc7
fig_base(ref)

# ╔═╡ 99f3b5f7-8ab3-574a-a1f3-efaa86210309
fig_asimetria(ref, replica)

# ╔═╡ 4584ab7a-3a8f-5e1c-80d3-33d41b84ea91
marcador(aud.V_asimetria)

# ╔═╡ 8fb49f82-877b-5f76-a5e2-81fc86ad4b47
md"""
## $(HTML("<a id='s5.8'></a>"))5.8 La derivación vista en la trayectoria anual: la invariancia depende de la ventana

Cuando la unidad de observación pasa de la semana (168 h) a la trayectoria anual de ``40`` totales semanales, una derivación que se inicia a mitad de año multiplica por ``\alpha`` únicamente ``w_0 < j \le 40``. Esa transformación escalón **ya no es afín global**, y el desplazamiento relativo ``\rho_4`` pasa de ``0`` (cuando cubre todo el año) a ``0.53\text{--}1.29`` en las ``3\,000`` trayectorias del estudio (y ``0.55\text{--}1.34`` al depurar semanas repetidas entre cortes mensuales).
"""

# ╔═╡ b64a88e1-e9f0-5ca3-8d9d-48544e4d8f23
fig_trayectoria(ref)

# ╔═╡ 288722a1-5764-5040-ba50-443e820f0019
marcador(aud.V_trayectoria)

# ╔═╡ 4886d0df-2fe6-52d8-87fd-1ff17fa24d0e
md"""
# $(HTML("<a id='s6'></a>"))6. Combinación ortogonal de familias y robustez ante semanas repetidas

## $(HTML("<a id='s6.1'></a>"))6.1 Geometría del presupuesto de inspección al combinar ``Q_{0.95} \cup Q_{0.95}``

Por inclusión–exclusión, unir un detector de magnitud y uno de forma calibrados cada uno al ``5\,\%`` superior (``Q_{0.95}``) consume ``\mathrm{AR}_{\cup} = 0.05 + 0.05 - 0.05^2\,\mathrm{lift}_{0.95}``. Con el *lift* de ``1.0\text{--}1.6`` medido a ``Q_{0.90}`` se estima ``0.096\text{--}0.098``; medida directamente a ``Q_{0.95}`` sobre los ``13 \times 12 = 156`` pares cruzados de la réplica anual, la media exacta es **``0.0936`` (`9.4 %`)**, dentro del presupuesto del ``10\,\%`` de un único detector a ``Q_{0.90}`` y cubriendo simultáneamente ambos ejes de falla (Proposición 3).
"""

# ╔═╡ 029dec92-f9ac-55bd-a91c-b688e83ac7cd
fig_presupuesto_union()

# ╔═╡ 4f7df93c-abf9-5735-a66a-52530504750f
marcador(aud.V_discusion)

# ╔═╡ e0a73702-8edc-5a0f-ab35-1d59f1f111e8
let R = replica["annual"], U = R.union95, cols = [TIPO[t] for t in VISIBLES], filas = []
	mejor(rI, rJ) = argmax([i < j ? mean(U[t][i, j] for t in VISIBLES) : -1.0 for i in rI, j in rJ])
	for (n, i) in (("Un detector de magnitud (Q₀.₉₀)", argmax(dr_vis(R)[1:13])),
	               ("Un detector de forma (Q₀.₉₀)", 13 + argmax(dr_vis(R)[14:25])))
		push!(filas, vcat("$n: $(DETECTORES[i])", r3(R.AR[i]), r3.(R.DR[i, cols]), r3(dr_vis(R)[i])))
	end
	for (n, rI, rJ) in (("Unión magnitud + magnitud (Q₀.₉₅)", 1:13, 1:13),
	                    ("Unión forma + forma (Q₀.₉₅)", 14:25, 14:25),
	                    ("Unión magnitud + forma (Q₀.₉₅)", 1:13, 14:25))
		c = mejor(rI, rJ); i, j = rI[c[1]], rJ[c[2]]
		v = [U[t][i, j] for t in VISIBLES]
		push!(filas, vcat("$n: $(DETECTORES[i]) + $(DETECTORES[j])", r3(U["referencia"][i, j]), r3.(v), r3(mean(v))))
	end
	tabla(vcat("Estrategia bajo presupuesto ≤ 10 %", "AR real", VISIBLES, "DR_vis media"), filas)
end

# ╔═╡ 19561499-1ff9-5ff0-a65b-b85a089025d5
md"""
## $(HTML("<a id='s6.2'></a>"))6.2 Control de robustez: modo anual con y sin las ``446\,100`` semanas repetidas entre cortes

Como los archivos mensuales de octubre y noviembre incluyen lecturas de cierre del mes previo, al concatenar los 11 meses aparecen ``446\,100`` pares `(medidor, lunes)` repetidos (`12.8 %`, quedando ``3\,037\,294`` semanas distintas). La tabla contrasta la réplica anual completa contra `annual_sin_repetir`.
"""

# ╔═╡ 87e9bbc4-548f-5b15-b30d-bf9eead6e34d
let a = replica["annual"], b = replica["annual_sin_repetir"]
	c(q, x, y) = (q, r3(x), r3(y), r3(abs(x - y)))
	fa, fb = fila_jaccard(a, "general"), fila_jaccard(b, "general")
	filas = vcat(
		[("Ventanas de referencia N", a.N, b.N, a.N - b.N)],
		[c(q, x[2], y[2]) for ((q, x), (_, y)) in zip(aud.cifras_mapa(a, a)[1:16], aud.cifras_mapa(b, b)[1:16])],
		[c("Jaccard cruzado general", fa.CS, fb.CS),
		 c("Cociente J/J_ind general", fa.cociente, fb.cociente),
		 c("Calibración Clase I en familia E (azar = 0.10)", calibracion(a).media, calibracion(b).media)],
	)
	tabla(("Métrica", "Anual (3 483 394)", "Sin repetidas (3 037 294)", "|Δ|"), filas)
end

# ╔═╡ 5f0c3b52-7a0e-5d11-9c55-2f6d1b8a4e03
let a = replica["annual"].DR, b = replica["annual_sin_repetir"].DR, d = abs.(a - b), i = argmax(d)
	Markdown.parse("**Las conclusiones no cambian, pero las tasas no son idénticas.** Entre las $(length(d)) tasas de detección, el cambio medio es $(r4(mean(d))) y $(count(>(0.005), d)) cambian más de 0.005. La mayor diferencia es de $(r3(d[i])): $(DETECTORES[i[1]]) en $(TIPOS[i[2]]) pasa de $(r3(a[i])) a $(r3(b[i])). En las siete anomalías, la familia que mejor detecta es la misma.")
end

# ╔═╡ acc7f9ce-4ad9-562a-addd-f3bc2128f23b
md"""
# $(HTML("<a id='s7'></a>"))7. Balance global de la auditoría y registro completo de cifras

De las $(length(aud.todas)) comprobaciones, $(count(x -> x.estado == "difiere", aud.todas)) **difieren**. La réplica desde cero sortea otras ventanas, por eso se compara con una tolerancia, que aparece en la última columna de cada tabla. Después del resumen se muestran las cifras que quedan fuera y el motivo de cada una; el registro completo está en los anexos.
"""

# ╔═╡ 39e304f6-9c48-5fc6-8557-be9113fdf74f
fig_final(aud)

# ╔═╡ 0f0d2a7b-edc0-5da7-a231-e7c4a24383f9
aud.resumen_global

# ╔═╡ 6317a1cf-998a-5795-a6d0-ebaec62a9c5e
marcador(filter(x -> x.estado == "difiere", aud.todas))

# ╔═╡ 5f0c3b52-7a0e-5d11-9c55-2f6d1b8a4e02
md"""
**Por qué difieren.** Todas aparecen al repetir el experimento desde cero, no al recalcular con los archivos del estudio:

- **Energía de enero (dos filas).** El artículo usa un panel de ``12\,000`` semanas, y con ese panel sus cifras se reproducen. La réplica usa las ``318\,349`` semanas del mes: es otra población, con una dispersión algo menor. El argumento de la [Sección 5.4](#s5.4) se mantiene.
- **`SuddenDrop`, bloque magnitud–magnitud.** Los detectores de magnitud marcan sólo el ``0.2\,\%`` de esas ventanas. El Jaccard entre conjuntos tan pequeños cambia mucho con el sorteo.
- **Modularidad mínima.** El valor publicado viene de una sola matriz, `SuddenDrop` en marzo, donde 8 de los 13 detectores de magnitud no dieron ninguna alerta. Sin ella, el mínimo publicado es ``0.232``, muy cerca del de la réplica.
"""

# ╔═╡ 868e51d7-3c20-5d76-8f5c-bbced5e04052
md"""
---

## $(HTML("<a id='sE1'></a>"))Anexo I. Matemáticas, simulaciones y conteos de datos
"""

# ╔═╡ 4c73f1d1-c46e-5822-b365-a8d5c77e6467
marcador(filter(x -> x.via in ("exacta", "simulación", "dato"), aud.todas))

# ╔═╡ 4f2aa84e-3f66-5a40-bff9-3ca830d572ff
md"""
## $(HTML("<a id='sE2'></a>"))Anexo II. Resultados empíricos (tablas originales frente a réplica desde cero en Julia)
"""

# ╔═╡ 72ac305b-988b-53d2-8808-c8ea8c95905b
marcador(filter(x -> x.via in ("recálculo", "réplica"), aud.todas))

# ╔═╡ 5d8339f9-4692-54a6-9f90-0765f47833d2
md"""
## $(HTML("<a id='sE3'></a>"))Anexo III. Evidencia previa externa documentada en el artículo
"""

# ╔═╡ dfcb4b71-3601-5ffc-addc-f2e03bf294aa
marcador(filter(x -> x.via == "—", aud.todas))

# ╔═╡ Cell order:
# ╟─76a7f7e9-3a9d-515a-8dfe-6ef6037eae67
# ╟─c752390b-ffa1-51dd-a6fb-30a14b5cbd8a
# ╟─774d147c-1173-5788-84fa-eb5cd20be4bc
# ╟─c34115ec-7197-585e-8c27-96e8544e2f7f
# ╟─d86a6d0c-76f9-58dc-8784-98e5c599a029
# ╠═222079ec-c11d-5979-b9e2-a6b2055ee90a
# ╟─85d38543-3aee-5998-943b-5364b26e6330
# ╟─fc5cd52e-c796-51c4-a3d9-d822f5d839bc
# ╟─89e75c4b-6916-5e4f-8415-bbac15b61974
# ╟─ff3f23f4-99e7-5f44-865d-1761fba76907
# ╟─7e135b6f-aa55-5bf1-af0a-e4dfcc7f879c
# ╟─78217642-666f-5fb6-b6ef-db6cc6691f0d
# ╠═3c48ffeb-6db7-5233-abfb-70570a99fa38
# ╟─85a199bc-3bce-5b4f-831f-a96b1ad92e61
# ╟─b879634b-608e-5647-8c7b-af1dbf7b35f1
# ╟─76a7411d-1c53-5796-bea8-28628e05ff0d
# ╟─09fead45-48fe-526f-9993-97b035b3b020
# ╟─2d5c8d04-7d1a-5b15-ad9b-55a26c8cb1ac
# ╟─c1f05ad4-5df2-5ed9-96ad-7d944575e252
# ╟─46a8af57-c8da-5921-ace7-795dfd1d8f07
# ╟─c15a7165-e03a-5849-b55e-41a8d09ef3bc
# ╟─c08266cc-88ca-58af-83e6-862c736f26fd
# ╟─0558f041-0e49-5a05-b328-e584c24db984
# ╟─5c63d168-1744-5119-b3aa-b6e13cdc17be
# ╟─0223996a-4817-572c-acc8-af8751d60d46
# ╟─725bec48-5498-5a87-a80f-ca85588734a1
# ╟─87bf216c-e9b8-558c-92f6-3b24a5986e30
# ╟─57047433-06d6-521a-bdb2-31baad60e4d6
# ╟─17e50832-5af2-539a-9a18-4e9530102736
# ╟─0f4cb916-2597-5ef0-8593-fb3795a8e742
# ╟─31044b07-97df-5b75-9aa4-e81c1e988495
# ╟─bc7948af-587d-5097-8f85-47fe534dbbe2
# ╟─63d13234-5877-5ac0-b539-1dc861350758
# ╟─44507cdc-bff1-5b91-a9a0-91855e1f2175
# ╟─c465debc-c19f-5a04-9472-1cdc40eef524
# ╟─0091353a-1385-5670-ada4-42f7843d2ad6
# ╟─940d57d2-a807-5b2f-910f-1704d26a5963
# ╟─a9212339-4def-5611-8aa2-da0fa6e88747
# ╟─35bca566-1f2c-5cbf-a0ef-78001bd01f69
# ╟─bacca462-270a-5594-9eb9-73a954a7c48c
# ╟─5f0c3b52-7a0e-5d11-9c55-2f6d1b8a4e01
# ╟─501415b8-c4b2-542c-abd7-48559b24189a
# ╟─966ca381-9d4a-5877-8254-f5f9ea7472ba
# ╟─efd81ba1-e8cd-5278-adbb-d1be8df5b95e
# ╟─d49faf73-9b86-5110-95bb-48f8abe1478a
# ╟─b089ae8b-811c-5603-aad1-fa9e2565becb
# ╟─d540dde3-b243-5d52-9785-0bf43804db43
# ╟─a5724500-c843-51eb-b602-22f848972111
# ╟─268a00a7-7168-5771-ba73-1031af792b26
# ╟─a33717d0-3372-543f-8d7c-862712dfb9c2
# ╟─66266355-e7fb-5ea7-aa9f-6c77e2cfe78e
# ╟─10b3c888-9b4b-5323-a01c-83f2aee6e5d9
# ╟─a8d13f6c-6541-5c3d-a4ac-652a25cb4a71
# ╟─1e89c283-00b1-583b-85c7-5ef0326b49c7
# ╟─8560f521-132f-5c39-be72-479ad7ab57b9
# ╟─0142dfba-3847-5863-917d-a4c6e15d55dd
# ╟─13953029-d18e-56c9-9244-a0107b2146f5
# ╟─c93a04b0-31d7-5bbd-969a-aa9877f0d18d
# ╟─abaad907-348d-5c03-a846-2b0773ad2b3f
# ╟─ae17d5ee-1f0d-57db-9439-c31d29953d17
# ╟─dbcecea9-c0f9-52ab-89dc-d5208fa485c9
# ╟─4be4694b-d2d7-5352-85e0-8346efcab5fc
# ╟─5b11f3f3-56f5-5f0c-bb7b-e68d60d3d7ae
# ╟─b02f8dde-380d-57c8-b062-a0bccc1a36f9
# ╟─f3b939eb-4aad-5294-9f8b-b838c7830c3a
# ╟─08338771-38fb-52bf-95cc-ad37faa9dd8b
# ╟─aa3ebac8-6ab2-50b9-958e-e4362b811b72
# ╟─7f1e89c9-cce0-55a5-97f7-3648b6000771
# ╟─e8fbe388-7da1-5cd8-8020-2efa1240cc20
# ╟─cc7c2b77-79f7-53f2-b661-7cd0ef531377
# ╟─6966c89b-6798-5477-802a-a9f742edb536
# ╟─cd2aed91-e663-5e2e-bfd9-ff934b29c076
# ╟─c72da33e-2d75-57e8-a960-27a30146d9e8
# ╟─9903da79-a209-5258-8468-0db8e8173da2
# ╟─183a80f7-8197-5d8a-9f52-15e7ba70f501
# ╟─aa805575-6812-5fa3-b218-e6617f50cfd6
# ╟─161e1903-60d6-58f7-925d-1bd28f3f94eb
# ╟─1f597c04-774b-532a-8cb9-01ac2a17ef65
# ╟─7499c10d-168b-5573-a0e1-a5564e1ee622
# ╟─7a40ea81-c354-5113-841e-0fc02b5bb5b9
# ╟─ed556e83-6807-5b98-a537-a376d39f813d
# ╟─802ded16-45ad-5bfb-96f6-8439f558ef57
# ╟─302f2250-1bac-53eb-a647-56a13fe53d38
# ╟─96095ac1-c60b-500f-a105-5f4270128b6b
# ╟─e323eb1d-4a39-5948-b514-1f774258b9ac
# ╟─ec541def-110d-5208-b01e-90f423b8e247
# ╟─7a8c1a40-731f-5aa1-a5e2-d2a89d1c5518
# ╟─c131a130-35a8-50e3-bf0c-592204436e47
# ╟─25e36079-4fc0-5aaf-b65d-8258cd06d860
# ╟─6c9da319-2ce5-5652-8ade-d75a4e9a6790
# ╟─4b94bcb1-0f5c-590d-9ca8-b491331ce414
# ╟─0c942689-4337-5f85-bd6c-f6a0601da39f
# ╟─a0089fff-d8fe-53b2-ac23-48bafeea1ea2
# ╟─9626171b-ab63-537a-8fe4-7eb26c75fcea
# ╟─e9a964c0-11e8-5640-bdbf-8264d4368421
# ╟─d5c2ea6e-bf0d-5d22-a696-e8f290842dc7
# ╟─99f3b5f7-8ab3-574a-a1f3-efaa86210309
# ╟─4584ab7a-3a8f-5e1c-80d3-33d41b84ea91
# ╟─8fb49f82-877b-5f76-a5e2-81fc86ad4b47
# ╟─b64a88e1-e9f0-5ca3-8d9d-48544e4d8f23
# ╟─288722a1-5764-5040-ba50-443e820f0019
# ╟─4886d0df-2fe6-52d8-87fd-1ff17fa24d0e
# ╟─029dec92-f9ac-55bd-a91c-b688e83ac7cd
# ╟─4f7df93c-abf9-5735-a66a-52530504750f
# ╟─e0a73702-8edc-5a0f-ab35-1d59f1f111e8
# ╟─19561499-1ff9-5ff0-a65b-b85a089025d5
# ╟─87e9bbc4-548f-5b15-b30d-bf9eead6e34d
# ╟─5f0c3b52-7a0e-5d11-9c55-2f6d1b8a4e03
# ╟─acc7f9ce-4ad9-562a-addd-f3bc2128f23b
# ╟─39e304f6-9c48-5fc6-8557-be9113fdf74f
# ╟─0f0d2a7b-edc0-5da7-a231-e7c4a24383f9
# ╟─6317a1cf-998a-5795-a6d0-ebaec62a9c5e
# ╟─5f0c3b52-7a0e-5d11-9c55-2f6d1b8a4e02
# ╟─868e51d7-3c20-5d76-8f5c-bbced5e04052
# ╟─4c73f1d1-c46e-5822-b365-a8d5c77e6467
# ╟─4f2aa84e-3f66-5a40-bff9-3ca830d572ff
# ╟─72ac305b-988b-53d2-8808-c8ea8c95905b
# ╟─5d8339f9-4692-54a6-9f90-0765f47833d2
# ╟─dfcb4b71-3601-5ffc-addc-f2e03bf294aa
