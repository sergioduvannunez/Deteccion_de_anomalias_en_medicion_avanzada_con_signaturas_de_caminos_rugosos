### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 0ba6df4b-9c8a-4ec3-8ed0-e22c7c270e5c
begin
	import Pkg
	Pkg.activate(joinpath(@__DIR__, "entorno"); io=devnull); Pkg.instantiate(; io=devnull)
	using Statistics, LinearAlgebra, Random, Dates, Mmap
	using StaticArrays, NearestNeighbors, SpecialFunctions
	using DuckDB, NPZ, JSON, Plots, PlutoUI
	BLAS.set_num_threads(1)          # el paralelismo se reparte por ventanas, no dentro del álgebra
	gr(size=(680, 330), legendfontsize=8, guidefontsize=9, tickfontsize=8, titlefontsize=10, dpi=150, fmt=:png)
end;

# ╔═╡ e0972138-f3d9-4dee-af34-0d092ea8e03d
md"""
# Réplica verificable del artículo
## Detección de anomalías en medición avanzada: magnitud y forma de la curva de carga con signaturas de caminos rugosos

Este cuaderno rehace, en Julia y desde cero, lo que afirma el artículo. No supone conocimientos previos de signaturas, cópulas ni detección de anomalías: cada concepto se explica antes de usarse.

**Edición pública.** Los datos de consumo son privados y no se distribuyen. Las tablas y figuras de resultados se calcularon con ellos y se muestran ya ejecutadas; sólo contienen valores agregados. Las curvas que ilustran una semana, un medidor o un año son **simuladas**. Sin los datos, las celdas que los leen no se pueden volver a ejecutar.

### Cómo está organizado

Cada tema sigue el mismo orden: **la idea** en palabras, **un ejemplo** pequeño, **el enunciado**, **la idea de la demostración**, **una figura** y **la comprobación** con código. Lo que haría pesada la lectura está en los anexos, completo y a la vista:

| Anexo | Contenido | Cuándo ir |
|:--|:--|:--|
| [Anexo A](#sA) | Conceptos previos, con un ejemplo cada uno | Si un término no resulta familiar |
| [Anexo B](#sB) | Demostraciones paso a paso | Si se quiere revisar cada paso |
| [Anexo C](#sC) | Código largo: carga de datos, detectores y comprobaciones | Si se quiere auditar el cálculo |
| [Anexo D](#sD) | Código de las figuras | Si se quiere modificar una figura |
| [Anexo E](#sE) | Lista completa de cifras contrastadas | Si se busca una cifra concreta |

**Ruta corta:** [Sección 1](#s1), [Sección 2.1](#s2.1), los apartados «Lectura» de la [Sección 5](#s5), la [Sección 7](#s7) y la [Sección 8](#s8).

### El estudio en un esquema
"""

# ╔═╡ 86c623d1-4091-45c8-bdcc-caae23460817
TableOfContents(title="Contenido", depth=3)

# ╔═╡ 7eb1d01e-f77b-4fb8-b31e-dd8c6e5b271a
md"""
**Rutas.** Son lo único que hay que ajustar en otro computador. Los datos originales sólo se leen; lo que se calcula se guarda en `cache`.
"""

# ╔═╡ 057af28b-b270-457d-b14b-87bde631ba56
begin
	const TESIS  = get(ENV, "DATOS_ESTUDIO", joinpath(@__DIR__, "datos"))      # carpeta privada, no publicada
	const CRUDOS = joinpath(TESIS, "Raw_Processed")                     # 115 archivos Parquet, 5 GB
	const TABLAS = joinpath(TESIS, "outputs", "tablas_framework")       # tasas y Jaccard publicados
	const MULTI  = joinpath(TESIS, "outputs", "multiescala")            # puntuaciones sin inyección
	const PREVIO = get(ENV, "DATOS_PREVIOS", joinpath(@__DIR__, "datos", "previos"))
	const CACHE  = get(ENV, "DATOS_CACHE", joinpath(@__DIR__, "cache"))
end;

# ╔═╡ fbe5aa15-d309-458d-8dc8-7f53d385be2c
md"""
**Cómo se lee una tabla de comprobación.** Cada valor lleva una marca:

- **✓ exacto**: coincide en todos los decimales que escribe el artículo;
- **≈ cercano**: la diferencia no pasa de la tolerancia (o de una unidad del último decimal, que es redondeo);
- **✗ difiere**: la diferencia es mayor;
- **✓ se cumple**: se confirma una afirmación que no tiene una cifra comparable. Confirma el fenómeno, **no el valor**.

Las tolerancias se fijaron antes de ver la réplica: tasas ±0.02, Jaccard ±0.03, cocientes ±15 %, ``d`` de Cohen ±0.3. Las funciones `verifica` (compara) y `marcador` (dibuja la tabla) están en el [Anexo C1](#sC1).
"""

# ╔═╡ 90e32319-de21-4b03-adbc-de6dba7f64ee
md"""
# $(HTML("<a id='s1'></a>"))1. La idea en una figura

La medición avanzada (AMI) registra el consumo de cada usuario hora a hora. Una semana son 168 lecturas, es decir, una curva. Puede mirarse de dos maneras:

- **magnitud**: las lecturas en Wh, con su tamaño y su hora;
- **forma**: la misma curva reescalada para que su mínimo sea 0 y su máximo sea 1. Olvida cuánto se consume y conserva cómo sube y baja.

La fórmula de la forma es ``\tilde x_j=\dfrac{w_j-\min w}{\max w-\min w}``.

**Un ejemplo de cuatro horas.** Alguien instala una derivación y el medidor sólo registra la mitad:

| | hora 1 | hora 2 | hora 3 | hora 4 |
|:--|--:|--:|--:|--:|
| Consumo real (Wh) | 100 | 200 | 400 | 100 |
| Consumo medido (Wh) | 50 | 100 | 200 | 50 |
| Forma del real | 0 | 1/3 | 1 | 0 |
| Forma del medido | 0 | 1/3 | 1 | 0 |

La magnitud cambió en las cuatro horas y la forma no cambió en ninguna. **Un detector sólo puede ver lo que su representación conserva**: quien mire la forma no verá esta derivación, por bueno que sea su algoritmo. Todo el artículo desarrolla esta idea.

La figura repite el ejemplo con una semana completa. Para la parte matemática se usan semanas simuladas, de modo que las Secciones 1 y 2 funcionan sin los datos reales.
"""

# ╔═╡ 50d58a3f-c823-4728-b1ff-606ad0a22e89
"Semana simulada de un hogar: consumo base, pico de la mañana, pico de la noche y ruido multiplicativo."
function semana(rng)
	nivel = 100 * exp(0.6randn(rng)); a, b = rand(rng), 1 + rand(rng); h1, h2 = 6 + 3rand(rng), 18 + 4rand(rng)
	dia(h) = 0.3 + a * exp(-((h - h1) / 1.5)^2) + b * exp(-((h - h2) / 2.2)^2)
	[nivel * dia(mod(j, 24)) * exp(0.25randn(rng)) for j in 0:167]
end;

# ╔═╡ ef1f0628-07b2-4549-9383-ce842061f0c9
"Normalización mín–máx por ventana (columna). Una ventana constante queda en cero."
function normalizar(w)
    a, b = extrema(w)
    b - a > 1e-12 ? (w .- a) ./ (b - a) : zero(float.(w))
end;

# ╔═╡ 96f08a9c-0210-4380-9239-83ecf7a6ec52
md"""
# $(HTML("<a id='s2'></a>"))2. Marco matemático

Esta sección responde cinco preguntas, cada una con su demostración:

1. ¿Qué anomalías no puede ver un detector, sea cual sea su algoritmo? ([Sección 2.1](#s2.1))
2. ¿Cómo se resume la forma de una curva en pocos números? ([Sección 2.2](#s2.2))
3. ¿Qué ven esos números que no ven los rasgos habituales? ([Sección 2.3](#s2.3))
4. ¿Cómo se mide si dos detectores se repiten o se complementan? ([Sección 2.4](#s2.4))
5. ¿Es estable la agrupación de detectores que resulta? ([Sección 2.5](#s2.5))

## $(HTML("<a id='s2.1'></a>"))2.1 Qué es ser ciego

**La idea.** Un detector trabaja en dos pasos. Primero convierte la semana en números (su *representación*). Después puntúa esos números y alerta si la puntuación pasa un umbral. Si una anomalía no altera los números del primer paso, el segundo no puede notarla.

**Definición.** Una representación ``R`` transforma una ventana ``w`` en los números que recibe el detector. Su *grupo de invariancia* ``G_R`` reúne las transformaciones que no cambian esos números: ``G_R=\{T: R(T(w))=R(w)\ \text{para toda } w\}``. La **tasa de alerta** ``\mathrm{AR}=\Pr(s>\tau)`` se mide en ventanas de referencia y la **tasa de detección** ``\mathrm{DR}=\Pr(s>\tau)``, en ventanas alteradas.

En este estudio el umbral siempre se elige para que ``\mathrm{AR}=0.10``. Marcar al azar una de cada diez ventanas también da ``\mathrm{DR}=0.10``. Por eso **0.10 es el punto de comparación de todo el artículo**. (Umbral y cuantil: [Anexo A1](#sA1).)
"""

# ╔═╡ 23eb11ca-09c8-4e8b-bd65-907a8e601314
md"""
**Cómo leer la figura.** La curva gris es la puntuación de las semanas de referencia y la roja, la de las alteradas. El área roja a la derecha del umbral es la tasa de detección. A la izquierda, las dos curvas coinciden y se detecta un 10 %: el azar. En el centro se detecta más. A la derecha se detecta **menos que al azar**: la anomalía hace que la semana parezca más normal. Los tres casos aparecen en los resultados.

**Proposición (ceguera exacta).** Si ``T\in G_R`` y las ventanas alteradas se toman al azar de la referencia, entonces ``\mathrm{DR}=\mathrm{AR}`` en esperanza, para cualquier puntuación ``s``.

**Demostración.** Como ``R(T(w))=R(w)``, se cumple ``s(R(T(w)))=s(R(w))``: cada ventana alterada recibe la misma puntuación que su original. La original es una ventana de referencia elegida al azar, y supera ``\tau`` con probabilidad ``\mathrm{AR}``. ``\blacksquare``

**Proposición (ceguera en ley).** Si ``T(W)`` tiene la misma distribución que ``W``, todo detector tiene área bajo la curva ROC igual a ``1/2``, use la representación que use.

Este caso es más fuerte: ni siquiera cambiar de representación ayuda, porque las ventanas alteradas son, en conjunto, indistinguibles de las normales. El área bajo la curva ROC es la probabilidad de que una ventana alterada puntúe más que una normal ([Anexo A3](#sA3)); con dos poblaciones iguales es ½. Los detalles están en el [Anexo B1](#sB1).

**Proposición (fusión).** El par ``(R_1,R_2)`` es invariante ante ``T`` si y sólo si lo son los dos: ``G_{(R_1,R_2)}=G_{R_1}\cap G_{R_2}``.

**Demostración.** Dos pares son iguales cuando lo son sus dos componentes: ``(R_1,R_2)\circ T=(R_1,R_2)`` equivale a ``R_1\circ T=R_1`` y ``R_2\circ T=R_2``. ``\blacksquare``

**Para qué sirve.** Quien combina un detector de magnitud con uno de forma sólo ignora lo que **ambos** ignoran. Es el argumento para usar las dos familias.
"""

# ╔═╡ 54ec021a-36f6-40de-b129-72d2928b7f6e
md"""
## $(HTML("<a id='s2.2'></a>"))2.2 La signatura

**El problema.** La forma de una semana tiene 168 valores. Se busca un resumen corto que recuerde el **orden** en que ocurren las cosas. Una media o un histograma no lo recuerdan: dan lo mismo si el pico llega antes o después del valle.

**La idea.** La curva se mira como el recorrido de un punto que avanza en el tiempo ``t`` mientras sube y baja en ``\tilde x``. La signatura anota, nivel por nivel, cómo fue ese recorrido:

| Nivel | Qué anota | Cuántos números |
|:--|:--|:--|
| 1 | cuánto avanzó en total en cada dirección | 2 |
| 2 | áreas: cuánto avanzó en una dirección mientras avanzaba en la otra | 4 |
| 3 y 4 | combinaciones de tres y cuatro avances, en orden | 8 y 16 |

**Un ejemplo que se calcula a mano.** Dos caminos van de la esquina ``(0,0)`` a la ``(1,1)``. Uno va primero a la derecha y luego sube. El otro sube primero.
"""

# ╔═╡ 35778dd6-4ef5-456e-b726-dc3eaaafe126
md"""
Los dos llegan al mismo punto, así que el nivel 1 es igual, ``(1,1)``. El nivel 2 los distingue. ``S^{xy}`` suma lo recorrido hacia arriba **multiplicado por lo que ya se había avanzado a la derecha**:

- en el primer camino, cuando se sube ya se avanzó 1, y ``S^{xy}=1``; cuando se avanza aún no se había subido, y ``S^{yx}=0``;
- en el segundo camino ocurre lo contrario.

La mitad de la diferencia, ``\tfrac12(S^{xy}-S^{yx})=\pm\tfrac12``, es el **área de Lévy**: el área con signo entre el camino y la recta que une sus extremos.

**Definición.** La ventana normalizada ``\tilde x`` se convierte en el camino plano ``X=(t,\tilde x)``, con el tiempo de 0 a 1. Su signatura es la colección de integrales iteradas ([Anexo A4](#sA4))

```math
S^{i_1\cdots i_k}=\int_{0<u_1<\cdots<u_k<1}\mathrm dX^{i_1}_{u_1}\cdots\mathrm dX^{i_k}_{u_k},\qquad i_j\in\{t,x\}.
```

Hasta el nivel ``n`` tiene ``2+4+\cdots+2^n=2^{n+1}-2`` números: 6, 14 y 30 para ``n=2,3,4``.

### Cómo se calcula: la identidad de Chen

**Proposición (Chen).** Si un camino ``X`` se parte en dos tramos ``Y`` y ``Z``, entonces ``S(X)=S(Y)\otimes S(Z)``, es decir, ``S^{(k)}(X)=\sum_{j=0}^k S^{(j)}(Y)\otimes S^{(k-j)}(Z)``. Un tramo recto de incremento ``e`` tiene ``S^{(k)}=e^{\otimes k}/k!``.

El símbolo ``\otimes`` indica todos los productos posibles, en orden: ``(a_1,a_2)\otimes(b_1,b_2)=(a_1b_1,\,a_1b_2,\,a_2b_1,\,a_2b_2)`` ([Anexo A5](#sA5)).

**Idea de la demostración.** En cada integral los tiempos están ordenados. Si se corta el camino en un instante, los primeros ``j`` tiempos caen antes del corte y los demás, después. Cada reparto da un producto de dos integrales independientes, y se suman todos los repartos. Los pasos están en el [Anexo B2](#sB2).

**Comprobación a mano.** En el primer camino del ejemplo, los tramos son ``e_1=(1,0)`` y ``e_2=(0,1)``. El nivel 2 es ``\tfrac12e_1\otimes e_1+e_1\otimes e_2+\tfrac12e_2\otimes e_2``, es decir, ``(\tfrac12,\,1,\,0,\,\tfrac12)``. La función da lo mismo (dos números del nivel 1 y cuatro del nivel 2):
"""

# ╔═╡ a1135840-05ce-4d2b-97f7-acadf615be89
begin
	"Signatura a nivel 4 de un camino plano (u, v): 2 + 4 + 8 + 16 = 30 números, tramo a tramo por la identidad de Chen."
	function signatura4(u, v)
	    S1 = @SVector zeros(2); S2 = @SVector zeros(4); S3 = @SVector zeros(8); S4 = @SVector zeros(16)
	    @inbounds for j in 1:length(u)-1
	        e1 = SVector(Float64(u[j+1] - u[j]), Float64(v[j+1] - v[j]))   # incremento del tramo
	        e2 = kron(e1, e1) / 2;  e3 = kron(e2, e1) / 3;  e4 = kron(e3, e1) / 4
	        S4 += kron(S3, e1) + kron(S2, e2) + kron(S1, e3) + e4          # S(X*Y) = S(X) ⊗ S(Y)
	        S3 += kron(S2, e1) + kron(S1, e2) + e3
	        S2 += kron(S1, e1) + e2
	        S1 += e1
	    end
	    vcat(S1, S2, S3, S4)
	end
	"Con un solo argumento, el primer canal es el tiempo, de 0 a 1."
	signatura4(x) = signatura4(range(0, 1; length=length(x)), x)
end;

# ╔═╡ bd9ef107-f660-4260-892a-3540ffb74965
function signaturas(W)
    S = Matrix{Float64}(undef, 30, size(W, 2))
    Threads.@threads for i in axes(W, 2)
        S[:, i] = signatura4(normalizar(Float64.(@view W[:, i])))
    end
    S
end;

# ╔═╡ 1f759e6f-dbe9-4523-b03d-4698ff97cfc6
signatura4([0, 1, 1], [0, 0, 1])[1:6]

# ╔═╡ 506e6242-964b-4994-b0a6-c1be080f7b35
md"""
La función recorre la semana tramo a tramo y multiplica. Su costo es proporcional al largo de la ventana. Se comprueba de dos formas: (a) se parte una semana por la mitad y se multiplican las dos signaturas; (b) se calculan las 30 integrales iteradas por suma numérica directa, sin usar Chen (código en el [Anexo C2](#sC2)).
"""

# ╔═╡ 1a9bc3c1-ade8-4448-b3fd-4bd31efcc6d4
md"""
**La signatura como huella digital.** La figura muestra los 30 números de una semana, de la misma semana con el 55 % desviado y de otra semana distinta.
"""

# ╔═╡ ee1d82d1-26d6-4074-909d-88d6cb77cee7
md"""
Los puntos amarillos caen dentro de los azules: la derivación no deja rastro en la signatura. La semana B, con otra forma, da otra huella.
"""

# ╔═╡ 6303496c-af85-4e47-a763-1cc481a072ba
md"""
### Los niveles 1 y 2 tienen lectura física

**La idea.** Los primeros números de la signatura no son abstractos: dicen dónde empieza y termina la curva y qué tan alta se mantiene.

**Proposición.** Sea ``m=\int_0^1\tilde x\,\mathrm dt`` la altura media de la curva normalizada, que el artículo llama *factor de carga relativo*. Entonces:
1. ``S^t=1`` y ``S^x=\tilde x(1)-\tilde x(0)``;
2. ``S^{xt}=m-\tilde x(0)`` y ``S^{tx}=\tilde x(1)-m``, de modo que ``S^{tx}+S^{xt}=S^tS^x``;
3. el área de Lévy es ``A=\tfrac12(S^{tx}-S^{xt})=\tfrac12(\tilde x(0)+\tilde x(1))-m``.

**Idea de la demostración.** ``S^{xt}`` suma, a lo largo del tiempo, cuánto ha subido la curva desde el inicio: eso es el área bajo la curva menos la altura inicial. Las demás se obtienen restando. La cuenta completa está en el [Anexo B3](#sB3).

**En palabras.** ``m`` dice cuánto tiempo pasa la casa cerca de su propio máximo: es pequeño si hay un pico corto y grande si el consumo se sostiene. El área de Lévy compara la curva con la recta que une su inicio y su final: es negativa si la curva queda por encima de esa recta y positiva si queda por debajo.
"""

# ╔═╡ 8be890f0-b93f-4d7d-ae30-f7f5b08eb3dd
md"""
### La signatura completa determina la curva

**Teorema (unicidad, con canal de tiempo).** Dos ventanas normalizadas no constantes con la misma signatura completa son iguales.

**Por qué importa.** Garantiza que el resumen no confunde dos formas distintas, si se toman suficientes niveles.

**Idea de la demostración.** Algunos términos de la signatura son promedios de la curva ponderados por potencias del tiempo: ``\int y``, ``\int y\,(1-v)``, ``\int y\,(1-v)^2``, y así sucesivamente. Conocer todos esos promedios equivale a conocer la curva, porque los polinomios aproximan cualquier función continua. El [Anexo B4](#sB4) desarrolla cada paso. El artículo cita el teorema general de Hambly y Lyons; para una curva con tiempo basta este argumento elemental.

**Qué se pierde al truncar.** El estudio usa hasta el nivel 4. La figura reconstruye un día usando sólo los promedios que contiene cada nivel. Con nivel 4 se recupera la tendencia; los picos exigen más niveles.
"""

# ╔═╡ 4223a945-1007-449d-b286-6209f0b9872c
md"""
### El orden del recorrido aparece en el nivel 3

**La idea.** Un día que empieza y termina igual puede recorrerse al revés, como un video hacia atrás. ¿Lo nota la signatura? Los niveles 1 y 2 no. El nivel 3, sí.

**Proposición.** Sea ``\tilde x`` un perfil cerrado, ``\tilde x(0)=\tilde x(1)``, e ``y(u)=\tilde x(1-u)`` el mismo perfil recorrido al revés. Los niveles 1 y 2 de ambos coinciden. En el nivel 3,

```math
S^{xtt}(\tilde x)-S^{xtt}(y)=\int_0^1(\tilde x_v-\tilde x_0)(1-2v)\,\mathrm dv,
```

que es distinto de cero salvo que el consumo esté equilibrado alrededor del centro de la ventana.

**Idea de la demostración.** Los niveles 1 y 2 sólo dependen de los extremos y de la altura media (apartado anterior), y ninguno cambia al invertir. El término ``S^{xtt}`` pesa más el consumo del comienzo que el del final, y por eso cambia si se invierte el día ([Anexo B5](#sB5)).
"""

# ╔═╡ 27ecebbe-73ef-4582-9df6-599809395252
md"""
**Consecuencia (rasgos impares).** El rasgo ``u=S^{(3)}(x)-S^{(3)}(\text{invertida})`` cambia de signo al invertir el tiempo y no es idénticamente nulo. Un rasgo así se llama *impar*. La [Sección 2.3](#s2.3) explica por qué importan. El área de Lévy de ``(t,\tilde x)``, en cambio, es *par*: su fórmula es simétrica en los extremos y ``m`` no depende del orden.
"""

# ╔═╡ 58cd393a-e5d5-4cee-9e10-0ddcc0644c78
md"""
### La forma es ciega a los cambios de escala y de nivel

**Corolario (invariancia afín).** Si ``a>0``, las ventanas ``x`` y ``ax+b`` tienen la misma ventana normalizada y la misma signatura. Todo detector de forma es ciego a esas transformaciones.

**Demostración.** El mínimo y el máximo de ``ax+b`` son ``a\min x+b`` y ``a\max x+b``. Al normalizar, ``\frac{(ax_j+b)-(a\min x+b)}{a(\max x-\min x)}=\tilde x_j``. Las transformaciones afines crecientes están en ``G_R`` y se aplica la proposición de ceguera exacta. ``\blacksquare``

**Tres anomalías del estudio son de este tipo:**

| Anomalía | Fórmula | ``a`` | ``b`` |
|:--|:--|:--|:--|
| Derivación | ``\alpha w`` | ``\alpha`` | 0 |
| Caída | ``\gamma w`` | ``\gamma`` | 0 |
| Suavización | ``\beta w+(1-\beta)\bar w`` | ``\beta`` | ``(1-\beta)\bar w`` |

La tercera sorprende: acercar todas las lecturas a la media también es un cambio de escala, y la forma no lo ve. La comprobación con los 12 detectores está en la [Sección 4.3](#s4.3), cuando ya están programados.
"""

# ╔═╡ 709d7868-1d98-4d3e-97b5-9c154387b3cf
md"""
## $(HTML("<a id='s2.3'></a>"))2.3 Teorema de paridad

**La idea.** Piense en un video de un remolino y en el mismo video proyectado al revés. Cada fotograma aparece el mismo número de veces: el histograma de posiciones, la energía y el espectro de frecuencias son idénticos. Sólo el **sentido** del giro cambió. Un rasgo que no distingue el video de su inverso se llama *par*. Uno que cambia de signo se llama *impar*.

La figura muestra dos recorridos simulados que giran en sentidos opuestos.
"""

# ╔═╡ 21b06345-198f-4067-aaad-38ce858d8767
md"""
**Cómo leerla.** Arriba, los dos recorridos se parecen: a simple vista no se sabe cuál gira en cada sentido. Abajo a la izquierda, sus histogramas coinciden. Abajo a la derecha, el área que barren crece en uno y decrece en el otro. El área de Lévy es la única de las tres medidas que los separa.

**Definición.** Sea ``g`` una transformación que aplicada dos veces no hace nada, por ejemplo invertir el tiempo. Una representación ``\varphi`` es *par* si ``\varphi\circ g=\varphi``, y un rasgo ``u`` es *impar* si ``u\circ g=-u``.

**Teorema.** Sea ``\{P_a\}`` una familia de leyes, donde ``a`` mide cuánto y hacia dónde se gira, tal que invertir el tiempo cambia ``P_a`` por ``P_{-a}``. Si ``\varphi`` es par, ``\varphi(W)`` tiene la misma ley con giro ``a`` y con giro ``-a``. Si además el modelo es diferenciable en media cuadrática en ``a=0``, la información de Fisher sobre ``a`` que contiene ``\varphi(W)`` es cero.

**En palabras.** Un detector con rasgos pares no puede saber en qué sentido se gira, por muchos datos que tenga. Además, tarda mucho en notar que un giro empieza: cerca de cero, su respuesta es plana. La *información de Fisher* mide justamente cuánto cambia un rasgo cuando ``a`` se mueve un poco ([Anexo A7](#sA7)).

**Idea de la demostración.** Invertir el tiempo no altera ``\varphi``, pero convierte ``a`` en ``-a``. Por tanto, la distribución de ``\varphi`` es una función par de ``a``. Una función par y derivable tiene derivada cero en el origen. El [Anexo B6](#sB6) lo demuestra con rigor.

**Qué rasgos son pares.** La distribución de valores, el espectro y la autocorrelación lo son ante la inversión del tiempo.

**Experimento.** Se simulan partículas que giran alrededor de un pozo,

```math
\mathrm dZ=-\nabla U(Z)\,\mathrm dt+a\,R\nabla U(Z)\,\mathrm dt+\sqrt2\,\mathrm dB,\qquad R=\text{giro de }90^\circ.
```

El primer término las empuja hacia el fondo del pozo, el segundo las hace girar y el tercero es ruido. Se usan dos pozos: una *parábola* (un fondo) y un *doble pozo* (dos fondos). El giro no cambia la distribución de posiciones ([Anexo B6](#sB6)). Se comparan recorridos con giro ``a`` y ``-a`` mediante 12 rasgos pares y el área de Lévy, que en un camino de dos canales es impar. El simulador está en el [Anexo C3](#sC3).
"""

# ╔═╡ 109c1969-e8ab-46a5-8809-0f7c4fc79ede
md"""
**Lectura.** Los puntos azules son los rasgos pares: todos quedan en 0.5, el azar. El rombo es el área de Lévy, que distingue el sentido casi siempre.

### Qué tan pronto detecta un rasgo impar

**La idea.** Cuanto más larga es la observación, más pequeño es el giro que puede detectarse. Con un rasgo impar, observar cuatro veces más tiempo permite ver giros de la mitad de tamaño.

**Proposición.** Si un rasgo impar es un promedio sobre una ventana de largo ``T`` con teorema central del límite, detecta giros de tamaño ``a\asymp T^{-1/2}``. Un rasgo par necesita ``a\asymp T^{-1/4}``: observar dieciséis veces más para la misma mejora.

**Idea de la demostración.** La señal de un rasgo impar crece en proporción a ``a`` y la de uno par, en proporción a ``a^2``. El ruido de un promedio baja como ``1/\sqrt T`` ([Anexo A2](#sA2)). Se detecta cuando la señal iguala al ruido ([Anexo B7](#sB7)).

**Comprobación.** Para cada ``T`` se busca el giro con el que el área bajo la curva llega a 0.75 al comparar con ``a=0``. En escala logarítmica, la teoría predice una recta de pendiente ``-0.5``.
"""

# ╔═╡ 1c8a1d34-33e1-47fc-8e53-5265651c07fb
md"""
### Ventaja frente a rasgos clásicos y costo frente a DTW

**Aparición de un giro.** En el doble pozo se compara ``a=0`` con ``a>0``. Se elige el mejor de 13 rasgos clásicos en una mitad de los recorridos y se evalúa en la otra, para no premiar el azar. La ventaja del artículo (+0.10 a +0.13) proviene de otra configuración, de modo que aquí se comprueba el signo y el orden de magnitud.

**Costo.** DTW (alineamiento temporal dinámico) compara dos curvas buscando la mejor manera de estirar una para que calce con la otra. Llena una tabla de ``L\times L`` casillas por cada par de curvas. La signatura, sin canal de tiempo, no depende de la velocidad del recorrido: cuesta ``L`` pasos por curva, y comparar dos signaturas es restar 30 números. Se clasifican dos figuras recorridas a velocidad variable por su vecino más cercano, con tres niveles de ruido.
"""

# ╔═╡ d752a9ff-b58a-4dd3-a818-f4aff453b90d
md"""
**Lectura.** Con poco ruido, la signatura acierta tanto como DTW y cuesta mucho menos. Con ruido alto, DTW acierta más. La afirmación «misma exactitud» vale, por tanto, en curvas poco ruidosas.
"""

# ╔═╡ 4f812c0f-668c-4498-ac41-f985a1171741
md"""
## $(HTML("<a id='s2.4'></a>"))2.4 El foso de Jaccard

**La idea.** Dos inspectores reciben 100 casas y cada uno señala 10. Si señalan las mismas, uno sobra. Si señalan casas distintas, se complementan. El índice de Jaccard mide cuánto se repiten:

```math
J=\frac{\text{casas que señalan ambos}}{\text{casas que señala al menos uno}}.
```


| Casas en común | Casas en total | ``J`` | Lectura |
|--:|--:|--:|:--|
| 10 | 10 | 1 | son el mismo inspector |
| 5 | 15 | 0.33 | se repiten bastante |
| 1 | 19 | 0.053 | **lo que daría el azar** |
| 0 | 20 | 0 | se excluyen |

La tercera fila es la referencia. Si los dos eligen sin relación, cada casa que marca el primero tiene un 10 % de probabilidad de estar en la lista del segundo: se espera una en común. **Un Jaccard de 0.05 no indica exclusión, sino independencia.** Se llama *foso* a la situación en que ``J`` es alto dentro de cada familia de detectores y bajo entre familias.

### Qué valor toma con muchas ventanas

**Teorema (límite).** Si las ventanas forman una sucesión estacionaria y ergódica, y las puntuaciones tienen marginales continuas y estrictamente crecientes en los cuantiles ``q_A,q_B``, con cópula ``C``, entonces casi seguramente

```math
J_N\to J=\frac{\pi}{p_A+p_B-\pi},\qquad \pi=p_A+p_B-1+C(1-p_A,\,1-p_B).
```


**En palabras.** ``p_A`` y ``p_B`` son las fracciones que marca cada detector y ``\pi`` es la fracción que marcan ambos. El Jaccard sólo depende de cómo se relacionan las puntuaciones **en su extremo alto**, donde están las alertas. La *cópula* es la función que describe esa relación sin importar las unidades de cada puntuación ([Anexo A6](#sA6)). *Estacionaria y ergódica* quiere decir que las ventanas se comportan igual a lo largo del tiempo y que un promedio largo se acerca al valor verdadero.

**Idea de la demostración.** Con muchas ventanas, los umbrales empíricos se acercan a los verdaderos y las frecuencias, a las probabilidades. Después se cuenta: lo que marca al menos uno es la suma de los dos menos lo común ([Anexo B8](#sB8)).

**Independencia.** Si las puntuaciones no tienen relación, ``\pi=p_Ap_B`` y ``J_{\mathrm{ind}}=\dfrac{p_Ap_B}{p_A+p_B-p_Ap_B}``. El cociente ``J/J_{\mathrm{ind}}`` y el *lift* ``\pi/(p_Ap_B)`` valen 1 en ese caso. Son las dos medidas que usa el artículo.
"""

# ╔═╡ 2414856d-f5dc-4ba2-80e0-5b7329826c5f
md"""
**Cómo leerla.** Cada punto es una ventana con las puntuaciones de dos detectores. Las líneas negras son los umbrales. En amarillo, las que marca uno solo. En rojo, las que marcan ambos: la esquina superior derecha. ``J`` es la proporción de rojos entre los puntos de color. Abajo se ve que incluso una correlación de 0.5 da un ``J`` de sólo 0.19.
"""

# ╔═╡ 05873497-a76f-4826-bcda-d914f35961a9
md"""
### Con qué precisión se mide

**Teorema (velocidad y bootstrap).** Si además la dependencia entre ventanas decae geométricamente (``\beta``-mezcla) y ``C`` tiene derivadas parciales continuas cerca de ``(1-p_A,1-p_B)``, entonces ``\sqrt N(J_N-J)`` es asintóticamente normal y el bootstrap de bloques móviles es consistente.

**En palabras.** El error de ``J`` baja como ``1/\sqrt N``: con cuatro veces más ventanas, la mitad de error. El *bootstrap* estima ese error volviendo a muestrear los datos ([Anexo A8](#sA8)). Como las semanas vecinas se parecen, no conviene muestrearlas sueltas: se toman bloques seguidos. La demostración está en el [Anexo B9](#sB9).

**Comprobación.** (a) 15 detectores simulados forman 105 pares; se mide el error de ``J_N`` con ``N`` entre 500 y 8 000. (b) Se mide qué fracción de los intervalos del 95 % contiene el valor verdadero cuando las ventanas dependen entre sí.
"""

# ╔═╡ e0d2e5bc-752f-421b-aff6-fc1f93193b7c
md"""
### Cuándo un Jaccard bajo es obligatorio

**La idea.** Si un inspector señala 10 casas y otro, sólo 1, lo máximo que pueden tener en común es 1. Entonces ``J\le1/10`` aunque estén de acuerdo en todo. Un ``J`` bajo puede deberse al tamaño de las listas y no a la relación entre ellas.

**Teorema (cotas de Fréchet y foso forzado).** En las ventanas del tipo ``k``, con ``a=\mathrm{DR}_k(s_A)`` y ``b=\mathrm{DR}_k(s_B)``,

```math
\frac{(a+b-1)^+}{\min(1,a+b)}\le J_k\le\frac{\min(a,b)}{\max(a,b)}.
```


La notación ``(z)^+`` significa «``z`` si es positivo y 0 si no». La demostración, corta, está en el [Anexo B10](#sB10).
"""

# ╔═╡ 7d5ab7c9-9665-46bd-8f28-bac78709a785
md"""
**Lectura.** En una caída, la forma marca el 10 % (es ciega) y la magnitud, el 0.2 %. ``J`` no puede pasar de 0.02, haya o no relación entre ellas. Por eso el artículo no interpreta ``J`` solo, sino dividido por ``J_{\mathrm{ind}}``.

**Proposición (mezcla de tipos).** Si una fracción ``\rho_k`` de las ventanas es del tipo ``k`` y ``\rho=\sum_{k\ge1}\rho_k``, entonces ``\pi=(1-\rho)\pi_0+\sum_k\rho_k\pi_k``, y la fracción de alertas que son anómalas es a lo sumo ``\rho/p``.

**Demostración.** La primera igualdad es la probabilidad total según el tipo de ventana. Para la segunda, ``\Pr(\text{anómala}\mid\text{alerta})=\sum_k\rho_k\mathrm{DR}_k/p\le\rho/p``, porque ``\mathrm{DR}_k\le1``. ``\blacksquare``

**Ejemplo.** Si el 5 % de las semanas es anómalo y se alerta sobre el 10 %, al menos la mitad de las alertas son semanas normales, incluso con un detector perfecto. Mezclarlas taparía la relación que interesa. Por eso el artículo mide ``J`` sólo sobre las ventanas alteradas.
"""

# ╔═╡ 8cc9cbfa-ab25-46e4-9afb-d1cda990d818
md"""
## $(HTML("<a id='s2.5'></a>"))2.5 Los bloques son estables

**La idea.** Si ``1-J`` se comporta como una distancia, los detectores pueden agruparse como si fueran puntos en un mapa: los que alertan parecido quedan cerca. Falta saber si el mapa cambia mucho cuando ``J`` se mide con un poco de error. No cambia: un error pequeño en ``J`` produce un error igual de pequeño en el agrupamiento.

**Proposición (métrica).** ``d(A,B)=1-J(A,B)`` es una distancia entre conjuntos. En particular, cumple la desigualdad triangular ``d(A,C)\le d(A,B)+d(B,C)``: ir de ``A`` a ``C`` pasando por ``B`` no acorta el camino ([Anexo B11](#sB11)).

**Proposición (estabilidad del agrupamiento).** Sea ``u_D(i,j)`` el mínimo, entre las cadenas que unen ``i`` con ``j``, del mayor eslabón según ``D`` (enlace simple). Si ``|D-E|\le\varepsilon`` en todas las entradas, entonces ``|u_D-u_E|\le\varepsilon``.

**En palabras.** Para ir de un detector a otro se permiten saltos por detectores intermedios, y sólo cuenta el salto más largo. Dos detectores están en el mismo grupo si hay una cadena de saltos cortos entre ellos. Al mover todas las distancias menos de ``\varepsilon``, el salto más largo también se mueve menos de ``\varepsilon`` ([Anexo B12](#sB12)). Como ``J_N`` se acerca a ``J`` a velocidad ``1/\sqrt N``, los grupos también.
"""

# ╔═╡ b0325e77-1e93-4bd5-92f4-41bd829ea14b
md"""
## $(HTML("<a id='s2.6'></a>"))2.6 Lo que el marco predice

Antes de mirar los datos, las proposiciones anteriores ya permiten anticipar cinco resultados. La [Sección 5](#s5) los pone a prueba.

| | Predicción | De dónde sale | Se comprueba en |
|:--|:--|:--|:--|
| P1 | La forma da ``\mathrm{DR}=0.10`` ante las tres anomalías de escala, con error ``\sqrt{0.09/M}`` | invariancia afín y ceguera exacta | [Sección 5.1](#s5.1) |
| P2 | Las dos familias forman dos bloques, visibles sin usar la etiqueta | cada familia conserva cosas distintas | [Sección 5.5](#s5.5) |
| P3 | En las anomalías de escala el Jaccard cruzado es pequeño por obligación | cotas de Fréchet | [Sección 5.5](#s5.5) |
| P4 | La detección de la forma crece con la profundidad de la signatura | el orden aparece en el nivel 3 | [Sección 5.3](#s5.3) |
| P5 | La forma detecta el desfase horario aunque no cambie la energía | el desfase no es afín | [Sección 5.3](#s5.3) |
"""

# ╔═╡ c45eba84-ed16-4c0b-8aed-63db0c752bec
md"""
# $(HTML("<a id='s3'></a>"))3. Datos

## $(HTML("<a id='s3.1'></a>"))3.1 De los archivos crudos a las semanas

**Qué hay.** El conjunto A son 115 archivos con lecturas horarias de 2023: unas 755 millones de filas. Cada fila dice qué medidor es, a qué hora corresponde y cuántos Wh registró.

**Qué se necesita.** Semanas completas de 168 lecturas, de lunes a domingo. Por cada mes se arma una matriz con una fila por hora y una columna por medidor, y de cada columna se recortan las semanas con estas reglas:

1. si una hora está repetida, se conserva la primera lectura;
2. si una semana sigue en el mes siguiente, sus últimas horas se buscan en el archivo de ese mes;
3. si faltan hasta 3 horas en total, se interpolan con una recta entre las lecturas vecinas;
4. si faltan entre 4 y 16 horas, se rellenan con cero;
5. si faltan más de 16 horas (cerca del 10 %), la semana se descarta.

La primera ejecución tarda unos tres minutos y guarda las semanas en disco. Después sólo se abren, sin cargarlas en memoria: por eso el cuaderno no agota el equipo. El código está en el [Anexo C4](#sC4).
"""

# ╔═╡ dc874f6a-2772-4cd5-8bdb-5808b0be703a
md"""
**Cómo se ve un medidor.** La figura usa un hogar simulado. Cada columna es un día y cada fila, una hora. Los colores oscuros son consumo alto. Se distinguen los hábitos de la casa: horas de sueño, mañanas y noches. Eso es la forma.
"""

# ╔═╡ 372b8a38-498f-4de4-8278-ed8720f0fc31
md"""
**Cuántas semanas aporta cada mes.** Octubre y noviembre tienen más porque sus archivos incluyen también semanas del mes anterior. La parte rayada son semanas que ya estaban en otro archivo. La [Sección 7.1](#s7.1) mide si eso altera los resultados.
"""

# ╔═╡ 19b4a339-f260-4947-b52f-2d66f4e18de5
md"""
**Lectura.** Las semanas reconstruidas en Julia coinciden **en número** con las del estudio en los 11 meses ([Anexo E](#sE)), sin haber usado su código. Es la base de todo lo que sigue: la réplica parte de las mismas ventanas.

## $(HTML("<a id='s3.2'></a>"))3.2 Conjunto B (2017–2021)

El artículo lo usa como contexto, para mostrar que en años anteriores la medición horaria era incompleta. Se repite la cascada de filtros:

1. **día válido**: al menos 20 de 24 horas;
2. **mes apto**: al menos 20 días válidos;
3. **usuario** regulado residencial;
4. **perfil completo**: debe haber un valor para cada combinación de 3 tipos de día por 24 horas, es decir, 72 valores.

El artículo llamaba al último paso «depuración final», sin decir en qué consiste. Aquí se identificó: exigir el perfil completo reproduce exactamente sus cifras.
"""

# ╔═╡ 74521330-fd45-4c71-be9d-e42e28ff0076
md"""
# $(HTML("<a id='s4'></a>"))4. Métodos

## $(HTML("<a id='s4.1'></a>"))4.1 Las siete anomalías

**Por qué se simulan.** No hay una lista confiable de fraudes o fallas confirmadas. Se toman semanas reales y se alteran de una manera conocida: así se sabe qué ventanas deberían detectarse. Cada transformación imita una falla real.

| Anomalía | Falla que imita | Qué hace | ¿La ve la forma? |
|:--|:--|:--|:--|
| PartialBypass | derivación | multiplica todo por ``\alpha\in[0.30,0.60]`` | no: es afín |
| SuddenDrop | corte o fuga | multiplica todo por ``\gamma\in[0.05,0.15]`` | no: es afín |
| Smoothing | datos manipulados | acerca todo a la media | no: es afín |
| FlipSchedule | zona horaria errada | rota cada día 12 horas | sí |
| SpikeEvent | sobrecarga breve | multiplica por 4–12 un bloque de 1–6 horas | no garantizado |
| FlatLine | medidor atascado | fija un tramo de 12–48 horas en un valor bajo | sí |
| SyntheticNoise | medidor ruidoso | suma ruido del 30–60 % de la desviación | sí |
"""

# ╔═╡ 1923a570-d1c3-4340-89ef-19fa7f012e14
const TIPOS = ["PartialBypass", "SuddenDrop", "Smoothing", "FlipSchedule", "SpikeEvent", "FlatLine", "SyntheticNoise"];

# ╔═╡ 7f1a7136-a9ed-41ca-8e0c-f52aed2357f3
"Aplica una anomalía a la ventana cruda w (168 lecturas)."
function anomalia(tipo, w, rng)
    u(a, b) = a + (b - a) * rand(rng)
    if     tipo == "PartialBypass"; return u(0.30, 0.60) .* w
    elseif tipo == "SuddenDrop";    return u(0.05, 0.15) .* w
    elseif tipo == "Smoothing";     β = u(0.10, 0.35); return β .* w .+ (1 - β) * mean(w)
    elseif tipo == "FlipSchedule";  return vec(circshift(reshape(w, 24, 7), (12, 0)))
    elseif tipo == "SyntheticNoise"
        δ = u(0.30, 0.60)
        return max.(0, w .+ δ * std(w; corrected=false) .* randn(rng, length(w)))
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
end;

# ╔═╡ 77ac889a-f085-4b5c-bc4f-3736600c691a
md"""
**Cómo leerla.** En gris, una semana simulada; en color, la alterada. La columna izquierda muestra los Wh y la derecha, la forma. En las tres primeras filas (azul) la columna derecha no cambia: la curva gris queda tapada por la alterada. Ningún detector de forma puede ver esas tres. En las cuatro últimas (naranja) la forma sí cambia.

**Cuántas se generan.** El número de ventanas alteradas por tipo es ``M=\lfloor\lfloor0.05N\rfloor/7\rfloor``: el 5 % de las ventanas, repartido entre los siete tipos. En enero, ``N=318\,349`` y ``M=2\,273``.
"""

# ╔═╡ a306d99a-61c1-4c66-bfe7-9c8633acd6e0
md"""
## $(HTML("<a id='s4.2'></a>"))4.2 Representaciones

**La idea.** Los detectores no reciben la curva tal cual. Hay cinco versiones, tres para cada manera de mirar:

- `aug` (magnitud): las 168 lecturas, más el logaritmo de la energía y del pico. Cada columna se centra en su mediana y se divide por su rango intercuartílico, para que ninguna domine por tener números más grandes.
- `pca` (magnitud): 10 números que resumen las 168 lecturas. Son las *componentes principales*, los patrones de consumo que más varían entre semanas ([Anexo A10](#sA10)).
- `sig2`, `sig3`, `sig4` (forma): la signatura de la curva normalizada, hasta cada nivel.
"""

# ╔═╡ effabdf3-b40e-453a-95f2-d81833c753fd
md"""
**Cómo leerla.** Arriba, el camino de la magnitud: de 168 lecturas a 10 números. Abajo, el de la forma: de 168 lecturas a 30 números. A partir de aquí, cada familia sólo ve su última columna o la del medio.

## $(HTML("<a id='s4.3'></a>"))4.3 Los 25 detectores

**Qué tienen en común.** Todos aprenden cómo es una semana corriente a partir de la referencia y devuelven una puntuación: **más puntuación, más rara**. Difieren en qué entienden por raro. La figura lo muestra con datos inventados de dos dimensiones, donde puede dibujarse.
"""

# ╔═╡ 2721c15a-0684-4316-9761-de0797ad5754
md"""
**Cómo leerla.** Los puntos son datos normales, en dos grupos. La zona rosada es donde cada detector alertaría (el umbral se fija con otros datos normales, para no medir a cada punto contra sí mismo). RobustZMAD mira cada coordenada por separado y PCAT2Q supone un solo grupo elíptico: los dos aceptan el hueco entre los grupos. Los demás se ajustan mejor a los dos grupos, cada uno a su manera. Por eso se usan muchos: si todos coinciden dentro de una familia, el resultado no depende de un algoritmo.

**Los 13 de magnitud:**

| Detector | Una ventana es rara si… | Recibe |
|:--|:--|:--|
| RobustZMAD | alguna lectura se aleja mucho de su mediana | `aug` |
| PCAT2Q | está lejos del centro, contando la dirección (Mahalanobis, [Anexo A10](#sA10)) | `pca` |
| KDE | hay pocas ventanas parecidas alrededor (densidad estimada) | `pca` |
| GMM | es poco probable en una mezcla de campanas de Gauss | `pca` |
| KMeans | está lejos del centro de su grupo | `pca` |
| HDBSCAN | está lejos de los 5 vecinos más cercanos que no son ruido | `pca` |
| OPTICS | está lejos de su vecino más cercano en una muestra de 3 000 | `pca` |
| LOF | está en una zona menos poblada que la de sus vecinos | `aug` |
| IForest | bastan pocos cortes al azar para aislarla | `aug` |
| OCSVM | cae fuera de la frontera que encierra a la mayoría | `aug` |
| Autoencoder | no puede reconstruirse bien después de comprimirla a 8 números | `aug` |
| RobustPCA | queda lejos de los 5 patrones principales | `aug` |
| Conformal | está más aislada que casi todas las ventanas de calibración | `aug` |

**Los 12 de forma,** con la signatura hasta los niveles 2, 3 y 4:

| Detector | Una ventana es rara si… | Variantes |
|:--|:--|:--|
| SigKernel | su signatura apunta en una dirección poco común | 3 |
| SigMaHaKNN | está lejos de sus ``k`` signaturas más parecidas, contando cómo se dispersan ellas | 9: ``k=3,10,20`` |

**Un detalle importante de SigMaHaKNN.** Busca vecinos en una base de hasta 200 000 ventanas tomadas de la propia referencia. Si la ventana que se puntúa está en la base, uno de los vecinos es ella misma.

**Proposición (cota dentro de la base).** Si la ventana puntuada pertenece a la base, su puntuación en SigMaHaKNN no pasa de ``(k-1)/\sqrt k``.

**En palabras.** Con ``k=3``, una ventana de la base nunca puntúa más de 1.155, por rara que sea, porque ella misma forma parte del grupo con el que se compara. Una ventana de fuera no tiene ese tope. Esa asimetría explica un resultado de la [Sección 5.7](#s5.7). La demostración está en el [Anexo B13](#sB13) y el código de los 25 detectores, en el [Anexo C5](#sC5).
"""

# ╔═╡ 50690d9b-485f-4152-a25f-611b959a734b
md"""
### Comprobación: ceguera exacta y cota, con semanas reales

Se ajustan los detectores de forma con 6 000 semanas de enero y se puntúan 1 000 semanas nuevas, antes y después de cada anomalía de escala. Son ``12\times3=36`` combinaciones. La [Sección 2.2](#s2.2) afirma que ninguna puntuación debe cambiar.
"""

# ╔═╡ fed4762c-00b8-4d89-9f5b-f4ede671dd80
md"""
**Lectura.** Las puntuaciones no cambian hasta la precisión del equipo, y el área bajo la curva ROC es exactamente ½. No es un resultado estadístico: es la invariancia demostrada.

## $(HTML("<a id='s4.4'></a>"))4.4 Protocolo

Los mismos pasos para los 25 detectores:

1. Se elige una referencia de ``N`` ventanas y se fabrican ``M`` alteradas de cada tipo.
2. Cada detector se ajusta **sólo** con la referencia, sin saber qué anomalías vendrán.
3. Puntúa la referencia. El umbral es el valor que supera el 10 % de esas puntuaciones (el cuantil 0.90).
4. Puntúa las alteradas. La fracción que pasa el umbral es la tasa de detección ``\mathrm{DR}``.
5. Para cada par de detectores se calcula ``J`` entre las ventanas alteradas que marcan.

El corazón del cálculo cabe en una función:
"""

# ╔═╡ 5668f5c0-0f62-4d58-9ca0-2ac75fdc99fd
md"""
**Los 13 modos.** Lo que se considera corriente depende de con qué se compare. Por eso todo se repite con 13 referencias: el año completo (`annual`), cada uno de los 11 meses (`monthly`) y la primera semana de cada medidor en cada archivo mensual (`weekly_month`).

**Ejecución completa.** La primera vez, los 13 modos tardan alrededor de una hora en un equipo de 12 hilos y 16 GB de memoria, y las 34 corridas de la [Sección 5.6](#s5.6), unos diez minutos más. Cada modo se guarda en `cache`, así que después se abren en segundos. Para recalcular uno, se borra su archivo. El modo 14, `annual_sin_repetir`, no está en el artículo y se usa en la [Sección 7.1](#s7.1). El código está en el [Anexo C6](#sC6).
"""

# ╔═╡ f49a22c7-12f9-4718-a124-4e5112a68351
md"""
# $(HTML("<a id='s5'></a>"))5. Resultados

Cada apartado empieza con la **pregunta** y lo que **se espera** según la [Sección 2](#s2), y termina con una **lectura**. En las tablas, *Tablas originales* es la cifra recalculada con los archivos del estudio, y *Desde cero*, la que da la réplica en Julia.

## $(HTML("<a id='s5.0'></a>"))5.0 ¿Se parece la réplica a lo publicado?

**Pregunta.** Si otra persona programa todo de nuevo, ¿obtiene las mismas tasas?

Cada punto es una tasa de detección: 25 detectores por 7 anomalías. Si la réplica fuera idéntica, todos caerían en la diagonal.
"""

# ╔═╡ e33a32d9-5ee1-40ba-8c15-b4060994344d
md"""
**Cómo leerla.** La columna *esperada sólo por azar* es la diferencia media que habría entre dos repeticiones del **mismo** código con distintas ventanas alteradas. Sirve de vara para medir la diferencia observada. En los meses, las dos son casi iguales: lo que separa la réplica de lo publicado es el sorteo. En el año, con diez veces más ventanas, el azar pesa menos y asoma la diferencia de método, que es pequeña: 0.004 de media frente a 0.002.
"""

# ╔═╡ 3f8914f7-3ca9-4d71-944e-3bb1fa967350
md"""
## $(HTML("<a id='s5.1'></a>"))5.1 Calibración interna (P1)

**Pregunta.** ¿Son los detectores de forma ciegos a los cambios de escala, como exige la demostración?

**Se espera.** Doce detectores por tres anomalías son 36 tasas. Todas deben valer 0.10, salvo el azar de haber elegido ``M`` ventanas. Ese azar tiene un tamaño conocido, el error estándar ``\sqrt{0.1\cdot0.9/M}`` ([Anexo A2](#sA2)). ``|z|`` dice a cuántos errores estándar quedó la tasa más alejada.
"""

# ╔═╡ dc179801-1aeb-4cb7-9264-7a8fdc5a7775
md"""
**Lectura.** La predicción P1 se cumple. **Un matiz sobre ``|z|``:** los 12 detectores puntúan las mismas ventanas, de modo que las 36 tasas no son independientes, y el máximo de 36 valores suele pasar de 2 aunque todo sea azar. Un ``|z|=3.37`` en una de las ``13\times36`` celdas no contradice el corolario, que además se comprobó de forma exacta en la [Sección 4.3](#s4.3).

## $(HTML("<a id='s5.2'></a>"))5.2 Huella de cada anomalía

**Pregunta.** Antes de detectar, ¿qué cambia cada anomalía en la curva?

**Cómo se mide.** El estudio guardó, para diez medidores residenciales de enero, la semana original y sus siete versiones. En cada una se calculan varios descriptores ([Anexo A12](#sA12)) y se divide el **promedio** de las diez alteradas por el de las diez originales: 1 significa «no cambió». Además, ``\rho_k=\|S^{(k)}(Tw)-S^{(k)}(w)\|/\|S^{(k)}(w)\|`` mide cuánto se movió el nivel ``k`` de la signatura: 0 significa «nada».
"""

# ╔═╡ 6dd72073-2e4c-46fb-9373-ea5f3b7c4efb
md"""
**Cómo leer el mapa.** Cada casilla es una tasa de detección. Blanco es 0.10, el azar. Azul es detectar más que el azar y rojo, menos. La línea vertical separa la magnitud (izquierda) de la forma (derecha). La horizontal separa las anomalías visibles para la forma (arriba) de las de escala (abajo).

- **Abajo a la derecha, todo es blanco:** la forma es ciega a la escala.
- **Abajo a la izquierda, todo es rojo:** la magnitud detecta las derivaciones *menos* que el azar. La [Sección 5.4](#s5.4) explica por qué.
- **Arriba, cada familia tiene su fila azul.**

La figura siguiente resume el mapa con el mejor detector de cada familia.
"""

# ╔═╡ 23722974-c0ee-4b66-9462-580dbb2b79df
md"""
**Lectura.** La forma gana en el tramo congelado. La magnitud gana en el pico y en el desfase, aunque la forma también detecta este último por encima del azar. P4 y P5 se cumplen. El pico engaña a la forma porque, al normalizar, un valor enorme aplasta el resto de la semana y la vuelve parecida a otras semanas reales dominadas por un solo evento.

## $(HTML("<a id='s5.4'></a>"))5.4 Anti-detección de las anomalías de escala

**Pregunta.** ¿Por qué la magnitud detecta las derivaciones *menos* que el azar?

**La idea.** Un detector de magnitud alerta sobre lo raro, y lo raro es sobre todo consumir mucho. Una derivación hace lo contrario: baja el consumo. La semana alterada cae entre las de consumo bajo, que son muchísimas y no llaman la atención.
"""

# ╔═╡ 4fa98323-98e0-4289-a98b-fa41f554f0a3
md"""
**Cómo leerla.** El histograma muestra la energía de las semanas de enero en escala logarítmica: cada unidad es multiplicar por diez. El consumo de la red abarca varios órdenes de magnitud. Una casa mediana a la que se le desvía el 55 % (línea azul) sigue en plena zona normal.

Las cifras de energía del artículo se calcularon sobre 12 000 semanas del panel de enero, sin las semanas de consumo cero. El *recálculo* usa esas mismas semanas. La *réplica* usa las 318 349 de enero, que es otra población; por eso puede apartarse un poco más de la tolerancia.
"""

# ╔═╡ d2e0002b-8cb1-4705-8967-dbd08ba058b0
md"""
### Comparar con el propio historial

**La idea.** Comparada con la red, la casa parece normal. Comparada con **ella misma** el mes anterior, no. Una derivación cambia la energía entre −40 % y −70 %. La figura muestra cuánto cambia habitualmente un medidor de un mes al siguiente.
"""

# ╔═╡ 6257539b-efea-43cd-bcee-5f30cd21bcc0
md"""
**Cómo leerlas.** En cada matriz, el cuadro superior izquierdo es magnitud con magnitud, el inferior derecho es forma con forma, y los otros dos son el cruce. Más oscuro es más coincidencia. Los dos cuadros de la diagonal son oscuros y los del cruce, casi blancos: ése es el foso.

**¿Se ven los bloques sin conocer las familias?** Para no usar la etiqueta, los detectores se tratan como un grafo: cada detector es un nodo y ``J`` es la fuerza de la unión. El **corte de Fiedler** parte el grafo en dos por donde las uniones son más débiles ([Anexo A9](#sA9), con un ejemplo de cuatro nodos). Después se mira si los dos grupos son las familias. Un detector que no emite ninguna alerta para un tipo queda **aislado**, sin ninguna unión: no pertenece a ningún lado y se excluye del conteo.
"""

# ╔═╡ 4a2400a3-23eb-483d-b407-3633142da257
md"""
**¿El cruce es bajo por exclusión o por independencia?** Un ``J`` de 0.08 parece pequeño, pero el azar daría cerca de 0.05. La figura divide cada ``J`` cruzado por su valor bajo independencia.
"""

# ╔═╡ 342f7f07-b2a9-4cb4-a9d8-27e7706cdeb4
md"""
La tabla muestra los cocientes del año. Los rangos de los 13 modos, los bloques, ``J_{\mathrm{ind}}`` y ``\lambda_2`` están en el [Anexo E](#sE).
"""

# ╔═╡ 7397add0-37a9-47c2-9da4-94cc77cf3d49
md"""
**Lectura.** En los tipos visibles el cociente está cerca de 1: las familias alertan casi como si no se conocieran. No se excluyen; simplemente miran cosas distintas. En las anomalías de escala ``J`` es muy pequeño por la cota de Fréchet (P3), y el cociente es mayor que 1: las pocas alertas de magnitud caen con preferencia en semanas que ya eran raras en forma.

## $(HTML("<a id='s5.6'></a>"))5.6 El foso sin inyección: la red tal como es

**Pregunta.** ¿El foso existe en la red real o lo crean las anomalías inventadas?

**Cómo se mide.** Ahora no se altera nada. Se toman 8 000 medidores fijos y se construyen cuatro clases de curva: días (24 horas), semanas (168 horas), meses (28 totales diarios) y años (40 totales semanales). Son 35 corridas: 11 por cada una de las tres primeras escalas, una de años y una con todas las semanas juntas. El *recálculo* parte de las puntuaciones originales. La *réplica* vuelve a sortear los medidores y a ajustar los detectores en 34 de ellas; omite la que junta todas las semanas.
"""

# ╔═╡ 587fab64-c62a-44f3-8a3c-d5cfcc7a9911
md"""
**Lectura.** El foso está en la red real, en las cuatro escalas. A escala diaria las familias son independientes. En las otras coinciden cerca de una vez y media lo que daría el azar.

### Qué clase de semana señala cada familia

En cada corrida se separan tres conjuntos de ventanas:

- **solo magnitud**: al menos 6 detectores de magnitud y ninguno de forma;
- **solo forma**: al menos 6 de forma y ninguno de magnitud;
- **consenso**: al menos 6 de cada familia.

La figura muestra en qué se diferencian del resto. La medida es la *``d`` de Cohen*: cuántas desviaciones típicas separan los promedios ([Anexo A11](#sA11)). Cero es «igual que las demás semanas»; 0.8 ya se considera grande.
"""

# ╔═╡ 61bc20ca-519c-43d6-a480-7882d5ebd92a
md"""
Barras: publicado. Puntos: réplica. Los descriptores son la energía ``E``, el pico, la longitud de la curva ``\omega``, el área de Lévy ``A``, la altura media ``m``, la regularidad ``H``, los cruces de la media y la norma del nivel 4 ([Anexo A12](#sA12)).
"""

# ╔═╡ 65493bc3-f61b-4fef-ad23-3aa473a924be
md"""
**Lectura.** La magnitud señala semanas de consumo y pico altos con forma corriente. La forma señala semanas de consumo corriente que permanecen mucho tiempo cerca de su propio pico. Cada familia responde a lo que conserva su representación. La tabla lo confirma por otra vía: la puntuación de casi todos los detectores de magnitud sigue al pico, y la de los de forma, a la norma de la signatura.

## $(HTML("<a id='s5.7'></a>"))5.7 La ventaja mensual de los vecinos depende del protocolo

**Pregunta.** En los 11 meses, el mejor detector de los 25 es SigMaHaKNN con ``k=3``. ¿Es realmente mejor?

**La sospecha.** Ese detector compara cada ventana con una base de hasta 200 000 ventanas de la propia referencia. En un mes de 300 000, dos tercios de la referencia están en la base; en el año, sólo una de cada diecisiete. Las que están en la base tienen la puntuación topada ([Sección 4.3](#s4.3)). Las alteradas nunca están en ella. La figura lo muestra con semanas reales sin alterar.
"""

# ╔═╡ dbd09328-ed5b-4a9e-b803-71f08b96d152
md"""
**Cómo leerla.** Las dos poblaciones son semanas corrientes, tomadas al azar. Con ``k=3`` las de la base se amontonan contra el tope y las de fuera se extienden a la derecha. Un umbral calculado con muchas ventanas de la base queda demasiado bajo para las de fuera: estas alertan más del 10 % sin tener nada raro. Con ``k=20`` la diferencia es menor.

**Cuánto puede inflar el azar.** Sea ``f=\min(1,200\,000/N)`` la fracción de la referencia que está en la base.

**Proposición.** Sean ``p_{\text{in}}`` y ``p_{\text{out}}`` las tasas de alerta de las ventanas de dentro y de fuera. Si ``p_{\text{in}}\le p_{\text{out}}``, entonces ``0.10\le p_{\text{out}}\le 0.10/(1-f)`` ([Anexo B14](#sB14)).

**Ejemplo.** En el año, ``f=0.057`` y el azar de las ventanas de fuera está entre 0.10 y 0.106: casi no hay sesgo. En un mes con ``f=0.63`` puede llegar a 0.27, sin detectar nada.
"""

# ╔═╡ 018fe4c8-4094-4915-8542-64118bc0a634
md"""
**Lectura.** La tasa de ``k=3`` crece con ``f`` casi en línea recta, la de ``k=20`` mucho menos y la de GMM, que no usa base de vecinos, no sigue a ``f``. En el año, donde el sesgo desaparece, también desaparece la ventaja. El artículo concluye que la superioridad mensual no está establecida. La corrección es calibrar el umbral con ventanas que no estén en la base.

## $(HTML("<a id='s5.8'></a>"))5.8 La derivación vista en el año

**Pregunta.** Si la forma semanal es ciega a una derivación, ¿lo es también la forma **anual**?

**La idea.** No necesariamente. Una derivación que empieza en junio multiplica sólo la segunda mitad del año. Eso ya no es un cambio de escala de toda la curva, sino un escalón, y un escalón es forma.

Se aplica un escalón ``\alpha`` desde la semana ``w_0`` a 3 000 trayectorias reales de 40 totales semanales y se mide el desplazamiento del nivel 4, ``\rho_4``.
"""

# ╔═╡ add08d88-ad76-4be9-81c7-4753127255bf
md"""
**Lectura.** Si el escalón cubre todo el año, ``\rho_4=0``: vuelve a ser un cambio de escala. Si empieza a mitad de camino, la signatura anual se mueve mucho. El artículo mide este desplazamiento, no una tasa de detección.
"""

# ╔═╡ c5142577-629f-40b1-bba9-b2e6c8429594
md"""
# $(HTML("<a id='s6'></a>"))6. Cifras de la discusión

**Unión de dos detectores.** ¿Cuesta más revisar las alertas de dos detectores que las de uno? Suponga que cada uno marca el 5 %. Si no coincidieran nunca, la unión marcaría el 10 %; lo que coincide se cuenta una sola vez. Con un lift ``\ell``, la unión marca ``0.05+0.05-0.05^2\ell``. Para ``\ell`` entre 1.0 y 1.6 resulta entre 0.096 y 0.0975: prácticamente el mismo trabajo que un solo detector al 10 %.

**Tramo congelado.** ¿Cuánta energía deja de facturarse? El tramo dura entre 12 y 48 horas y queda entre el 0 y el 10 % de la media. Si el consumo es uniforme, se pierde como mínimo el 90 % de 12 horas en un mes de 744 (``0.9\cdot12/744``) y como máximo 48 horas en uno de 672 (``48/672``).
"""

# ╔═╡ cc3f4a32-478c-4246-898d-7f1d554b8bcb
md"""
### ¿Ayuda combinar las dos familias?

El artículo aclara que no midió cuánto detecta la unión. La réplica guardó esos conjuntos, así que puede medirse. Un detector solo marca el 10 %. En un par, cada uno marca el 5 % y se alerta si alguno lo hace. La columna *Alertas* es el gasto real: dos detectores de la misma familia se repiten y gastan menos que dos de familias distintas. El par se elige por su media en estas mismas anomalías, de modo que las cifras son un límite optimista.
"""

# ╔═╡ 9c761434-820a-4b34-8713-a91ef68c8c1a
md"""
**Lectura.** Entre los pares, el de familias distintas es el que más detecta (0.206 de media), en parte porque también gasta más. Pero un solo GMM con todo el presupuesto llega a 0.226. Combinar no aumenta la media: reparte mejor la cobertura. Frente a GMM solo, la unión gana en el tramo congelado (0.257 frente a 0.220) y pierde en el desfase horario (0.176 frente a 0.278). Conviene cuando no se sabe qué falla se busca.
"""

# ╔═╡ 094db7a7-91c0-4cc7-889e-401c2ca4ec26
md"""
# $(HTML("<a id='s7'></a>"))7. Observaciones de coherencia

La réplica obliga a revisar cada paso. Aquí está lo que apareció, con su efecto medido. Algunas cifras ya se corrigieron en el artículo; las demás son sugerencias de redacción.

## $(HTML("<a id='s7.1'></a>"))7.1 Semanas repetidas entre archivos mensuales

**Qué ocurre.** Los archivos de un mes contienen filas del mes anterior. Una semana de septiembre puede salir del archivo de septiembre y otra vez del de octubre. Dentro de un mes no hay repeticiones; aparecen al juntar los meses. Se cuentan las parejas (medidor, lunes) distintas.
"""

# ╔═╡ 6dd11cb2-f8ad-4f6f-b756-b3f415473e1c
md"""
**¿Cambia las conclusiones?** Sólo puede afectar al modo anual, el único que junta los archivos. Se repite ese modo contando cada semana una sola vez y se compara con la réplica anual completa.
"""

# ╔═╡ b17c027e-4545-48b6-b9b4-ad06bf202115
md"""
Otras cifras de la tabla de verificación del artículo (151 combinaciones, 0.85 y 0.84, +0.10 a +0.13, 312 veces) provienen de experimentos cuyo código tampoco está. Aquí se repite **el mismo enunciado con un experimento propio**: se confirma el fenómeno, no el valor exacto.
"""

# ╔═╡ ec621e4d-67a7-48f1-a3ca-3ffcfa87c7a3
md"""
# $(HTML("<a id='s8'></a>"))8. Marcador final

**Qué se pregunta.** De todas las cifras contrastadas, ¿cuántas coinciden y por qué vía?
"""

# ╔═╡ 99f00891-adfa-4f5f-bd53-13cc947adb37
md"""
**Lo que difiere.** La tabla muestra cada cifra que quedó fuera de su tolerancia, con lo que dio cada vía.
"""

# ╔═╡ 5b979173-7137-4007-8f54-6745898de1b3
md"""
**Cómo interpretarlo.** Ninguna cifra recalculada con los archivos del estudio difiere. Las diferencias aparecen al repetir el experimento, y tienen explicación:

- **DTW con ruido alto.** No es un error de la réplica: «misma exactitud» sólo vale con poco ruido ([Sección 2.3](#s2.3)).
- **Energía de enero (dos filas).** El artículo usó 12 000 semanas sin consumo cero y la réplica, las 318 349 del mes. Son poblaciones distintas.
- **SuddenDrop, bloque magnitud–magnitud.** Los detectores de magnitud marcan sólo el 0.2 % de las ventanas. Un Jaccard entre conjuntos tan pequeños cambia mucho con el sorteo.
- **Modularidad mínima.** El 0.146 publicado es un caso aislado: SuddenDrop en marzo, donde 8 de los 13 detectores de magnitud no dieron ninguna alerta. Sin esa matriz, el mínimo publicado es 0.232 y el de la réplica, 0.235.
- **Unión al 5 % + 5 %.** El artículo la estima en 0.096–0.098 con el lift medido al 10 %. Al subir el umbral, las dos familias coinciden algo más y la unión medida es menor. La conclusión se mantiene: el gasto no supera el de un detector al 10 %.

La lista completa está en el [Anexo E](#sE).
"""

# ╔═╡ c8a5323d-7827-4b7a-9271-0e9014068fe2
md"""
# $(HTML("<a id='sA'></a>"))Anexo A. Conceptos previos

Cada apartado explica un concepto con un ejemplo y dice dónde se usa. No hace falta leerlos en orden.

## $(HTML("<a id='sA1'></a>"))A1. Cuantil y umbral

El **cuantil 0.90** de una lista es el valor que deja por debajo al 90 % de sus elementos. En la lista 1, 2, …, 10 está entre 9 y 10. Si se alerta cuando la puntuación pasa el cuantil 0.90, se alerta exactamente sobre el 10 % más alto. *Se usa* para fijar el umbral ``\tau`` de los 25 detectores: así todos gastan lo mismo y pueden compararse. La **mediana** es el cuantil 0.50 y el **rango intercuartílico**, la distancia entre los cuantiles 0.25 y 0.75.

## $(HTML("<a id='sA2'></a>"))A2. Error estándar y ``z``

Una tasa medida con ``M`` casos no sale exacta: varía de un sorteo a otro. Si la tasa verdadera es ``p``, su variación típica es el **error estándar** ``\sqrt{p(1-p)/M}``. Con ``p=0.10`` y ``M=2\,273`` (enero) es 0.0063: medir 0.106 no significa nada, medir 0.13 sí. El número ``z`` dice a cuántos errores estándar está lo observado de lo esperado. Un solo ``|z|>3`` es raro (3 de cada 1 000 veces); entre cientos de intentos, no. *Se usa* en la [Sección 5.1](#s5.1).

Como la ``M`` aparece dentro de una raíz, para reducir el error a la mitad hacen falta cuatro veces más casos.

## $(HTML("<a id='sA3'></a>"))A3. Área bajo la curva ROC

Es la probabilidad de que un caso anómalo reciba más puntuación que uno normal, contando los empates como media. Vale 1 si la separación es perfecta y ½ si no se distinguen. No depende de ningún umbral. **Ejemplo:** anómalos con puntuaciones 3 y 5; normales con 1 y 4. De las cuatro parejas, el anómalo gana en tres (3 a 1, 5 a 1 y 5 a 4), y el área es 0.75.
"""

# ╔═╡ 971cb8e0-7f8c-46a6-ae25-7c47113737ab
md"""
## $(HTML("<a id='sA4'></a>"))A4. Integral iterada

Una integral suma muchas contribuciones pequeñas. Una **integral iterada** suma productos de contribuciones tomadas **en orden**. ``S^{tx}`` recorre todas las parejas de instantes ``u_1<u_2`` y suma (avance en ``t`` en el instante ``u_1``) × (avance en ``x`` en el instante ``u_2``). Con pasos discretos:


```math
S^{tx}\approx\sum_{i<j}\Delta t_i\,\Delta x_j+\tfrac12\sum_i\Delta t_i\,\Delta x_i.
```


El segundo sumando reparte por igual lo que ocurre dentro de un mismo paso. **Ejemplo:** pasos ``\Delta t=(1,0)`` y ``\Delta x=(0,1)`` dan ``S^{tx}=1\cdot1=1`` y ``S^{xt}=0``: primero avanzó el tiempo y después subió la curva. Las **letras** de ``S^{xtt}`` indican qué canal avanza en cada posición.

## $(HTML("<a id='sA5'></a>"))A5. Producto tensorial ``\otimes``

Es la lista de todos los productos de un elemento de la primera lista por uno de la segunda, conservando el orden. ``(2,3)\otimes(5,7)=(10,14,15,21)``, mientras que ``(5,7)\otimes(2,3)=(10,15,14,21)``. No son iguales: el orden importa, y por eso la signatura distingue qué ocurrió antes. ``e^{\otimes k}`` es ``e\otimes\cdots\otimes e``, ``k`` veces.

## $(HTML("<a id='sA6'></a>"))A6. Cópula

Dos detectores miden en escalas distintas: uno da puntuaciones de 0 a 1 y otro, de 0 a 1 000. Para compararlos se reemplaza cada puntuación por su **posición** entre 0 y 1 (0.9 significa «mayor que el 90 %»). La **cópula** ``C(u,v)`` es la probabilidad de que la posición en el primero no pase de ``u`` y la del segundo no pase de ``v``. Describe sólo la relación entre ambos. Si son independientes, ``C(u,v)=uv``; si ordenan igual, ``C(u,v)=\min(u,v)``. El **teorema de Sklar** dice que siempre puede separarse así. **Ejemplo:** con ``p_A=p_B=0.10`` e independencia, ``\pi=0.10+0.10-1+0.9\cdot0.9=0.01``: coinciden en 1 de cada 100 ventanas.

La **correlación de Spearman** también usa posiciones: es la correlación habitual calculada entre ellas. Vale 1 si las dos listas ordenan igual, −1 si ordenan al revés y 0 si no hay relación monótona. *Se usa* en la [Sección 5.6](#s5.6).

## $(HTML("<a id='sA7'></a>"))A7. Información de Fisher

Mide cuánto cambia la distribución de los datos cuando un parámetro se mueve un poco. Si es grande, bastan pocos datos para notar el cambio. Si es cero, alrededor de ese valor los datos casi no cambian y el parámetro es muy difícil de estimar. **Diferenciable en media cuadrática** significa que la raíz de la densidad varía suavemente con el parámetro; lo cumplen los modelos habituales. *Se usa* en la [Sección 2.3](#s2.3).

## $(HTML("<a id='sA8'></a>"))A8. Bootstrap

Para saber cuánto variaría un resultado con otros datos, se simulan «otros datos» sorteando con reemplazo los que se tienen, y se repite el cálculo muchas veces. La dispersión de esos resultados estima el error. Si las ventanas vecinas se parecen, sortearlas una a una rompe ese parecido y el error sale demasiado pequeño. El **bootstrap de bloques** sortea tramos seguidos y lo conserva. **Mezcla** (``\beta``-mezcla) es la condición de que ventanas muy alejadas en el tiempo sean casi independientes. *Se usa* en la [Sección 2.4](#s2.4).

## $(HTML("<a id='sA9'></a>"))A9. Grafo, corte de Fiedler y modularidad

Un **grafo** son puntos unidos por líneas; aquí los puntos son detectores y el grosor de cada línea es su Jaccard. El **laplaciano** es una matriz construida con esos grosores. Su segundo vector propio, el de **Fiedler**, asigna un número a cada punto de manera que los que están muy unidos reciben números parecidos. Separar los positivos de los negativos parte el grafo por donde las uniones son más débiles. El segundo valor propio, ``\lambda_2``, mide qué tan conectados están los dos lados: 0 significa «separados del todo».

La **modularidad** ``Q`` compara las uniones dentro de cada grupo con las que habría si se repartieran al azar: 0 es «sin grupos» y a partir de 0.3 suele hablarse de grupos claros.

**Ejemplo con cuatro detectores.** Dos parejas muy unidas (0.6 y 0.5) y uniones cruzadas débiles (0.05).
"""

# ╔═╡ 6c51e4f6-33c9-4996-b316-5e14664b3c1d
md"""
Los detectores 1 y 2 reciben valores positivos y los 3 y 4, negativos: el corte encuentra las dos parejas sin que nadie se las diga.

## $(HTML("<a id='sA10'></a>"))A10. Componentes principales y distancia de Mahalanobis

Las **componentes principales** (PCA) son las direcciones en que más varían los datos. Describir una semana por sus 10 primeras componentes es decir cuánto tiene de cada uno de los 10 patrones más comunes. La **distancia de Mahalanobis** mide lo lejos que está un punto del centro teniendo en cuenta que los datos no se dispersan igual en todas las direcciones. **Ejemplo:** en una nube alargada en horizontal, estar a 3 unidades a la derecha es corriente y estar a 3 unidades hacia arriba es muy raro. La distancia corriente no distingue los dos casos; la de Mahalanobis sí.

El **núcleo** (kernel) de KDE y SigKernel es una función que mide parecido: vale mucho entre puntos cercanos y casi nada entre puntos lejanos.

## $(HTML("<a id='sA11'></a>"))A11. ``d`` de Cohen

Es la diferencia entre dos promedios dividida por la desviación típica común. No depende de las unidades, así que permite comparar energía con curvatura. Con ``d=0.2`` los grupos casi se superponen; con ``d=0.8`` la diferencia se nota a simple vista; con ``d=2`` apenas se mezclan. *Se usa* en la [Sección 5.6](#s5.6).

## $(HTML("<a id='sA12'></a>"))A12. Descriptores de una ventana

| Descriptor | Qué mide |
|:--|:--|
| ``E`` | energía: suma de las lecturas |
| pico | lectura máxima |
| ``\omega`` | longitud de la curva normalizada: crece si sube y baja mucho |
| ``A`` | área de Lévy ([Sección 2.2](#s2.2)) |
| ``m`` | altura media de la curva normalizada |
| ``H`` | exponente de Hölder: qué tan suave es la curva. Cerca de 1, suave; cerca de 0, muy irregular. Es la pendiente con que crece ``\lvert\tilde x(t+r)-\tilde x(t)\rvert`` al aumentar ``r``, en escala logarítmica |
| cruces | cuántas veces cruza su propia media |
| ‖S1‖ … ‖S4‖ | tamaño de cada nivel de la signatura (raíz de la suma de cuadrados) |

En la [Sección 5.2](#s5.2), ``\omega``, ``A``, ``E`` y los demás se dan como cociente entre la semana alterada y la original.
"""

# ╔═╡ 939f9b17-e955-4f90-b854-2c38766cd826
md"""
# $(HTML("<a id='sB'></a>"))Anexo B. Demostraciones completas

Las demostraciones de una o dos líneas están en el texto principal. Aquí están las demás, con las hipótesis y todos los pasos. El símbolo ``\blacksquare`` marca el final.

## $(HTML("<a id='sB1'></a>"))B1. Ceguera en ley (de la Sección 2.1)

**Enunciado.** Si ``T(W)`` tiene la misma distribución que ``W``, el área bajo la curva ROC de cualquier puntuación ``s`` es ½.

**Hipótesis.** La ventana alterada ``T(W)`` y la normal ``W'`` se toman de forma independiente.

**Paso 1.** ``s(T(W))`` y ``s(W')`` son independientes y tienen la misma distribución. Intercambiarlas no cambia nada, luego ``\Pr(s(T(W))>s(W'))=\Pr(s(T(W))<s(W'))``.

**Paso 2.** Sea ``e`` la probabilidad de empate. Las tres probabilidades suman 1, de modo que cada una de las dos anteriores vale ``\tfrac{1-e}2``.

**Paso 3.** El área cuenta las victorias más la mitad de los empates: ``\tfrac{1-e}{2}+\tfrac e2=\tfrac12``. ``\blacksquare``

## $(HTML("<a id='sB2'></a>"))B2. Identidad de Chen (de la Sección 2.2)

**Enunciado.** Si ``X`` se parte en ``Y`` seguido de ``Z``, entonces ``S^{(k)}(X)=\sum_{j=0}^kS^{(j)}(Y)\otimes S^{(k-j)}(Z)``. Para un tramo recto de incremento ``e``, ``S^{(k)}=e^{\otimes k}/k!``.

**Paso 1. Partir el dominio.** Sea ``c`` el instante del corte. En la integral de nivel ``k`` los tiempos están ordenados, ``u_1<\cdots<u_k``. Exactamente ``j`` de ellos caen antes de ``c``, con ``j`` entre 0 y ``k``, y son los ``j`` primeros. El dominio queda partido en ``k+1`` piezas que no se superponen (salvo conjuntos de medida nula).

**Paso 2. Separar cada pieza.** En la pieza ``j``, los ``j`` primeros tiempos recorren ``Y`` en orden y los otros ``k-j`` recorren ``Z`` en orden. No hay ninguna condición entre los dos grupos, porque los de ``Y`` siempre son anteriores. La integral de un producto sin condiciones cruzadas es el producto de las integrales: ``S^{(j)}(Y)\otimes S^{(k-j)}(Z)``.

**Paso 3. Sumar** sobre ``j`` da el enunciado.

**Paso 4. Tramo recto.** Si ``X_u=ue``, entonces ``\mathrm dX_u=e\,\mathrm du`` y ``S^{(k)}=e^{\otimes k}\int_{0<u_1<\cdots<u_k<1}\mathrm du_1\cdots\mathrm du_k``. El cubo de lado 1 se reparte en ``k!`` regiones iguales, una por cada orden posible de los tiempos. La integral es el volumen de una de ellas, ``1/k!``. ``\blacksquare``

## $(HTML("<a id='sB3'></a>"))B3. Lectura física de los niveles 1 y 2 (de la Sección 2.2)

**Hipótesis.** ``\tilde x`` es continua y lineal a trozos, como la que une las lecturas horarias.

**Nivel 1.** ``S^t`` y ``S^x`` son los incrementos de cada canal: ``1-0`` y ``\tilde x(1)-\tilde x(0)``.

**``S^{xt}``.** Primero avanza ``x`` y después ``t``:

```math
S^{xt}=\int_0^1\Big(\int_0^u\mathrm d\tilde x_v\Big)\mathrm du=\int_0^1(\tilde x_u-\tilde x_0)\,\mathrm du=m-\tilde x_0.
```


**``S^{tx}``.** Primero avanza ``t`` y después ``x``. Se integra por partes:

```math
S^{tx}=\int_0^1u\,\mathrm d\tilde x_u=\big[u\,\tilde x_u\big]_0^1-\int_0^1\tilde x_u\,\mathrm du=\tilde x_1-m.
```


**Suma y área.** ``S^{tx}+S^{xt}=\tilde x_1-\tilde x_0=S^tS^x``. Restando, ``A=\tfrac12(S^{tx}-S^{xt})=\tfrac12(\tilde x_0+\tilde x_1)-m``. ``\blacksquare``

## $(HTML("<a id='sB4'></a>"))B4. La signatura determina la curva (de la Sección 2.2)

**Enunciado.** Dos ventanas normalizadas no constantes con la misma signatura completa son iguales.

**Paso 1. Elegir los términos útiles.** Se usan sólo los formados por una ``x`` seguida de ``k`` letras ``t``, con ``k\ge1``. Fijado el instante ``v`` en que avanza ``x``, los ``k`` tiempos posteriores están ordenados dentro de ``[v,1]`` y aportan el volumen ``(1-v)^k/k!`` (como en el paso 4 del [Anexo B2](#sB2)):

```math
S^{x\,t\cdots t}=\int_0^1\frac{(1-v)^{k}}{k!}\,\mathrm d\tilde x_v.
```


**Paso 2. Integrar por partes.** El término de borde es nulo: en ``v=1`` se anula ``(1-v)^k`` y en ``v=0`` se anula ``\tilde x_v-\tilde x_0``. Queda

```math
S^{x\,t\cdots t}=\int_0^1(\tilde x_v-\tilde x_0)\frac{(1-v)^{k-1}}{(k-1)!}\,\mathrm dv.
```


**Paso 3. Reunir los momentos.** Con ``y=\tilde x-\tilde x_0``, la signatura contiene todos los números ``\int_0^1y_v(1-v)^j\,\mathrm dv``, ``j=0,1,2,\dots``

**Paso 4. Los momentos bastan.** Si dos ventanas tienen los mismos, la diferencia ``\delta`` de sus ``y`` cumple ``\int\delta\,p=0`` para todo polinomio ``p``. Por el teorema de Weierstrass hay polinomios ``p_n`` que se acercan uniformemente a ``\delta``, que es continua. Entonces ``\int\delta^2=\lim\int\delta\,p_n=0``, y ``\delta=0``.

**Paso 5. Recuperar la altura inicial.** Se conoce ``y``, pero falta ``\tilde x_0``. Como el mínimo de ``\tilde x`` es 0, ``\tilde x_0=-\min y``. ``\blacksquare``

**Qué queda al truncar.** Hasta el nivel ``n`` sólo están los momentos con ``j\le n-2``, además de términos no lineales. Con ``n=4`` son tres momentos.

## $(HTML("<a id='sB5'></a>"))B5. El orden aparece en el nivel 3 (de la Sección 2.2)

**Hipótesis.** ``\tilde x(0)=\tilde x(1)`` e ``y(u)=\tilde x(1-u)``.

**Nivel 1.** ``S^t=1`` y ``S^x=0`` para los dos.

**Nivel 2.** ``S^{tt}=\tfrac12`` y ``S^{xx}=\tfrac12(S^x)^2=0``. Por el [Anexo B3](#sB3), ``S^{tx}`` y ``S^{xt}`` sólo dependen de los extremos y de ``m``, que no cambian al invertir.

**Nivel 3.** La fórmula del paso 2 del [Anexo B4](#sB4) con ``k=2`` da ``S^{xtt}(\tilde x)=\int(\tilde x_v-\tilde x_0)(1-v)\,\mathrm dv``. Para ``y``, el cambio de variable ``v=1-u`` da ``S^{xtt}(y)=\int(\tilde x_v-\tilde x_0)\,v\,\mathrm dv``. Se restan:

```math
S^{xtt}(\tilde x)-S^{xtt}(y)=\int_0^1(\tilde x_v-\tilde x_0)(1-2v)\,\mathrm dv.\qquad\blacksquare
```


**Caso límite.** El factor ``1-2v`` es positivo en la primera mitad y negativo en la segunda. La integral se anula si las dos mitades se compensan, por ejemplo en un día simétrico respecto al centro. Por eso el enunciado dice «salvo que».

## $(HTML("<a id='sB6'></a>"))B6. Teorema de paridad (de la Sección 2.3)

**Primera parte: misma ley con ``a`` y con ``-a``.** Para todo conjunto medible ``B``,

```math
P_a(\varphi(W)\in B)=P_a(\varphi(gW)\in B)=P_{-a}(\varphi(W)\in B).
```

La primera igualdad usa que ``\varphi`` es par. La segunda, que invertir convierte ``P_a`` en ``P_{-a}``.

**Segunda parte: información nula en cero.** Sea ``p_a`` la densidad de ``\varphi(W)``.

1. Por la primera parte, ``\sqrt{p_a}=\sqrt{p_{-a}}``.
2. La diferenciabilidad en media cuadrática del modelo se hereda a cualquier función de los datos (Le Cam y Yang, 1988). Existe, pues, ``h`` con ``\sqrt{p_a}=\sqrt{p_0}+a\,h+o(a)`` en ``L^2``.
3. Se cambia ``a`` por ``-a``: ``\sqrt{p_{-a}}=\sqrt{p_0}-a\,h+o(a)``. Como los lados izquierdos son iguales, ``h=-h``, luego ``h=0``.
4. La información de Fisher es ``4\|h\|^2=0``. ``\blacksquare``

**Por qué el experimento cumple las hipótesis.** El término de giro no cambia la distribución de equilibrio ``e^{-U}``, porque

```math
\operatorname{div}(R\nabla U\,e^{-U})=e^{-U}(\operatorname{div}R\nabla U-R\nabla U\cdot\nabla U)=0.
```

El primer sumando es cero porque las derivadas cruzadas de ``U`` son iguales, y el segundo, porque ``R\nabla U`` es perpendicular a ``\nabla U``. En equilibrio, invertir el tiempo cambia ``a`` por ``-a``.

## $(HTML("<a id='sB7'></a>"))B7. Qué tan pronto se detecta un giro (de la Sección 2.3)

**Rasgo impar.** Su promedio ``\mu(a)`` cumple ``\mu(-a)=-\mu(a)``. Si es derivable, cerca de cero vale ``ca+o(a)``; se supone ``c\ne0``. Por el teorema central del límite, el ruido del promedio es de orden ``T^{-1/2}``. La señal supera un múltiplo fijo del ruido cuando ``ca\asymp T^{-1/2}``, es decir, ``a\asymp T^{-1/2}``.

**Rasgo par.** Su promedio cumple ``\mu(-a)=\mu(a)`` y su primera derivada en cero es nula. El cambio es de orden ``a^2``. Se necesita ``a^2\asymp T^{-1/2}``, es decir, ``a\asymp T^{-1/4}``. ``\blacksquare``

## $(HTML("<a id='sB8'></a>"))B8. Límite del Jaccard (de la Sección 2.4)

**Paso 1. Los umbrales convergen.** Por el teorema ergódico, la proporción de ventanas con puntuación menor que ``x`` converge a su probabilidad, para cada ``x``. Como los cuantiles son únicos, los umbrales empíricos convergen a ``q_A`` y ``q_B``.

**Paso 2. La co-alerta converge.** Sea ``\varepsilon>0``. A partir de cierto ``N`` los umbrales empíricos están a menos de ``\varepsilon`` de los verdaderos. La fracción que marcan los dos queda entre las frecuencias de ``\{s_A>q_A+\varepsilon,\ s_B>q_B+\varepsilon\}`` y ``\{s_A>q_A-\varepsilon,\ s_B>q_B-\varepsilon\}``, que convergen a sus probabilidades. Al hacer ``\varepsilon\to0``, por continuidad, las dos tienden a ``\pi=\Pr(s_A>q_A,s_B>q_B)``.

**Paso 3. Escribir ``\pi`` con la cópula.** Por inclusión–exclusión, ``\pi=1-(1-p_A)-(1-p_B)+\Pr(s_A\le q_A,s_B\le q_B)``. El último término es ``C(1-p_A,1-p_B)`` por el teorema de Sklar ([Anexo A6](#sA6)).

**Paso 4. La unión.** Los que marca al menos uno son ``p_A+p_B-\pi``. El cociente da el enunciado. ``\blacksquare``

## $(HTML("<a id='sB9'></a>"))B9. Velocidad y bootstrap (de la Sección 2.4)

Esta demostración se apoya en tres resultados publicados; aquí se muestra cómo se encadenan.

**Paso 1.** ``J=h(\pi)`` con ``h(\pi)=\pi/(p_A+p_B-\pi)``, que es derivable porque ``p_A+p_B-\pi\ge\max(p_A,p_B)>0``.

**Paso 2.** Bajo las hipótesis, el error de la cópula empírica multiplicado por ``\sqrt N``, ``\sqrt N(C_N-C)``, converge a un proceso gaussiano (Segers, 2012; Bücher y Volgushev, 2013, para datos dependientes). Entonces ``\sqrt N(\pi_N-\pi)`` es asintóticamente normal.

**Paso 3.** El método delta (cerca de un punto, una función derivable es casi una recta) traslada la normalidad a ``J_N``, con la desviación multiplicada por ``h'(\pi)``.

**Paso 4.** El bootstrap de bloques es consistente para medias de datos dependientes (Künsch, 1989) y pasa a ``J_N`` por el mismo método delta. ``\blacksquare``

## $(HTML("<a id='sB10'></a>"))B10. Cotas de Fréchet (de la Sección 2.4)

**Paso 1. Cotas de la co-alerta.** Lo que marcan los dos no puede ser más que lo que marca cada uno: ``\pi_k\le\min(a,b)``. Además ``\Pr(A\cup B)=a+b-\pi_k\le1``, luego ``\pi_k\ge a+b-1``. Como tampoco es negativa, ``(a+b-1)^+\le\pi_k\le\min(a,b)``.

**Paso 2. ``J`` crece con ``\pi``.** La derivada de ``\pi/(a+b-\pi)`` es ``(a+b)/(a+b-\pi)^2>0``. Basta evaluar en los extremos.

**Paso 3. Extremo superior.** ``\min/(a+b-\min)=\min/\max``, porque ``a+b=\min+\max``.

**Paso 4. Extremo inferior.** Vale 0 si ``a+b\le1`` y ``(a+b-1)/1`` si ``a+b>1``. Las dos expresiones se resumen en ``(a+b-1)^+/\min(1,a+b)``. ``\blacksquare``

## $(HTML("<a id='sB11'></a>"))B11. La distancia de Jaccard cumple la desigualdad triangular (de la Sección 2.5)

**Notación.** ``\rho(A,B)=|A\triangle B|`` es el número de elementos que están en uno solo de los dos conjuntos. Cumple la desigualdad triangular, porque lo que separa a ``A`` de ``C`` separa a ``A`` de ``B`` o a ``B`` de ``C``.

**Paso 1. Reescribir la distancia.** Como ``|A|+|B|+|A\triangle B|=2|A\cup B|``,

```math
d(A,B)=\frac{|A\triangle B|}{|A\cup B|}=\frac{2\rho(A,B)}{|A|+|B|+\rho(A,B)}.
```


**Paso 2. Acotar.** Sean ``p=\rho(A,B)``, ``q=\rho(B,C)`` y ``r=\rho(A,C)\le p+q``. La función ``t\mapsto t/(c+t)`` es creciente, luego

```math
\frac{r}{|A|+|C|+r}\le\frac{p+q}{|A|+|C|+p+q}=\frac{p}{|A|+|C|+p+q}+\frac{q}{|A|+|C|+p+q}.
```


**Paso 3. Cambiar los denominadores.** ``|C|+q\ge|B|``, porque para pasar de ``C`` a ``B`` se añaden a lo sumo ``q`` elementos. Entonces ``|A|+|C|+p+q\ge|A|+|B|+p``. Del mismo modo, ``|A|+p\ge|B|`` y ``|A|+|C|+p+q\ge|B|+|C|+q``. Al reducir los denominadores, las fracciones aumentan:

```math
\frac{r}{|A|+|C|+r}\le\frac{p}{|A|+|B|+p}+\frac{q}{|B|+|C|+q}.
```


**Paso 4.** Se multiplica por 2: ``d(A,C)\le d(A,B)+d(B,C)``. Si algún par de conjuntos es vacío, su distancia se define como 0 y la desigualdad se comprueba directamente. ``\blacksquare``

## $(HTML("<a id='sB12'></a>"))B12. Estabilidad del agrupamiento (de la Sección 2.5)

**Paso 1.** Sea una cadena cualquiera entre ``i`` y ``j``. Cada eslabón cambia a lo sumo en ``\varepsilon`` al pasar de ``D`` a ``E``; el mayor de ellos, también.

**Paso 2.** Tome la mejor cadena según ``D``, cuyo mayor eslabón es ``u_D``. Según ``E``, esa misma cadena tiene un mayor eslabón de a lo sumo ``u_D+\varepsilon``, luego ``u_E\le u_D+\varepsilon``.

**Paso 3.** Intercambiando los papeles, ``u_D\le u_E+\varepsilon``. ``\blacksquare``

## $(HTML("<a id='sB13'></a>"))B13. Tope de la puntuación dentro de la base (de la Sección 4.3)

**Enunciado.** Si la ventana está en la base, su puntuación en SigMaHaKNN no pasa de ``(k-1)/\sqrt k``.

**Paso 1.** La ventana es su propio vecino, a distancia cero. Sea ``V`` la matriz cuyas ``k`` columnas son los vecinos menos su promedio, y ``v_1`` la columna de la propia ventana.

**Paso 2.** La puntuación al cuadrado es una distancia de Mahalanobis. Quitar el término ``\lambda I``, que es positivo, sólo puede aumentarla:

```math
s^2=v_1^\top\Big(\tfrac{VV^\top}{k-1}+\lambda I\Big)^{-1}v_1\le(k-1)\,v_1^\top(VV^\top)^+v_1=(k-1)\,h_{11},\qquad h=V^\top(VV^\top)^+V.
```


**Paso 3.** ``h`` es una proyección ortogonal en ``\mathbb R^k``. Como las columnas de ``V`` suman cero, ``h\mathbf 1=0``, y ``h+\tfrac1k\mathbf 1\mathbf 1^\top`` también es una proyección ortogonal.

**Paso 4.** La diagonal de una proyección no pasa de 1. Entonces ``h_{11}+\tfrac1k\le1`` y ``s^2\le(k-1)\big(1-\tfrac1k\big)=(k-1)^2/k``. ``\blacksquare``

**Valores.** ``k=3``: 1.155. ``k=10``: 2.846. ``k=20``: 4.249.

## $(HTML("<a id='sB14'></a>"))B14. Cuánto puede inflarse el azar (de la Sección 5.7)

**Paso 1.** El umbral se elige para que la referencia completa dé 0.10. Una fracción ``f`` está dentro de la base y el resto, fuera: ``f\,p_{\text{in}}+(1-f)\,p_{\text{out}}=0.10``.

**Paso 2. Cota superior.** Como ``p_{\text{in}}\ge0``, ``(1-f)\,p_{\text{out}}\le0.10``.

**Paso 3. Cota inferior.** El promedio ponderado de dos números es 0.10. El mayor de ellos, que por hipótesis es ``p_{\text{out}}``, no puede ser menor que 0.10. ``\blacksquare``

**Caso límite.** Si ``f=1`` no hay ventanas de fuera en la referencia y la cota superior deja de existir: el umbral no dice nada sobre ellas.
"""

# ╔═╡ 64bcfca8-b54e-4e9b-9f40-d0675e07ce5b
md"""
# $(HTML("<a id='sC'></a>"))Anexo C. Código largo

Está a la vista para poder auditarlo. Pluto permite definir una función al final y usarla al principio: el orden de las celdas no afecta al cálculo.

## $(HTML("<a id='sC1'></a>"))C1. Tablas de comprobación
"""

# ╔═╡ 803a0831-adcb-4adc-8fed-631618041a6a
begin
	function verifica(via, que, articulo, valor; tol=0.0)
		a = parse(Float64, replace(articulo, " " => "", "−" => "-"))
		dec = occursin('.', articulo) ? length(split(articulo, '.')[2]) : 0
		d = abs(valor - a)
		estado = d <= 0.5 * 10.0^-dec + 1e-9 ? "exacto" : d <= max(tol, 10.0^-dec) + 1e-9 ? "cercano" : "difiere"
		(; via, que, articulo, aqui=dec == 0 && isinteger(valor) ? string(Int(valor)) : string(round(valor; digits=dec + 1)), tol, estado)
	end
	cumple(via, que, articulo, aqui, si::Bool) = (; via, que, articulo, aqui=string(aqui), tol=0.0, estado=si ? "se cumple" : "difiere")
	sin_material(que, articulo, razon) = (; via="—", que, articulo, aqui=razon, tol=0.0, estado="sin material")
end;

# ╔═╡ ecc374d6-2af9-49b6-ad10-c805ec2477c3
begin
	const COLOR = Dict("exacto" => "#1b7f4d", "cercano" => "#1f5fa8", "se cumple" => "#4a6a2a", "difiere" => "#b3261e", "sin material" => "#6b6b6b")
	"Tabla HTML sencilla: cabecera y filas."
	tabla(cab, filas) = HTML("<table style='font-size:$(length(cab) > 10 ? 0.7 : 0.86)em;margin:0'><tr>" * join("<th>$c</th>" for c in cab) * "</tr>" *
		join("<tr>" * join("<td$(length(cab) > 10 ? " style='padding:1px 3px'" : "")>$x</td>" for x in f) * "</tr>" for f in filas) * "</table>")
	marca(e) = "<b style='color:white;background:$(COLOR[e]);padding:1px 7px;border-radius:9px;white-space:nowrap'>$e</b>"
	marcacorta(v) = "$(v.aqui) <span style='color:$(COLOR[v.estado]);white-space:nowrap'>$(v.estado == "difiere" ? "✗" : v.estado == "cercano" ? "≈" : v.estado == "sin material" ? "" : "✓") $(v.estado)</span>"
	const VIA = ("exacta" => "Valor exacto", "simulación" => "Simulación", "dato" => "Conteo directo", "recálculo" => "Tablas originales", "réplica" => "Desde cero", "—" => "Motivo")
	"Una fila por cifra del artículo y una columna por cada vía con la que se contrastó."
	function marcador(V)
		col = [k for (k, _) in VIA if any(v -> v.via == k, V)]; de(q, k) = join((marcacorta(v) for v in V if v.via == k && (v.que, v.articulo) == q), "<br>")
		con = any(v -> v.tol > 0, V); tol(q) = (t = maximum(v.tol for v in V if (v.que, v.articulo) == q); t == 0 ? "" : "±$(r3(t))")
		tabla(vcat("Qué se comprueba", "Artículo", [Dict(VIA)[k] for k in col], con ? ["Tol."] : String[]), [vcat(q..., [de(q, k) for k in col], con ? [tol(q)] : String[]) for q in unique((v.que, v.articulo) for v in V)])
	end
	"Sólo el recuento por vía y estado."
	resumen(V) = (es = [e for e in ("exacto", "cercano", "se cumple", "difiere") if any(v -> v.estado == e, V)]; tabla(vcat("Vía", marca.(es)...), [vcat(n, [count(v -> v.via == k && v.estado == e, V) for e in es]) for (k, n) in VIA if any(v -> v.via == k, V)]))
	r3(x) = round(x; digits=3)
	const MAG, FOR = "#1f3b73", "#e07b00"        # azul: magnitud; naranja: forma
end;

# ╔═╡ 187a8450-9af3-4756-b1d2-d031da6815b4
V_fisica = let
	e = zeros(4)
	for s in 1:200
		x = normalizar(semana(MersenneTwister(s))); S = signatura4(x); m = (sum(x) - (x[1] + x[end]) / 2) / 167
		e = max.(e, abs.([S[1] - 1, S[4] + S[5] - S[1] * S[2], S[5] - (m - x[1]), (S[4] - S[5]) / 2 - ((x[1] + x[end]) / 2 - m)]))
	end
	[cumple("exacta", n, "igualdad", "error $(round(v; sigdigits=2)) en 200 semanas", v < 1e-12) for (n, v) in
	 zip(("Sᵗ = 1", "Sᵗˣ + Sˣᵗ = Sᵗ Sˣ", "Sˣᵗ = m − x̃(0)", "Área de Lévy = ½(x̃(0)+x̃(1)) − m"), e)]
end; marcador(V_fisica)

# ╔═╡ 17eefe07-fe15-4cd5-8ec4-25f0924f2217
V_orden = let
	h = 0:24; x = normalizar(@. exp(-((h - 19) / 2.5)^2) + 0.3exp(-((h - 7) / 1.5)^2)); x[end] = x[1]
	a, b = signatura4(x), signatura4(reverse(x)); v = range(0, 1; length=25)
	d12, d3 = maximum(abs, a[1:6] - b[1:6]), maximum(abs, a[7:14] - b[7:14])
	f = (x .- x[1]) .* (1 .- 2v); teoria = (sum(f) - (f[1] + f[end]) / 2) / 24
	[cumple("exacta", "Perfil al revés: niveles 1–2 iguales", "1e-16", "$(round(d12; sigdigits=1))", d12 < 1e-14),
	 cumple("exacta", "Perfil al revés: nivel 3 distinto", "distinto", "$(r3(d3))", d3 > 1e-2),
	 cumple("exacta", "Diferencia de Sˣᵗᵗ = primer momento (error de cuadratura)", "igualdad", "$(r3(a[10+1] - b[10+1])) y $(r3(teoria))", abs(a[11] - b[11] - teoria) < 2e-3)]
end; marcador(V_orden)

# ╔═╡ 60fbfdb5-fae4-4840-b21d-e00f468775f5
V_sinmaterial = [sin_material("Mantel en consumo sintético: invariancias y familia", "0.49 y −0.01", "faltan el código y los 13 detectores del estudio teórico"),
	sin_material("Mantel en 23 series públicas: geometría y familia", "0.36 y −0.05", "faltan las series y sus matrices"),
	sin_material("Millones de filas crudas del conjunto B", "31.2", "sólo se conservan las tablas intermedias")]; marcador(V_sinmaterial)

# ╔═╡ cc6a5a6b-810a-4759-82bc-c6b111650266
md"""
## $(HTML("<a id='sC2'></a>"))C2. Comprobación directa de la signatura
"""

# ╔═╡ a549a0a9-1f92-4f24-9da6-3a8ee1ca375b
begin
	niveles(S) = (S[1:2], S[3:6], S[7:14], S[15:30])
	"Producto tensorial truncado a nivel 4."
	function producto(S, T)
		s, z = ([1.0], niveles(S)...), ([1.0], niveles(T)...)
		vcat([sum(kron(s[j+1], z[k-j+1]) for j in 0:k) for k in 1:4]...)
	end
	"Integral iterada de una palabra (1 = t, 2 = x) por la regla del trapecio, con cada tramo dividido en m partes."
	function integral_iterada(palabra, x; m=400)
		L = length(x); fino = range(1, L; length=(L - 1) * m + 1)
		tramo(s) = (j = min(floor(Int, s), L - 1); x[j] + (s - j) * (x[j+1] - x[j]))
		canales = (collect(range(0, 1; length=length(fino))), tramo.(fino)); I = ones(length(fino))
		for letra in palabra
			d = diff(canales[letra]); I = vcat(0.0, cumsum((I[1:end-1] .+ I[2:end]) ./ 2 .* d))
		end
		I[end]
	end
	palabras = [reverse(Tuple(p)) for k in 1:4 for p in Iterators.product(ntuple(_ -> 1:2, k)...)]
end;

# ╔═╡ ed709ba2-8d79-482b-b516-a3a5ea7718cb
V_chen = let
	x = normalizar(semana(MersenneTwister(5))); t = range(0, 1; length=168); S = signatura4(x)
	corte = maximum(abs, producto(signatura4(t[1:84], x[1:84]), signatura4(t[84:end], x[84:end])) - S)
	d = normalizar(semana(MersenneTwister(5))[1:24]); directa = maximum(abs, [integral_iterada(p, d) for p in palabras] - signatura4(d))
	[cumple("exacta", "Chen: signatura por mitades = signatura completa", "igualdad", "error $(round(corte; sigdigits=2))", corte < 1e-12),
	 cumple("exacta", "30 términos frente a cuadratura directa", "igualdad", "error $(round(directa; sigdigits=2))", directa < 1e-5),
	 verifica("exacta", "Dimensión en los niveles 2, 3 y 4 (suma 6+14+30)", "50", 6 + 14 + length(S))]
end; marcador(V_chen)

# ╔═╡ 37401979-ef04-4790-8394-b2d8d458eedf
begin
	Φ(x) = erfc(-x / √2) / 2
	cuantil_normal(p) = √2 * erfinv(2p - 1)
	"Probabilidad de que ambas puntuaciones gaussianas (correlación ρ) superen su cuantil 1 − p."
	function coalerta(ρ, p)
		q = cuantil_normal(1 - p); x = range(q, q + 9; length=20_001)
		f = @. exp(-x^2 / 2) / √(2π) * Φ((ρ * x - q) / √(1 - ρ^2)); step(x) * (sum(f) - (f[1] + f[end]) / 2)
	end
	jaccard_limite(ρ, p) = (c = coalerta(ρ, p); c / (2p - c))
	jaccard_ind(a, b) = a + b > 0 ? a * b / (a + b - a * b) : 0.0
	jaccard_de(a, b) = (i = count(a .& b); i / (count(a) + count(b) - i))
	mejores(s, p) = s .> quantile(s, 1 - p)
end;

# ╔═╡ 819b2f06-9519-4846-802f-6b936c871439
V_limite = let
	rng = MersenneTwister(11); z = randn(rng, 10^6); y = 0.5z + √0.75 * randn(rng, 10^6)
	[verifica("exacta", "J bajo independencia, 10 % y 10 %", "0.053", jaccard_ind(0.1, 0.1)),
	 verifica("exacta", "J límite de una cópula gaussiana, ρ = 0.5, p = 0.1", "0.1933", jaccard_limite(0.5, 0.1)),
	 verifica("simulación", "J observado con 10⁶ ventanas", "0.1933", jaccard_de(mejores(z, 0.1), mejores(y, 0.1)); tol=0.002)]
end; marcador(V_limite)

# ╔═╡ fe663182-d0c3-4d9a-91ee-9fc5955b8ebb
md"""
## $(HTML("<a id='sC3'></a>"))C3. Simulaciones de la Sección 2

Cada recorrido y cada repetición tienen su propia semilla, de modo que el resultado no depende del número de hilos.
"""

# ╔═╡ 316cb9a2-0efe-4a25-b806-f747a327f4ac
begin
	function rangos(v)                                 # rango medio en los empates
	    o = sortperm(v); r = zeros(length(v)); i = 1
	    while i <= length(v)
	        j = i; while j < length(v) && v[o[j+1]] == v[o[i]]; j += 1; end
	        r[o[i:j]] .= (i + j) / 2; i = j + 1
	    end
	    r
	end
	spearman(a, b) = cor(rangos(a), rangos(b))
end;

# ╔═╡ 29e7a278-d274-4f0b-a5df-9015b48c941f
begin
	"Área bajo la curva ROC por rangos; los empates cuentan ½."
	auc(p, n) = (r = rangos(vcat(p, n)); (sum(r[1:length(p)]) - length(p) * (length(p) + 1) / 2) / (length(p) * length(n)))
	parabola(x, y) = (x, y)                                      # ∇U de U = (x² + y²)/2
	doble_pozo(x, y) = (2x * (x^2 - 1), y)                       # ∇U de U = (x² − 1)²/2 + y²/2
	function difusion(∇U, a, T, rng; dt=0.02, quema=250)
		n = round(Int, T / dt); X, Y = zeros(n), zeros(n); x, y = randn(rng), randn(rng); σ = sqrt(2dt)
		for j in 1-quema:n
			gx, gy = ∇U(x, y); x += (-gx - a * gy) * dt + σ * randn(rng); y += (-gy + a * gx) * dt + σ * randn(rng)
			j > 0 && (X[j] = x; Y[j] = y)
		end
		X, Y
	end
	area_levy(X, Y) = (S = signatura4(X, Y); (S[4] - S[5]) / 2)
	function rasgos_pares(X, Y)
		x, y = X .- mean(X), Y .- mean(Y); c(u, v, r) = mean(u[1:end-r] .* v[1+r:end]); f(u, k) = abs2(sum(u[j] * cispi(-2k * j / length(u)) for j in eachindex(u)))
		[mean(X), var(X), mean(x .^ 4) / var(X)^2, c(x, x, 25), c(x, x, 50), f(x, 1) + f(x, 2), mean(Y), var(Y), c(y, y, 25), f(y, 1) + f(y, 2), c(x, y, 25) + c(y, x, 25), sum(hypot.(diff(X), diff(Y)))]
	end
	"n recorridos con el rasgo f, en paralelo y con una semilla por recorrido."
	function simular(f, ∇U, a, T, n, semilla)
		v = Vector{Any}(undef, n); Threads.@threads for i in 1:n; v[i] = f(difusion(∇U, a, T, MersenneTwister(semilla + i))...); end
		reduce(hcat, v)
	end
end;

# ╔═╡ fd210e4c-a28a-43ed-b352-9aec5c653efd
paridad = let
	casos = (("parábola, a = 0.3, T = 20", parabola, 0.3, 20.0), ("parábola, a = 0.6, T = 10", parabola, 0.6, 10.0), ("doble pozo, a = 0.4, T = 20", doble_pozo, 0.4, 20.0)); n = 1500
	map(enumerate(casos)) do (i, (nombre, U, a, T))
		f(X, Y) = vcat(rasgos_pares(X, Y), area_levy(X, Y)); P, N = simular(f, U, a, T, n, 10^6 * i), simular(f, U, -a, T, n, 10^6 * i + 5 * 10^5)
		(; nombre, auc=[auc(P[j, :], N[j, :]) for j in 1:13])
	end
end;

# ╔═╡ ee1e0253-7fbb-4323-8fd4-0474dae8a297
begin
	V_paridad = let
		ruido = 3.3 * sqrt(1 / (6 * 1500)); pares = reduce(vcat, [c.auc[1:12] for c in paridad]); ciegas = count(abs.(pares .- 0.5) .< ruido)
		[cumple("simulación", "Combinaciones de rasgos pares sin capacidad de detección (|área − ½| < 3.3 e.e.)", "36 de 36", "$ciegas de 36", ciegas == 36),
		 cumple("simulación", "El rasgo impar de la signatura sí detecta (el valor depende del giro elegido)", "0.85 y 0.84", join([r3(c.auc[13]) for c in paridad], ", "), all(c.auc[13] > 0.75 for c in paridad))]
	end
end;

# ╔═╡ 06eeeaf7-2581-483c-8a69-336ad89e42a3
marcador(V_paridad)

# ╔═╡ c32d863c-46fe-4846-805c-b61cbe728b88
umbral_giro = let
	Ts = [10.0, 20, 40, 80, 160]; as = 0.04 .* 2 .^ (0:0.75:5.25); n = 1200
	map((("parábola", parabola), ("doble pozo", doble_pozo))) do (nombre, U)
		a75 = map(enumerate(Ts)) do (i, T)
			s0 = vec(simular(area_levy, U, 0.0, T, n, 2 * 10^7 + 10^5 * i)); v = Float64[]
			for a in as; push!(v, auc(vec(simular(area_levy, U, a, T, n, 3 * 10^7 + 10^5 * i)), s0)); v[end] > 0.8 && break; end
			j = findfirst(>=(0.75), v); exp(log(as[j-1]) + (0.75 - v[j-1]) / (v[j] - v[j-1]) * log(as[j] / as[j-1]))
		end
		pend = cov(log.(Ts), log.(a75)) / var(log.(Ts)); (; nombre, Ts, a75, pend)
	end
end;

# ╔═╡ 1218b54c-aa29-47a6-b737-20b1778680b4
V_umbral = [verifica("simulación", "Pendiente del umbral de giro frente a T ($(u.nombre))", art, u.pend; tol=0.06) for (u, art) in zip(umbral_giro, ("−0.52", "−0.51"))];

# ╔═╡ a983de32-f81a-4aa7-b875-35aa0cfdd037
marcador(V_umbral)

# ╔═╡ c626faae-cf6c-44fa-be1c-a07233ef9f1b
ventaja = let
	T, n = 40.0, 1200; f(X, Y) = vcat(rasgos_pares(X, Y), count(!=(0), diff(sign.(X))), area_levy(X, Y))
	N = simular(f, doble_pozo, 0.0, T, n, 5 * 10^7); m = n ÷ 2
	map((0.15, 0.2, 0.3)) do a
		P = simular(f, doble_pozo, a, T, n, 6 * 10^7); u(j, r) = auc(P[j, r], N[j, r])
		e = [u(j, 1:m) for j in 1:13]; b = argmax(abs.(e .- 0.5)); clasico = e[b] > 0.5 ? u(b, m+1:n) : 1 - u(b, m+1:n)
		(; a, clasico, signatura=u(14, m+1:n))
	end
end;

# ╔═╡ 8bdca6af-564a-44ee-865a-349e1960a075
begin
	function dtw(a, b)
		n, m = size(a, 2), size(b, 2); D = fill(Inf, n + 1, m + 1); D[1, 1] = 0
		@inbounds for j in 1:m, i in 1:n
			D[i+1, j+1] = hypot(a[1, i] - b[1, j], a[2, i] - b[2, j]) + min(D[i, j], D[i+1, j], D[i, j+1])
		end
		D[end, end]
	end
	"Figura de clase 1 (círculo) o 2 (curva deformada), recorrida a velocidad variable y con ruido σ."
	function figura(clase, σ, rng; L=150)
		v = cumsum(exp.(0.8 .* cumsum(randn(rng, L)) ./ sqrt(L))); θ = 2π .* (v .- v[1]) ./ (v[end] - v[1])
		permutedims(hcat(cos.(θ), sin.(θ) .+ (clase == 2 ? 0.45 : 0.0) .* sin.(2θ))) .+ σ .* randn(rng, 2, L)
	end
	costo_dtw = map((0.02, 0.06, 0.12)) do σ
		rng = MersenneTwister(7); ye, yp = rand(rng, 1:2, 60), rand(rng, 1:2, 200); E, P = [figura(c, σ, rng) for c in ye], [figura(c, σ, rng) for c in yp]
		acierto(d) = mean(ye[argmin(@view d[:, j])] == yp[j] for j in eachindex(yp))
		clasificar_dtw() = [dtw(a, b) for a in E, b in P]
		peso = vcat(fill(1.0, 2), fill(2.0, 4), fill(6.0, 8), fill(24.0, 16))       # compensa el 1/k! de cada nivel
		function clasificar_sig()
			SE, SP = reduce(hcat, [signatura4(c[1, :], c[2, :]) .* peso for c in E]), reduce(hcat, [signatura4(c[1, :], c[2, :]) .* peso for c in P])
			[norm(@view(SE[:, i]) - @view(SP[:, j])) for i in axes(SE, 2), j in axes(SP, 2)]
		end
		dtw(E[1], P[1]); clasificar_sig()                                          # la primera llamada compila
		td = @elapsed(Dd = clasificar_dtw()); ts = minimum(@elapsed(clasificar_sig()) for _ in 1:5)
		(; σ, dtw=acierto(Dd), sig=acierto(clasificar_sig()), veces=td / ts)
	end
end;

# ╔═╡ 588f4b0c-1646-4333-8416-efe9f2118954
V_ventaja = [cumple("simulación", "Ventaja de la signatura sobre el mejor de 13 rasgos clásicos (giros 0.15, 0.2 y 0.3)", "+0.10 a +0.13", join([r3(v.signatura - v.clasico) for v in ventaja], ", "), all(v.signatura - v.clasico > 0.05 for v in ventaja)),
	[verifica("simulación", "Exactitud de DTW ($(r3(c.dtw))) menos la de la signatura ($(r3(c.sig))), ruido $(c.σ)", "0.027", c.dtw - c.sig; tol=0.05) for c in costo_dtw]...,
	cumple("simulación", "Cuántas veces es más barata la signatura (depende del equipo y de L)", "312", join([round(Int, c.veces) for c in costo_dtw], ", "), all(c.veces > 50 for c in costo_dtw))];

# ╔═╡ 4e481e33-a1df-474d-b4fd-5393bc412979
marcador(V_ventaja)

# ╔═╡ a72fc2c8-ffc5-4cff-9eff-b01bfa4cd1ad
velocidad = let
	cargas = range(0.2, 0.95; length=15); Ns = [500, 1000, 2000, 4000, 8000]; pares = [(i, j) for i in 1:15 for j in i+1:15]
	J0 = [jaccard_limite(√(cargas[i] * cargas[j]), 0.1) for (i, j) in pares]
	ar1(rng, n, φ) = (x = randn(rng, n); for t in 2:n; x[t] = φ * x[t-1] + √(1 - φ^2) * x[t]; end; x)
	map((("independientes", 0.0), ("Markov", 0.7))) do (nombre, φ)
		ecm = map(Ns) do N
			E = zeros(length(pares), 150)
			Threads.@threads for r in 1:150
				rng = MersenneTwister(10^4 * N + r); z = ar1(rng, N, φ); D = [mejores(√c * z + √(1 - c) * ar1(rng, N, φ), 0.1) for c in cargas]
				E[:, r] = [jaccard_de(D[i], D[j]) for (i, j) in pares] - J0
			end
			sqrt(mean(abs2, E))
		end
		(; nombre, Ns, ecm, pend=cov(log.(Ns), log.(ecm)) / var(log.(Ns)))
	end
end;

# ╔═╡ e51711f2-473a-409b-8231-0e45f636619b
cobertura = let
	N, φ, ρ, b, R = 1000, 0.8, 0.5, 40, 600; J0 = jaccard_limite(ρ, 0.1); dentro = zeros(Bool, 2, R)
	Threads.@threads for r in 1:R
		rng = MersenneTwister(4 * 10^6 + r); x, y = randn(rng), randn(rng); s = zeros(N, 2)
		for t in 1:N; x = φ * x + √(1 - φ^2) * randn(rng); y = φ * y + √(1 - φ^2) * randn(rng); s[t, :] .= x, ρ * x + √(1 - ρ^2) * y; end
		J(i) = jaccard_de(mejores(s[i, 1], 0.1), mejores(s[i, 2], 0.1)); j0 = J(1:N)
		ingenuo = [J(rand(rng, 1:N, N)) for _ in 1:200]; bloque = [J(reduce(vcat, [(k = rand(rng, 1:N-b+1); k:k+b-1) for _ in 1:N÷b])) for _ in 1:200]
		for (m, v) in enumerate((ingenuo, bloque)); dentro[m, r] = abs(j0 - J0) <= 1.96std(v); end
	end
	vec(mean(dentro; dims=2))
end;

# ╔═╡ 2a5f523e-caea-4fcc-b798-668b7e953b5f
V_velocidad = [verifica("simulación", "Pendiente del error de J, ventanas independientes", "−0.50", velocidad[1].pend; tol=0.05),
	verifica("simulación", "Pendiente del error de J, dependencia de Markov", "−0.47", velocidad[2].pend; tol=0.05),
	verifica("simulación", "Cobertura (%) del intervalo con bootstrap ingenuo", "86.8", 100cobertura[1]; tol=5),
	verifica("simulación", "Cobertura (%) del intervalo con bootstrap de bloques", "93.5", 100cobertura[2]; tol=3)]; marcador(V_velocidad)

# ╔═╡ e23df67a-b42a-4b76-a46a-69531c539bea
begin
	"Ultramétrica de enlace simple: camino con el menor eslabón máximo (Floyd–Warshall)."
	function enlace_simple(D)
		U = copy(D); for k in axes(D, 1), i in axes(D, 1), j in axes(D, 1); U[i, j] = min(U[i, j], max(U[i, k], U[k, j])); end; U
	end
	V_cotas = let
		rng = MersenneTwister(21); n = 400
		azar() = (p = rand(rng); rand(rng, n) .< p)
		fallas_cota = count(1:2000) do _
			A, B = azar(), azar(); a, b = mean(A), mean(B); a + b == 0 && return false
			!(max(a + b - 1, 0) / min(1, a + b) - 1e-12 <= jaccard_de(A, B) <= min(a, b) / max(a, b) + 1e-12)
		end
		d(A, B) = count(A .| B) == 0 ? 0.0 : 1 - jaccard_de(A, B)
		fallas_tri = count(_ -> (A = azar(); B = azar(); C = azar(); d(A, C) > d(A, B) + d(B, C) + 1e-12), 1:20_000)
		fallas_est = count(1:300) do _
			D = Symmetric(rand(rng, 25, 25)) - Diagonal(rand(rng, 25)); D = Matrix(D - Diagonal(D)); P = Matrix(Symmetric(0.1rand(rng, 25, 25) .- 0.05)); P -= Diagonal(P)
			maximum(abs, enlace_simple(D + P) - enlace_simple(D)) > maximum(abs, P) + 1e-12
		end
		[cumple("simulación", "Cotas de Fréchet, 2 000 casos", "0 violaciones", "$fallas_cota violaciones", fallas_cota == 0),
		 cumple("simulación", "Desigualdad triangular, 20 000 ternas", "0 violaciones", "$fallas_tri violaciones", fallas_tri == 0),
		 cumple("simulación", "Estabilidad del enlace simple, 300 matrices de 25 × 25", "se cumple", "$fallas_est violaciones", fallas_est == 0),
		 verifica("exacta", "Fracción mínima (%) de alertas normales con ρ = 0.05 y p = 0.10", "50", 100 * (1 - 0.05 / 0.10))]
	end
end;

# ╔═╡ 0dc14e08-7997-4018-9094-571a95e58511
marcador(V_cotas)

# ╔═╡ 12454508-b7d7-429a-a14c-23aba6f76b95
md"""
## $(HTML("<a id='sC4'></a>"))C4. Lectura de los archivos crudos

DuckDB lee cada mes y conserva la primera lectura de cada medidor y hora. El resultado se escribe en un archivo binario que después se abre sin cargarlo en memoria.
"""

# ╔═╡ c070321c-6f70-461a-a25d-ffc26d7a20f6
begin
	const MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre"]
	const H0 = DateTime(2023, 1, 1)                                 # hora cero; el 1 de enero de 2023 fue domingo
	horas_desde(t) = Dates.value(Hour(t - H0))
	inicio(m) = DateTime(2023, m, 1) - Month(2)                     # cada archivo trae filas de meses anteriores
	ruta_sql(r) = replace(r, "\\" => "/")
	archivos(mes) = sort(filter(f -> startswith(basename(f), "ACTIVE_$(mes)_"), readdir(CRUDOS; join=true)))
end;

# ╔═╡ 45e9e183-812c-44e2-aca2-6929ca89f213
begin
	"Matriz horas × medidores de un mes (NaN = sin lectura)."
	function leer_mes(con, m, nmed, est, visto)
		A = fill(NaN32, horas_desde(DateTime(2023, m, 1) + Month(1)) - horas_desde(inicio(m)), nmed)
		for f in archivos(MESES[m])
			q = """SELECT i.k AS k, TRY_CAST(Value AS FLOAT) AS v,
			         CAST(datediff('day', DATE '2023-01-01', make_date(Year::INT, Month::INT, Day::INT)) * 24 + Hour AS INTEGER) AS h
			       FROM read_parquet('$(ruta_sql(f))') t JOIN ids i ON i.ID = CAST(t.ID AS VARCHAR)"""
			for p in DuckDB.Tables.partitions(DBInterface.execute(con, q, DuckDB.StreamResult))
				volcar!(A, visto, est, p.tbl.k, p.tbl.h, p.tbl.v, horas_desde(inicio(m)))
			end
		end
		A
	end
	function volcar!(A, visto, est, k, h, v, desde)
		@inbounds for j in eachindex(k)
			v[j] === missing && continue
			kk, hh, vv = Int(k[j]), Int(h[j]), v[j]; r = hh - desde + 1
			est["saturadas"] += vv == 16383
			0 <= hh < size(visto, 1) && (visto[hh+1, kk] = true)
			1 <= r <= size(A, 1) && (isnan(A[r, kk]) ? (A[r, kk] = vv) : (est["repetidas en el mismo archivo mensual"] += 1))
		end
	end
end;

# ╔═╡ 863182f1-fbc1-406a-a9ed-dc86ca80acdd
begin
	"Lectura en la hora h; si falta en el archivo del mes, se busca en el del mes siguiente."
	@inline function lectura(A, desdeA, B, desdeB, h, k)
		r = h - desdeA + 1; x = 1 <= r <= size(A, 1) ? @inbounds(A[r, k]) : NaN32
		isnan(x) || return x
		s = h - desdeB + 1; 1 <= s <= size(B, 1) ? @inbounds(B[s, k]) : NaN32
	end
	"Interpola los huecos con la recta entre los vecinos; al final repite el último valor y al inicio no puede."
	function interpolar!(w)
		i = 1
		while i <= length(w)
			isnan(w[i]) || (i += 1; continue)
			j = i; while j <= length(w) && isnan(w[j]); j += 1; end
			i > 1 && for t in i:j-1; w[t] = j <= length(w) ? w[i-1] + (w[j] - w[i-1]) * Float32(t - i + 1) / Float32(j - i + 1) : w[i-1]; end
			i = j
		end
	end
	"Semanas válidas de un medidor en un mes: pares (hora del lunes, 168 lecturas)."
	function semanas(A, desdeA, B, desdeB, k)
		v = Tuple{Int32,Vector{Float32}}[]; a = findfirst(!isnan, @view A[:, k]); a === nothing && return v
		fin = findlast(!isnan, @view A[:, k]) + desdeA; dia = fld(a - 1 + desdeA, 24) * 24
		lunes = 24 + cld(dia - 24, 168) * 168                       # la hora 24 es el lunes 2 de enero
		while lunes <= fin
			w = Float32[lectura(A, desdeA, B, desdeB, lunes + j, k) for j in 0:167]; faltan = count(isnan, w)
			faltan <= 16 && (0 < faltan <= 3 && interpolar!(w); push!(v, (lunes, replace(x -> isnan(x) ? 0f0 : x, w))))
			lunes += 168
		end
		v
	end
end;

# ╔═╡ 5080f7e1-31aa-49e1-b32e-c05481d0d23e
function preparar(destino=CACHE)
	mkpath(destino); con = DBInterface.connect(DuckDB.DB); todos = "read_parquet('$(ruta_sql(CRUDOS))/ACTIVE_*.parquet', union_by_name=true)"
	DBInterface.execute(con, "SET memory_limit='4GB'")
	DBInterface.execute(con, "CREATE TABLE ids AS SELECT ID, (row_number() OVER (ORDER BY ID))::INTEGER k FROM (SELECT DISTINCT CAST(ID AS VARCHAR) ID FROM $todos)")
	nmed = first(DBInterface.execute(con, "SELECT count(*) c FROM ids")).c
	anios = Dict(string(r.y) => r.c for r in DBInterface.execute(con, "SELECT Year::INT y, count(*) c FROM $todos GROUP BY 1"))
	est = Dict("saturadas" => 0, "repetidas en el mismo archivo mensual" => 0); visto = zeros(Bool, 334 * 24, nmed); conteo = Dict{String,Int}()
	open(joinpath(destino, "ventanas_2023.f32"), "w") do fv; open(joinpath(destino, "indice_2023.i32"), "w") do fi
		A = leer_mes(con, 1, nmed, est, visto)
		for m in 1:11
			B = m < 11 ? leer_mes(con, m + 1, nmed, est, visto) : fill(NaN32, 0, nmed); v = Vector{Any}(undef, nmed)
			Threads.@threads for k in 1:nmed; v[k] = semanas(A, horas_desde(inicio(m)), B, horas_desde(inicio(m + 1)), k); end
			for k in 1:nmed, (lunes, w) in v[k]; write(fv, w); write(fi, Int32[m, k, lunes]); end
			conteo[MESES[m]] = sum(length, v); A = B; GC.gc()
		end
	end; end
	JSON.json(joinpath(destino, "resumen_carga.json"), merge(est, Dict("medidores" => nmed, "horas distintas" => count(visto), "filas por año" => anios, "ventanas" => conteo)))
end;

# ╔═╡ b7d39b9a-482a-421c-9a72-24c05e124fed
begin
	abrir_ventanas() = (f = joinpath(CACHE, "ventanas_2023.f32"); mmap(f, Matrix{Float32}, (168, filesize(f) ÷ 672)))
	abrir_indice() = (f = joinpath(CACHE, "indice_2023.i32"); mmap(f, Matrix{Int32}, (3, filesize(f) ÷ 12)))
end;

# ╔═╡ 60dc38df-dbba-44d7-b3dd-13e4d5446c5f
begin
	isfile(joinpath(CACHE, "resumen_carga.json")) || preparar()
	carga = JSON.parsefile(joinpath(CACHE, "resumen_carga.json"))
	ventanas, indice = abrir_ventanas(), abrir_indice()             # 168 × N lecturas; (mes, medidor, lunes) × N
	"$(size(ventanas, 2)) semanas de $(carga["medidores"]) medidores"
end

# ╔═╡ 5b2f72c5-e429-45a9-b6af-23b420b33eee
md"""
## $(HTML("<a id='sC5'></a>"))C5. Los 25 detectores
"""

# ╔═╡ d3b11484-935c-421f-9b3f-925295152823
"M ventanas alteradas por tipo, con M = ⌊⌊0.05 N⌋/7⌋, tomadas al azar de la referencia."
function inyectar(W, semilla=42)
    rng = MersenneTwister(semilla); N = size(W, 2); M = fld(floor(Int, 0.05N), 7)
    Dict(t => reduce(hcat, [Float32.(anomalia(t, Float64.(W[:, rand(rng, 1:N)]), rng)) for _ in 1:M]) for t in TIPOS)
end;

# ╔═╡ 4a103b4b-1c80-4049-840f-d43675d9b4f0
begin
	struct Escala; centro::Vector{Float64}; ancho::Vector{Float64}; end
	"Escalado robusto: resta la mediana y divide por el rango intercuartílico."
	function Escala(X::AbstractMatrix)
	    F = size(X, 1); c = zeros(F); a = zeros(F)
	    Threads.@threads for i in 1:F
	        q = quantile(X[i, :], (0.25, 0.5, 0.75)); c[i] = q[2]; a[i] = q[3] - q[1]
	    end
	    Escala(c, ifelse.(a .== 0, 1.0, a))
	end
	(e::Escala)(X) = (X .- e.centro) ./ e.ancho
end;

# ╔═╡ 957bc9ff-86a6-473b-b727-51a5441f3a77
begin
	struct CP; μ::Vector{Float64}; V::Matrix{Float64}; end
	"k primeras componentes principales de las columnas de X."
	function CP(X::AbstractMatrix, k)
	    μ = vec(mean(X; dims=2)); Z = X .- μ
	    E = eigen(Symmetric(Z * Z' ./ (size(X, 2) - 1)))
	    CP(μ, E.vectors[:, end:-1:max(1, end-k+1)])
	end
	(p::CP)(X) = p.V' * (X .- p.μ)
end;

# ╔═╡ 479180d2-9f21-4c6c-9323-72c52e7bedf6
magnitudes(W) = (X = Float64.(W); vcat(X, log1p.(sum(X; dims=1)), log1p.(maximum(X; dims=1))));

# ╔═╡ 5e45b92a-07ed-4a5b-8e4c-9b9324803fb5
begin
	struct Vistas; esc::Escala; cp::CP; escp::Escala; end
	"Ajusta las transformaciones con la referencia: escala de las 170 columnas y 10 componentes principales."
	function Vistas(W::AbstractMatrix)
	    e = Escala(magnitudes(W)); f = e(magnitudes(W))[1:end-2, :]
	    p = CP(f, 10); Vistas(e, p, Escala(p(f)))
	end
	function (v::Vistas)(W)
	    aug = v.esc(magnitudes(W)); S = signaturas(W)
	    (aug=aug, pca=v.escp(v.cp(aug[1:end-2, :])), sig2=S[1:6, :], sig3=S[1:14, :], sig4=S)
	end
end;

# ╔═╡ 3f47d030-117a-4465-b743-b42e8701695d
begin
	muestra(rng, X, n) = X[:, randperm(rng, size(X, 2))[1:min(n, size(X, 2))]]
	"Distancias² entre las columnas de Q y las de B."
	dist2(Q, B) = max.(sum(abs2, B; dims=1)' .+ sum(abs2, Q; dims=1) .- 2 .* (B' * Q), 0.0)
end;

# ╔═╡ 21a0a167-96d4-4ebc-8fb1-b48bc729c321
"Distancia de cada columna de Q a sus k vecinos más cercanos en B, ordenadas."
function vecinos(B, Q, k)
    A = KDTree(B; leafsize=20); D = Matrix{Float64}(undef, k, size(Q, 2)); I = Matrix{Int}(undef, k, size(Q, 2))
    Threads.@threads for j in axes(Q, 2)
        i, d = knn(A, Q[:, j], k); o = sortperm(d); I[:, j] = i[o]; D[:, j] = d[o]
    end
    I, D
end;

# ╔═╡ e51afdb5-9409-422b-bdff-c0f6ff0dd2c8
begin
	porcolumnas(f, X; lote=2000) = begin
	    y = Vector{Float64}(undef, size(X, 2)); trozos = collect(Iterators.partition(axes(X, 2), lote))
	    Threads.@threads for r in trozos; y[r] = f(X[:, r]); end
	    y
	end
	logsumexp(v) = (m = maximum(v); m + log(sum(x -> exp(x - m), v)))
end;

# ╔═╡ a873b17a-62bc-4956-bcd0-f5a97059b3ef
begin
	function zmad(X)                                   # máximo z robusto entre columnas
	    med = vec(median(X; dims=2)); mad = vec(median(abs.(X .- med); dims=2)) .+ 1e-10
	    Q -> vec(maximum(abs.(Q .- med) ./ mad; dims=1))
	end
	function t2(X)                                     # T² de Hotelling
	    μ = vec(mean(X; dims=2)); P = inv(cov(X') + 1e-8I)
	    Q -> (Z = Q .- μ; vec(sum(Z .* (P * Z); dims=1)))
	end
	function kde(X, rng)                               # -log densidad, núcleo gaussiano, ancho de Scott
	    d, N = size(X); h = N^(-1 / (d + 4)); B = muestra(rng, X, 5000)
	    Q -> porcolumnas(q -> [-logsumexp(c) for c in eachcol(dist2(q, B) ./ (-2h^2))], Q)
	end
end;

# ╔═╡ 6bab39db-88f5-4f18-93c0-9eef9dcf7ac8
begin
	"k-medias de Lloyd con inicio k-means++; devuelve la mejor de varias inicializaciones."
	function kmedias(X, K, rng; reinicios=4, iters=100)
	    d, n = size(X); mejor = (Inf, X[:, 1:K], ones(Int, n))
	    for _ in 1:reinicios
	        C = X[:, [rand(rng, 1:n)]]; D = vec(sum(abs2, X .- C; dims=1))
	        for _ in 2:K
	            i = searchsortedfirst(cumsum(D), rand(rng) * sum(D)); c = X[:, min(i, n)]
	            C = hcat(C, c); D = min.(D, vec(sum(abs2, X .- c; dims=1)))
	        end
	        z = ones(Int, n); m = fill(Inf, n)
	        for _ in 1:iters
	            Threads.@threads for r in collect(Iterators.partition(1:n, 5000))
	                D2 = dist2(X[:, r], C); for (s, i) in enumerate(r); m[i], z[i] = findmin(@view D2[:, s]); end
	            end
	            N = zeros(d, K); c = zeros(K)
	            for i in 1:n; @views N[:, z[i]] .+= X[:, i]; c[z[i]] += 1; end
	            Cn = ifelse.(c' .> 0, N ./ max.(c', 1), C); quieto = maximum(abs, Cn - C) < 1e-4; C = Cn; quieto && break
	        end
	        sum(m) < mejor[1] && (mejor = (sum(m), C, z))
	    end
	    mejor[2], mejor[3], mejor[1]
	end
	function kmeansdet(X, rng)                         # k por el codo de la curva de inercia
	    S = Escala(X)(X); S = CP(S, 5)(S)
	    w = [kmedias(S, K, rng)[3] for K in 2:15]; y = (w .- w[end]) ./ (w[1] - w[end])
	    K = argmax(abs.(y .- (1 .- (0:13) ./ 13))) + 1; C = kmedias(X, K, rng; reinicios=10)[1]
	    Q -> porcolumnas(q -> sqrt.(vec(minimum(dist2(q, C); dims=1))), Q)
	end
end;

# ╔═╡ 1577d7f8-8a20-4978-9f0e-c15c79a12ee3
begin
	"Mezcla gaussiana de K componentes por EM, iniciada con k-medias."
	function em(X, K, rng; iters=300, tol=1e-3)
	    d, n = size(X); C, z = kmedias(X, K, rng; reinicios=1)
	    R = zeros(K, n); for i in 1:n; R[z[i], i] = 1; end
	    π = zeros(K); μ = zeros(d, K); Ls = Vector{Any}(undef, K); previo = -Inf; ll = -Inf
	    logp(Q) = reduce(vcat, [begin
	        Z = Ls[k] \ (Q .- μ[:, k]); (log(π[k]) - logdet(Ls[k]) - d / 2 * log(2pi)) .- 0.5 .* sum(abs2, Z; dims=1)
	    end for k in 1:K])
	    for _ in 1:iters
	        nk = vec(sum(R; dims=2)) .+ 10eps(); π = nk ./ n; μ = (X * R') ./ nk'
	        for k in 1:K
	            Z = (X .- μ[:, k]) .* sqrt.(R[k, :])'; Ls[k] = cholesky(Symmetric(Z * Z' ./ nk[k] + 1e-6I)).L
	        end
	        P = logp(X); m = [logsumexp(c) for c in eachcol(P)]; R = exp.(P .- m'); ll = mean(m)
	        abs(ll - previo) < tol && break; previo = ll
	    end
	    (f = Q -> [-logsumexp(c) for c in eachcol(logp(Q))], loglik = ll * n, params = K * (1 + d + d * (d + 1) ÷ 2) - 1)
	end
	function gmm(X, rng)                               # número de componentes por BIC
	    S = muestra(rng, X, 10_000); S5 = Escala(S)(S); S5 = CP(S5, 5)(S5)
	    bic = [(m = em(S5, K, rng; iters=100); -2m.loglik + m.params * log(size(S5, 2))) for K in 2:10]
	    m = em(muestra(rng, X, 10_000), argmin(bic) + 1, rng)
	    Q -> porcolumnas(m.f, Q)
	end
end;

# ╔═╡ d1fa47fa-3f65-4325-be9d-f50469254780
begin
	"Puntos que HDBSCAN asigna a algún grupo: árbol de alcanzabilidad mutua, árbol condensado y exceso de masa."
	function hdbscan_nucleo(B, mcs, ms)
	    n = size(B, 2); D = sqrt.(dist2(B, B)); nuc = zeros(n)
	    Threads.@threads for i in 1:n; nuc[i] = partialsort(D[:, i], ms); end
	    dentro = falses(n); dentro[1] = true; mejor = max.(D[:, 1], nuc, nuc[1]); desde = ones(Int, n); aristas = Tuple{Float64,Int,Int}[]
	    for _ in 1:n-1                                 # Prim
	        j = 0; m = Inf
	        for i in 1:n; if !dentro[i] && mejor[i] < m; m = mejor[i]; j = i; end; end
	        push!(aristas, (m, desde[j], j)); dentro[j] = true
	        for i in 1:n
	            v = max(D[i, j], nuc[i], nuc[j]); if !dentro[i] && v < mejor[i]; mejor[i] = v; desde[i] = j; end
	        end
	    end
	    sort!(aristas); padre = collect(1:2n-1); izq = zeros(Int, 2n-1); der = zeros(Int, 2n-1); alt = zeros(2n-1); tam = ones(Int, 2n-1)
	    raiz(i) = (while padre[i] != i; padre[i] = padre[padre[i]]; i = padre[i]; end; i)
	    for (s, (d, a, b)) in enumerate(aristas)       # dendrograma de enlace simple
	        ra, rb = raiz(a), raiz(b); v = n + s; padre[ra] = v; padre[rb] = v
	        izq[v], der[v], alt[v], tam[v] = ra, rb, d, tam[ra] + tam[rb]
	    end
	    hojas(v) = v <= n ? [v] : (p = [v]; h = Int[]; while !isempty(p); u = pop!(p); u <= n ? push!(h, u) : append!(p, (izq[u], der[u])); end; h)
	    # devuelve (estabilidad, puntos seleccionados) del grupo que nace en el nodo v con λ de nacimiento λ0
	    function grupo(v, λ0)
	        est = 0.0; u = v
	        while true
	            u <= n && return est, hojas(v)
	            λ = 1 / max(alt[u], 1e-300); a, b = izq[u], der[u]
	            if tam[a] >= mcs && tam[b] >= mcs
	                est += (λ - λ0) * tam[u]; ea, ha = grupo(a, λ); eb, hb = grupo(b, λ)
	                return ea + eb > est ? (ea + eb, vcat(ha, hb)) : (est, hojas(v))
	            elseif tam[a] < mcs && tam[b] < mcs
	                return est + (λ - λ0) * tam[u], hojas(v)
	            end
	            chico, u = tam[a] < mcs ? (a, b) : (b, a); est += (λ - λ0) * tam[chico]
	        end
	    end
	    u = 2n - 1                                     # la raíz no puede ser un grupo
	    while u > n && !(tam[izq[u]] >= mcs && tam[der[u]] >= mcs); u = tam[izq[u]] >= mcs ? izq[u] : (tam[der[u]] >= mcs ? der[u] : 0); u == 0 && return Int[]; end
	    u <= n && return Int[]
	    λ = 1 / alt[u]; vcat(grupo(izq[u], λ)[2], grupo(der[u], λ)[2])
	end
	function hdbscandet(X, rng)                        # distancia media a 5 vecinos no-ruido
	    B = muestra(rng, X, 10_000); mcs = max(5, size(X, 2) ÷ 50)
	    s = mcs * 2 > size(B, 2) ? Int[] : hdbscan_nucleo(B, mcs, max(3, mcs ÷ 3))
	    length(s) >= 5 && (B = B[:, s])
	    Q -> vec(mean(vecinos(B, Q, 5)[2]; dims=1))
	end
	opticsdet(X, rng) = (B = muestra(rng, X, 3000); Q -> vec(vecinos(B, Q, 1)[2]))  # 1 vecino; la constante de escala no cambia el orden
	function lof(X, rng)                               # densidad local relativa, 20 componentes, k = √N
	    B0 = muestra(rng, X, 10_000); p = CP(B0, 20); B = p(B0); n = size(B, 2); k = clamp(isqrt(size(X, 2)), 5, n - 1)
	    cerca(d) = (i = partialsortperm(d, 1:k); (i, sqrt.(d[i])))
	    I = zeros(Int, k, n); Dk = zeros(k, n)
	    Threads.@threads for r in collect(Iterators.partition(1:n, 500))
	        D = dist2(B[:, r], B); for (s, i) in enumerate(r); D[i, s] = Inf; I[:, i], Dk[:, i] = cerca(@view D[:, s]); end
	    end
	    kd = Dk[k, :]; lrd = [1 / (mean(max.(Dk[:, i], kd[I[:, i]])) + 1e-10) for i in 1:n]
	    Q -> porcolumnas(p(Q); lote=500) do q
	        map(eachcol(dist2(q, B))) do d; i, r = cerca(d); mean(lrd[i]) * (mean(max.(r, kd[i])) + 1e-10); end
	    end
	end
end;

# ╔═╡ 1aacc5df-b6a5-4646-93c7-a61f068f8e80
begin
	struct Nodo; col::Int32; corte::Float64; izq::Int32; der::Int32; largo::Float64; end
	cmed(n) = n <= 1 ? 0.0 : n == 2 ? 1.0 : 2 * (log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
	"Bosque de aislamiento: profundidad media en 200 árboles con cortes al azar."
	function bosque(X, rng; T=200)
	    N = size(X, 2); ψ = min(N, N < 2000 ? 256 : N < 10000 ? 512 : 1024); tope = ceil(Int, log2(ψ))
	    function arbol()
	        nodos = Nodo[]
	        function crecer(idx, e)
	            push!(nodos, Nodo(0, 0, 0, 0, e + cmed(length(idx)))); v = length(nodos)
	            (e >= tope || length(idx) <= 1) && return v
	            for _ in 1:size(X, 1)
	                c = rand(rng, axes(X, 1)); a, b = extrema(@view X[c, idx]); a == b && continue
	                s = a + (b - a) * rand(rng); L = [i for i in idx if X[c, i] <= s]; R = [i for i in idx if X[c, i] > s]
	                l = crecer(L, e + 1); r = crecer(R, e + 1); nodos[v] = Nodo(c, s, l, r, 0); break
	            end
	            v
	        end
	        crecer(randperm(rng, N)[1:ψ], 0); nodos
	    end
	    A = [arbol() for _ in 1:T]
	    Q -> porcolumnas(Q) do q
	        map(axes(q, 2)) do j
	            h = 0.0
	            @inbounds for a in A
	                v = 1; while a[v].col != 0; v = q[a[v].col, j] <= a[v].corte ? a[v].izq : a[v].der; end; h += a[v].largo
	            end
	            2.0^(-h / T / cmed(ψ))
	        end
	    end
	end
end;

# ╔═╡ 9faa16f3-f6f9-4c81-879b-2221b386537c
begin
	"Máquina de vectores de soporte de una clase: min ½ αᵀKα con 0 ≤ α ≤ 1 y Σα = νn, por pares de máxima violación."
	function unaclase(K, ν; tol=1e-3, iters=200_000)
	    n = size(K, 1); α = zeros(n); m = ν * n; α[1:floor(Int, m)] .= 1; floor(Int, m) < n && (α[floor(Int, m)+1] = m - floor(m))
	    g = K * α
	    for _ in 1:iters
	        i = 0; j = 0; gi = Inf; gj = -Inf
	        @inbounds for t in 1:n
	            α[t] < 1 && g[t] < gi && (gi = g[t]; i = t); α[t] > 0 && g[t] > gj && (gj = g[t]; j = t)
	        end
	        gj - gi < tol && break
	        δ = min((gj - gi) / max(K[i, i] + K[j, j] - 2K[i, j], 1e-12), 1 - α[i], α[j]); α[i] += δ; α[j] -= δ
	        @inbounds @simd for t in 1:n; g[t] += δ * (K[t, i] - K[t, j]); end
	    end
	    α
	end
	function ocsvm(X, rng)                             # núcleo gaussiano; ν = fracción atípica por z robusto
	    med = vec(median(X; dims=2)); A = abs.(X .- med); mad = vec(median(A; dims=2)) .+ 1e-10
	    ν = clamp(mean(vec(maximum(A; dims=1)) ./ maximum(mad) .> 3.5), 0.02, 0.15)
	    B = muestra(rng, X, 3000); γ = 1 / (size(X, 1) * var(B; corrected=false))
	    α = unaclase(exp.(-γ .* dist2(B, B)), ν); s = α .> 1e-8; Bs, αs = B[:, s], α[s]
	    Q -> porcolumnas(q -> -vec(αs' * exp.(-γ .* dist2(q, Bs))), Q)
	end
end;

# ╔═╡ 42384ec6-1da4-49ab-84a0-0d1d23a07ac9
"Autocodificador F→64→8→64→F con tangente hiperbólica, entrenado con Adam. Puntuación: error cuadrático medio."
function autocodificador(X, rng; épocas=100, η=5f-3, lote=512)
    e = Escala(X); prep(Q) = Float32.(clamp.(e(Q), -8, 8)); Z = prep(muestra(rng, X, 20_000)); F, n = size(Z)
    cap = [F, min(64, F), min(8, F), min(64, F), F]
    P = Any[]; for l in 1:4                        # misma inicialización uniforme ±1/√entrada que PyTorch
        a = Float32(1 / sqrt(cap[l])); push!(P, a .* (2 .* rand(rng, Float32, cap[l+1], cap[l]) .- 1), a .* (2 .* rand(rng, Float32, cap[l+1]) .- 1))
    end
    m = [zero(p) for p in P]; v = [zero(p) for p in P]; t = 0; b1, b2 = 0.9f0, 0.999f0
    adelante(q) = (a = [q]; for l in 1:4; h = P[2l-1] * a[end] .+ P[2l]; push!(a, l < 4 ? tanh.(h) : h); end; a)
    for _ in 1:épocas, r in Iterators.partition(randperm(rng, n), lote)
        q = Z[:, r]; a = adelante(q); δ = 2f0 .* (a[5] .- q) ./ length(q); t += 1
        for l in 4:-1:1
            gW = δ * a[l]'; gb = vec(sum(δ; dims=2)); l > 1 && (δ = (P[2l-1]' * δ) .* (1 .- a[l] .^ 2))
            for (i, g) in ((2l - 1, gW), (2l, gb))
                m[i] .= b1 .* m[i] .+ (1 - b1) .* g; v[i] .= b2 .* v[i] .+ (1 - b2) .* g .^ 2
                P[i] .-= η .* (m[i] ./ (1 - b1^t)) ./ (sqrt.(v[i] ./ (1 - b2^t)) .+ 1f-8)
            end
        end
    end
    Q -> (q = prep(Q); Float64.(vec(mean(abs2, adelante(q)[5] .- q; dims=1))))
end;

# ╔═╡ a8a8d085-d5d1-477e-88dc-5ed388341e9f
begin
	residuo(p, X) = (Z = X .- p.μ; sqrt.(max.(vec(sum(abs2, Z; dims=1) .- sum(abs2, p.V' * Z; dims=1)), 0)))
	function pcarobusto(X)                             # dos pasadas: la segunda reduce el peso de los atípicos
	    r = residuo(CP(X, 5), X); c = 2.5median(r) + 1e-10; μ = mean(X; dims=2)
	    p = CP((X .- μ) .* min.(1, c ./ max.(r, 1e-300))' .+ μ, 5); Q -> residuo(p, Q)
	end
	function conformal(X, rng)                         # 1 − valor p conformal con la distancia al k-ésimo vecino
	    e = Escala(X); p = CP(e(muestra(rng, X, 10_000)), 20); B = p(e(muestra(rng, X, 10_000))); n = size(B, 2)
	    k = max(5, floor(Int, 2log2(size(X, 2)))); kesimo(q, k) = [sqrt(partialsort(d, k)) for d in eachcol(dist2(q, B))]
	    cal = sort(porcolumnas(q -> kesimo(q, k + 1), B; lote=500))
	    Q -> [1 - (1 + n - searchsortedfirst(cal, a) + 1) / (n + 1) for a in porcolumnas(q -> kesimo(q, k), p(e(Q)); lote=500)]
	end
end;

# ╔═╡ 7554a693-7677-4191-9377-918ac524f4bd
begin
	function sigkernel(X, rng)                         # una clase con núcleo coseno
	    u(Z) = Z ./ (sqrt.(sum(abs2, Z; dims=1)) .+ 1e-10); B = u(muestra(rng, X, 3000)); c = B * unaclase(B'B, 0.05)
	    Q -> -vec(c' * u(Q))
	end
	"Mahalanobis local para varios k a la vez: los vecinos se buscan una sola vez."
	function sigmaha(X, rng; ks=(3, 10, 20), λ=1e-4, base=200_000)
	    B = size(X, 2) > base ? muestra(rng, X, base) : X; D = size(B, 1); p = D > 15 ? CP(B, 15) : nothing
	    red(Z) = p === nothing ? Z : p(Z); A = KDTree(red(B); leafsize=20); kmax = maximum(ks)
	    function (Q)
	        R = red(Q); s = Matrix{Float64}(undef, length(ks), size(Q, 2))
	        Threads.@threads for j in axes(Q, 2)
	            i, d = knn(A, R[:, j], kmax); i = i[sortperm(d)]
	            for (a, k) in enumerate(ks)
	                V = B[:, @view i[1:k]]; μ = mean(V; dims=2); V .-= μ; z = Q[:, j] .- vec(μ)
	                C = cholesky!(Symmetric(V * V' ./ (k - 1) + λ * I)); s[a, j] = sqrt(dot(z, C \ z))
	            end
	        end
	        s
	    end
	end
end;

# ╔═╡ 0ffea500-2745-416b-8d05-5eae13c4dea2
const CLASICOS = ["RobustZMAD", "PCAT2Q", "KDE", "GMM", "KMeans", "HDBSCAN", "LOF", "OPTICS", "IForest", "OCSVM", "Autoencoder", "RobustPCA", "Conformal"];

# ╔═╡ 32aeb9a0-ddf4-4f5b-b5e8-81a087f0548f
begin
	const DE_FORMA = [n for d in 2:4 for n in ("SigKernel_d$d", "SigMaHaKNN_d$(d)_k3", "SigMaHaKNN_d$(d)_k10", "SigMaHaKNN_d$(d)_k20")]
	const DETECTORES = vcat(CLASICOS, DE_FORMA)
end;

# ╔═╡ 0fc93d51-79e6-4c02-bc23-177ae6847633
"Ajusta los 25 detectores con la referencia W y devuelve una función que puntúa ventanas (25 × n)."
function ajustar(W; semilla=42, tope=200_000, base=200_000, aviso=false)
    rng = MersenneTwister(semilla); N = size(W, 2)
    X = N > tope ? W[:, sort(randperm(rng, N)[1:tope])] : W[:, :]
    vis = Vistas(X); v = vis(X); f = Dict{String,Any}()
    t(n, g) = (s = @elapsed(f[n] = g()); aviso && (println("  ajuste ", rpad(n, 12), round(s; digits=1), " s"); flush(stdout)))
    t("RobustZMAD", () -> zmad(v.aug));          t("PCAT2Q", () -> t2(v.pca))
    t("KDE", () -> kde(v.pca, rng));             t("GMM", () -> gmm(v.pca, rng))
    t("KMeans", () -> kmeansdet(v.pca, rng));    t("HDBSCAN", () -> hdbscandet(v.pca, rng))
    t("LOF", () -> lof(v.aug, rng));             t("OPTICS", () -> opticsdet(v.pca, rng))
    t("IForest", () -> bosque(v.aug, rng));      t("OCSVM", () -> ocsvm(v.aug, rng))
    t("Autoencoder", () -> autocodificador(v.aug, rng)); t("RobustPCA", () -> pcarobusto(v.aug))
    t("Conformal", () -> conformal(v.aug, rng))
    for d in 2:4
        t("SigKernel_d$d", () -> sigkernel(v[Symbol(:sig, d)], rng)); t("SigMaHaKNN_d$d", () -> sigmaha(v[Symbol(:sig, d)], rng; base))
    end
    vista = Dict("RobustZMAD"=>:aug,"PCAT2Q"=>:pca,"KDE"=>:pca,"GMM"=>:pca,"KMeans"=>:pca,"HDBSCAN"=>:pca,"LOF"=>:aug,"OPTICS"=>:pca,
        "IForest"=>:aug,"OCSVM"=>:aug,"Autoencoder"=>:aug,"RobustPCA"=>:aug,"Conformal"=>:aug)
    costo = Dict{String,Float64}()
    function puntuar(Q; lote=25_000)
        P = Matrix{Float32}(undef, 25, size(Q, 2))
        for r in Iterators.partition(axes(Q, 2), lote)
            u = vis(Q[:, r])
            for (i, n) in enumerate(CLASICOS)
                costo[n] = get(costo, n, 0.0) + @elapsed(P[i, r] = f[n](u[vista[n]]))
            end
            for d in 2:4
                a = 14 + 4(d - 2); s = u[Symbol(:sig, d)]
                P[a, r] = f["SigKernel_d$d"](s); costo["d$d"] = get(costo, "d$d", 0.0) + @elapsed(P[a+1:a+3, r] = f["SigMaHaKNN_d$d"](s))
            end
        end
        P
    end
    puntuar, costo
end;

# ╔═╡ f021bf96-84ea-4164-8d59-36b5bc2bc4f3
md"""
## $(HTML("<a id='sC6'></a>"))C6. Protocolo, escalas y archivos guardados
"""

# ╔═╡ 113fffd2-177d-4338-82e3-a430528f350b
begin
	filas_bit(A) = [BitVector(r) for r in eachrow(A)]
	"Índice de Jaccard entre las alertas (filas) de cada par de detectores."
	function jaccard(A)
	    f = filas_bit(A)
	    [(i = dot(a, b); u = sum(a) + sum(b) - i; u > 0 ? i / u : 0.0) for a in f, b in f]
	end
end;

# ╔═╡ 5c938478-bd67-4afa-a689-16093a6a62f9
"Fracción de ventanas que marca la unión de cada par de detectores."
union_par(A) = (f = filas_bit(A); [(sum(a) + sum(b) - dot(a, b)) / size(A, 2) for a in f, b in f]);

# ╔═╡ 76149b03-e8e4-4ab3-bbe4-6986fef915d5
"Umbral en el cuantil 0.90 de la referencia; tasa de alerta, de detección por tipo y matrices de Jaccard."
function evaluar(P, S)
    τ = [quantile(r, 0.90) for r in eachrow(P)]; τ95 = [quantile(r, 0.95) for r in eachrow(P)]
    A = Dict(t => S[t] .> τ for t in TIPOS); J = Dict(t => jaccard(A[t]) for t in TIPOS)
    J["general"] = jaccard(reduce(hcat, [A[t] for t in TIPOS]))
    (AR=vec(mean(P .> τ; dims=2)), DR=Dict(t => vec(mean(A[t]; dims=2)) for t in TIPOS), J=J,
     union95=Dict("referencia" => union_par(P .> τ95), (t => union_par(S[t] .> τ95) for t in TIPOS)...))
end;

# ╔═╡ c6fb7229-7ac3-4780-8667-854adcae5114
"Protocolo completo de un modo: inyecta, ajusta con la referencia, puntúa y evalúa."
function replicar(W; semilla=42)
    inj = inyectar(W, semilla); puntuar, costo = ajustar(W; semilla=semilla + 1)
    P = puntuar(W); S = Dict(t => puntuar(inj[t]) for t in TIPOS)
    merge(evaluar(P, S), (N=size(W, 2), M=size(inj["FlatLine"], 2), costo=costo))
end;

# ╔═╡ b707b486-68cc-4a53-a806-00179997111a
"Columnas de la matriz anual que forman cada modo de referencia."
function columnas(modo, ix)
    modo == "annual" && return 1:size(ix, 2)
    startswith(modo, "monthly_") && return searchsorted(ix[1, :], findfirst(==(modo[9:end]), MESES))
    visto = Set{NTuple{2,Int32}}(); c = Int[]
    for j in axes(ix, 2)                           # weekly_month: primera semana de cada medidor y mes
        k = modo == "weekly_month" ? (ix[2, j], ix[1, j]) : (ix[2, j], ix[3, j])   # annual_sin_repetir: cada semana una vez
        k in visto || (push!(visto, k); push!(c, j))
    end
    c
end;

# ╔═╡ 090f983a-cf73-40f0-b535-a113ac042bb4
"Lee un resultado ya calculado; si no existe, lo calcula y lo guarda. Borrar el archivo obliga a recalcular."
function guardado(f, nombre)
    ruta = joinpath(CACHE, nombre * ".json")
    isfile(ruta) || (r = f(); JSON.json(ruta * ".tmp", r); mv(ruta * ".tmp", ruta; force=true))
    JSON.parsefile(ruta)
end;

# ╔═╡ d3e27356-0ecb-4983-8e29-9cd744c5eebb
begin
	const MODOS = vcat("annual", "weekly_month", "monthly_" .* MESES)
	lista(v) = Float64.(v); matriz(v) = reduce(hcat, lista.(v))
	"Réplica desde los datos crudos: tasas (25 × 7) y Jaccard."
	replica = Dict(map(vcat(MODOS, "annual_sin_repetir")) do modo
		r = guardado(() -> replicar(view(ventanas, :, columnas(modo, indice))), "replica_$modo")
		modo => (DR=reduce(hcat, [lista(r["DR"][t]) for t in TIPOS]), J=Dict(k => matriz(v) for (k, v) in r["J"]), union95=Dict(k => matriz(v) for (k, v) in r["union95"]), AR=lista(r["AR"]), N=r["N"], M=r["M"])
	end)
end;

# ╔═╡ c9a03f49-3163-4af8-9fb4-023341952123
begin
	function leer_publicado(modo)
		L = [split(strip(l), ',') for l in readlines(joinpath(TABLAS, "metricas_pu_$modo.csv"))[2:end]]
		v = Dict((l[1], l[6]) => (parse(Float64, l[7]), parse(Int, l[8]), parse(Int, l[9])) for l in L)
		jac(t) = (M = [split(strip(l), ',') for l in readlines(joinpath(TABLAS, "jaccard_$(t)_$modo.csv"))]; @assert M[1][2:end] == DETECTORES; [parse(Float64, M[i+1][j+1]) for i in 1:25, j in 1:25])
		(DR=[v[(d, t)][1] for d in DETECTORES, t in TIPOS], J=Dict(t => jac(t) for t in vcat("general", TIPOS)), M=v[("GMM", "FlatLine")][2], N=v[("GMM", "FlatLine")][3])
	end
	publicado = Dict(m => leer_publicado(m) for m in MODOS)
	const DETECTOR, TIPO = Dict(d => i for (i, d) in enumerate(DETECTORES)), Dict(t => i for (i, t) in enumerate(TIPOS))
	tasa(R, d, t) = R.DR[DETECTOR[d], TIPO[t]]
end;

# ╔═╡ 75ce4692-44e0-4cdb-b671-eae38b0da3cc
begin
	const DESCRIPTORES = ["E", "pico", "ω", "A", "m", "H", "cruces", "‖S1‖", "‖S2‖", "‖S3‖", "‖S4‖"]
	"Descriptores de una ventana: energía, pico, longitud, área de Lévy, factor m, exponente de Hölder, cruces y normas por nivel."
	function descriptores(w, retardos)
	    x = normalizar(Float64.(w)); L = length(x); d = diff(x); dt = 1 / (L - 1)
	    m = (sum(x) - (x[1] + x[end]) / 2) * dt                              # ∫ x̃ dt, regla del trapecio
	    l = log.(retardos); y = [log(max(mean(abs, x[1+r:end] .- x[1:end-r]), 1e-12)) for r in retardos]
	    H = sum((l .- mean(l)) .* y) / sum(abs2, l .- mean(l))               # E|x(t+r) − x(t)| ∝ r^H
	    S = signatura4(x); n(r) = norm(S[r])
	    [sum(Float64, w), maximum(w), sum(hypot.(dt, d)), (x[1] + x[end]) / 2 - m, m, H, count(!=(0), diff(sign.(x .- mean(x)))), n(1:2), n(3:6), n(7:14), n(15:30)]
	end
	tabla_descriptores(W, retardos) = (D = Matrix{Float64}(undef, 11, size(W, 2)); Threads.@threads for i in axes(W, 2); D[:, i] = descriptores(W[:, i], retardos); end; D)
end;

# ╔═╡ 2a29dd19-ce12-4dd1-b235-96a56b02db7c
begin
	"Media de una matriz entre detectores en los bloques magnitud–magnitud, forma–forma y cruzado, sin la diagonal."
	function bloques(M)
	    c, s = 1:13, 14:25; fuera(r) = mean(M[i, j] for i in r, j in r if i != j)
	    (CC=fuera(c), SS=fuera(s), CS=mean(M[c, s]))
	end
	function cohen(a, b)
	    a = filter(isfinite, a); b = filter(isfinite, b); na, nb = length(a), length(b)
	    (mean(a) - mean(b)) / sqrt(((na - 1) * var(a) + (nb - 1) * var(b)) / (na + nb - 2))
	end
end;

# ╔═╡ 354c5cc4-9cfe-42e8-b3de-5727c9b7b4d6
begin
	const RETARDOS = Dict("diaria" => [1,2,3,4,6,8], "semanal" => [1,2,3,4,6,8,12], "mensual" => [1,2,3], "anual" => [1,2,3,4,6,8])
	"Caminos de cada escala a partir de las semanas W (medidor k, lunes h), ordenadas por medidor y fecha."
	function caminos(escala, W, k, h)
	    escala == "diaria" && return reshape(W, 24, :)
	    escala == "semanal" && return W
	    X = Vector{Float32}[]; n = size(W, 2)
	    if escala == "mensual"                         # 4 semanas consecutivas: 28 totales diarios
	        D = dropdims(sum(reshape(W, 24, 7, :); dims=1); dims=1); i = 1
	        while i + 3 <= n
	            k[i+3] == k[i] && h[i+3] - h[i] == 3 * 168 ? (push!(X, vec(D[:, i:i+3])); i += 4) : (i += 1)
	        end
	    else                                           # anual: los primeros 40 totales semanales de cada medidor
	        T = vec(sum(W; dims=1)); i = 1
	        while i <= n
	            j = searchsortedlast(k, k[i]); j - i >= 39 && push!(X, T[i:i+39]); i = j + 1
	        end
	    end
	    reduce(hcat, X)
	end
end;

# ╔═╡ 96c10060-d9ca-488c-8ea7-e8b1e97f569d
"Bloques de Jaccard y de lift, conjuntos exclusivos y d de Cohen, a partir de puntuaciones P y descriptores D."
function sin_inyeccion(P, D)
    A = P .> [quantile(r, 0.90) for r in eachrow(P)]; N = size(A, 2); J = jaccard(A); f = filas_bit(A)
    L = [dot(a, b) * N / (sum(a) * sum(b)) for a in f, b in f]
    vm = vec(sum(A[1:13, :]; dims=1)); vf = vec(sum(A[14:25, :]; dims=1))    # votos de cada familia
    conj = (magnitud=(vm .>= 6) .& (vf .== 0), forma=(vf .>= 6) .& (vm .== 0), consenso=(vm .>= 6) .& (vf .>= 6))
    (N=N, J=J, lift=bloques(L), frac=map(mean, conj), d=map(c -> [cohen(D[i, c], D[i, .!c]) for i in axes(D, 1)], conj),
     rho=[spearman(P[i, :], D[j, :]) for i in 1:25, j in axes(D, 1)])
end;

# ╔═╡ 1c09a0ac-4951-4a44-8129-5b6042771a8a
function replicar_escala(X, retardos; semilla=42, tope=12_000)
    size(X, 2) > tope && (X = X[:, randperm(MersenneTwister(semilla), size(X, 2))[1:tope]])
    puntuar, _ = ajustar(X; semilla=semilla + 1); sin_inyeccion(puntuar(X), tabla_descriptores(X, retardos))
end;

# ╔═╡ 9acf098c-f90c-4576-a8b1-ed69f76e3b75
md"""
## $(HTML("<a id='sC7'></a>"))C7. Comprobación de cada cifra del artículo

Cada lista `V_…` reúne las cifras de una sección. `verifica` recibe la vía, la descripción, la cifra del artículo tal como está escrita y el valor calculado.
"""

# ╔═╡ b0f73181-83f5-462d-93a3-7ffcc7aba709
V_conjuntoB = let
	con = DBInterface.connect(DuckDB.DB); B = ruta_sql(joinpath(PREVIO, "fase2_2017_2021", "intermedios")); t(n) = "read_parquet('$B/$n.parquet')"
	n(q) = first(first(DBInterface.execute(con, q))); d(q, a, v; tol=0.0) = verifica("dato", q, a, v; tol)
	DBInterface.execute(con, """CREATE TABLE apto AS SELECT m.* FROM $(t("medidor_mes")) m JOIN $(t("catalogo")) c USING (id_medidor) WHERE m.mes_apto AND c.tipo_usuario = 'regulado_residencial'""")
	DBInterface.execute(con, """CREATE TABLE final AS SELECT a.* FROM apto a JOIN (SELECT id_medidor, anio, mes FROM $(t("perfil_medidor_mes")) WHERE kwh_h IS NOT NULL
		GROUP BY ALL HAVING count(*) = 72) p USING (id_medidor, anio, mes)""")
	filas = n("SELECT count(*) FROM $(t("energia_dia"))"); validos = n("SELECT count(*) FROM $(t("energia_dia")) WHERE valido"); pares = n("SELECT count(*) FROM final"); med = n("SELECT count(DISTINCT id_medidor) FROM final")
	reactiva = n("""SELECT count(*) FROM final f JOIN (SELECT DISTINCT id_medidor, anio, mes FROM $(t("reactiva_mes"))) USING (id_medidor, anio, mes)""")
	[d("Medidores en el catálogo", "46518", n("SELECT count(*) FROM $(t("catalogo"))")), d("Operadores en el catálogo", "5", n("SELECT count(DISTINCT operador) FROM $(t("catalogo"))")),
	 d("Filas medidor–día", "3809197", filas), d("Días válidos", "1151511", validos), d("Días válidos (%)", "30.2", 100validos / filas),
	 d("Pares medidor–mes", "40592", n("SELECT count(*) FROM $(t("medidor_mes"))")), d("Pares con 20 días válidos", "37943", n("SELECT count(*) FROM $(t("medidor_mes")) WHERE mes_apto")),
	 d("Pares tras exigir perfil completo («depuración final»)", "35269", pares), d("Puntos de medición elegibles", "28053", med), d("Meses elegibles por punto", "1.26", pares / med),
	 d("Meses con pares elegibles", "39", n("SELECT count(DISTINCT ym) FROM final")), d("Operadores tras el filtro", "3", n("SELECT count(DISTINCT operador) FROM final")), d("Pares con energía reactiva (%)", "31.1", 100reactiva / pares)]
end;

# ╔═╡ 9fbbb557-c59d-4ad1-8185-fc264dfe1370
marcador(V_conjuntoB)

# ╔═╡ b5d039bd-ecb2-4258-ab78-f4ebd5ee8c72
V_ceguera = let
	rng = MersenneTwister(31); W = Float64.(muestra(rng, view(ventanas, :, 1:carga["ventanas"]["Enero"]), 7000)); base, nueva = signaturas(W[:, 1:6000]), W[:, 6001:7000]
	dets = [(n, f, r) for (r, n) in ((1:6, 2), (1:14, 3), (1:30, 4)) for f in (sigkernel(base[r, :], rng), sigmaha(base[r, :], rng))]
	puntos(X) = (S = signaturas(X); reduce(vcat, [reshape(f(S[r, :]), :, size(X, 2)) for (_, f, r) in dets]))
	P0 = puntos(nueva); difs, areas = Float64[], Float64[]
	for t in TIPOS[1:3]
		P = puntos(reduce(hcat, [anomalia(t, w, rng) for w in eachcol(nueva)]))
		append!(difs, maximum(abs.(P - P0); dims=2)); append!(areas, [auc(round.(P[i, :]; digits=6), round.(P0[i, :]; digits=6)) for i in 1:12])
	end
	afin32 = let x = Float32.(nueva); a, b = 0.1f0 .+ 3rand(rng, Float32, 1, 1000), 500rand(rng, Float32, 1, 1000)
		n32(M) = (m = minimum(M; dims=1); (M .- m) ./ max.(maximum(M; dims=1) .- m, 1f-12)); maximum(maximum(abs, signatura4(u) - signatura4(v)) for (u, v) in zip(eachcol(n32(x)), eachcol(n32(a .* x .+ b)))) end
	f3 = sigmaha(base, rng; ks=(3,)); dentro, fuera = vec(f3(base[:, 1:1000])), vec(f3(signaturas(nueva)))
	[cumple("exacta", "Combinaciones ciegas: área = ½ (el artículo cuenta 151 con 39 modelos)", "todas", "$(count(==(0.5), areas)) de 36, cambio máximo $(round(maximum(difs); sigdigits=1))", all(==(0.5), areas)),
	 cumple("exacta", "Invariancia afín con lecturas en precisión simple: error máximo", "1.2e-5", round(afin32; sigdigits=2), afin32 < 1e-3),
	 cumple("exacta", "Cota (k−1)/√k = 1.155 con k = 3, dentro de la base", "se cumple", "máximo $(r3(maximum(dentro))); fuera, mediana $(r3(median(fuera)))", maximum(dentro) <= 2 / √3 + 1e-9)]
end;

# ╔═╡ 13cf3b48-48e3-4bce-9d42-0d85dfd6b909
marcador(V_ceguera)

# ╔═╡ cf6d16dd-5126-4dc5-b252-d3f9dc1dc3c7
cercania = map(MODOS) do m
	d = abs.(publicado[m].DR - replica[m].DR); p = publicado[m].DR; n = publicado[m].M
	(; m, N=(publicado[m].N, replica[m].N), M=(n, replica[m].M), r=cor(vec(p), vec(replica[m].DR)), media=mean(d), maximo=maximum(d), azar=mean(sqrt.(2 .* p .* (1 .- p) ./ n) .* √(2 / π)))
end;

# ╔═╡ 0454ece2-c122-4f6f-9538-d093ac9b7c25
tabla(("Modo", "N igual", "M igual", "Correlación", "Diferencia media", "Diferencia esperada sólo por azar", "Diferencia máxima"),
	[(c.m, c.N[1] == c.N[2] ? "sí" : "no ($(c.N[1]) y $(c.N[2]))", c.M[1] == c.M[2] ? "sí" : "no", round(c.r; digits=4), r3(c.media), r3(c.azar), r3(c.maximo)) for c in cercania])

# ╔═╡ f9eaefc9-2b37-404b-bd86-5ee3ed1ba3a1
V_cercania = vcat([cumple("réplica", "$(c.m): mismo N y mismo M", "$(c.N[1]) y $(c.M[1])", "$(c.N[2]) y $(c.M[2])", c.N[1] == c.N[2] && c.M[1] == c.M[2]) for c in cercania],
	[cumple("réplica", "Correlación entre las 175 tasas publicadas y replicadas, peor de los 13 modos", "> 0.98", round(minimum(c.r for c in cercania); digits=4), minimum(c.r for c in cercania) > 0.98)]);

# ╔═╡ 0603dea7-edea-4f75-b14a-0591c6ef437f
resumen(V_cercania)

# ╔═╡ f40dcd11-dbb7-4b02-9f8b-2fcc322b567f
function calibracion(R)
	c = vec(R.DR[14:25, 1:3]); ee = sqrt(0.09 / R.M); (; ee, minimo=minimum(c), maximo=maximum(c), media=mean(c), z=maximum(abs, c .- 0.1) / ee)
end;

# ╔═╡ b58084b4-c1cd-4e7e-96d7-29f353a6559e
fuera_de_franja(X) = sum(count(abs.(X[m].DR[14:25, 1:3] .- 0.1) .> 3sqrt(0.09 / X[m].M)) for m in MODOS);

# ╔═╡ ddf0f258-e8ee-4135-b196-cc5ec8f47567
md"""
**Cómo leerla.** La franja gris es el intervalo de ±3 errores estándar alrededor de 0.10. Es más angosta en el año porque hay más ventanas. Los puntos son las 36 tasas de cada modo: casi todos caen dentro de la franja. Quedan fuera $(fuera_de_franja(publicado)) de las 468 tasas publicadas y $(fuera_de_franja(replica)) de las 468 de la réplica.
"""

# ╔═╡ 9e580e73-3840-463f-9b49-586861e789fe
V_calibracion = let
	art = (("annual", "0.0019", "0.096", "0.101", "0.0985", "2.37"), ("weekly_month", "0.0042", "0.096", "0.110", "0.1005", "2.38"), ("monthly_Octubre", "0.0049", "0.092", "0.110", "0.1013", "1.98"), ("monthly_Enero", "0.0063", "0.079", "0.119", "0.0976", "3.37"))
	V = []
	for (m, ee, a, b, c, z) in art
		p, r = calibracion(publicado[m]), calibracion(replica[m])
		push!(V, verifica("recálculo", "$m: error estándar", ee, p.ee), verifica("recálculo", "$m: mínimo", a, p.minimo), verifica("recálculo", "$m: máximo", b, p.maximo), verifica("recálculo", "$m: media", c, p.media),
			verifica("recálculo", "$m: |z| máximo", z, p.z), verifica("réplica", "$m: media", c, r.media; tol=0.01))
	end
	meses = [calibracion(publicado["monthly_$x"]).media for x in MESES]; meses_r = [calibracion(replica["monthly_$x"]).media for x in MESES]
	push!(V, verifica("recálculo", "Meses: media más baja", "0.094", minimum(meses)), verifica("recálculo", "Meses: media más alta", "0.102", maximum(meses)),
		verifica("réplica", "Meses: media más baja", "0.094", minimum(meses_r); tol=0.01), verifica("réplica", "Meses: media más alta", "0.102", maximum(meses_r); tol=0.01))
end;

# ╔═╡ d83cb672-c004-4b69-b98d-fd64e118d2ee
marcador(filter(v -> occursin("media", v.que) || occursin("|z|", v.que), V_calibracion))

# ╔═╡ a4cc8028-947a-4274-b22a-fa5595b2a24c
huellas = let
	L = [split(l, r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)") for l in readlines(joinpath(TESIS, "outputs", "series", "pares_series.csv"))]; h = findfirst(==("h0"), L[1])
	serie = Dict((parse(Int, l[1]), l[2]) => parse.(Float64, l[h:h+167]) for l in L[2:end]); ρ(a, b) = [norm(x - y) / norm(y) for (x, y) in zip(niveles(a), niveles(b))]
	Dict(t => begin
		D(tipo) = [(x = serie[(i, tipo)]; vcat(descriptores(x, RETARDOS["semanal"])[[3, 4, 5, 6, 11]], sum(x), maximum(x) / mean(x), std(x; corrected=false) / mean(x))) for i in 0:9]
		P = [ρ(signatura4(normalizar(serie[(i, t)])), signatura4(normalizar(serie[(i, "normal")]))) for i in 0:9]
		(media=vcat(mean(D(t)) ./ mean(D("normal")), mean(P)), sd4=std([p[4] for p in P]; corrected=false), area_por_medidor=[a[2] / w[2] for (a, w) in zip(D(t), D("normal"))])
	end for t in TIPOS)
end;

# ╔═╡ 722f7757-55ab-4524-91cd-d4f160f834b6
tabla(("Anomalía", "ω", "A", "m", "H", "‖S4‖", "E", "máx/media", "CV", "ρ1", "ρ2", "ρ3", "ρ4"), [vcat(t, r3.(huellas[t].media)) for t in TIPOS])

# ╔═╡ cd7e886e-520e-4e4d-bc6e-d6c139a8fedb
md"""
**Lectura.** Las tres primeras anomalías no tienen barras: ``\rho_k=0`` en todos los niveles. La escala no deja huella en la forma. En las otras cuatro, el desplazamiento crece con el nivel, lo que anticipa que los niveles altos detecten mejor (P4). El desfase horario conserva la energía (``E=1``) y aun así mueve la signatura más que ninguna otra (P5).

**Cuidado con el área de Lévy.** Puede ser positiva o negativa, y a veces es casi cero, así que dividir por ella es delicado. El «15 %» del desfase horario es un cociente de promedios: medidor por medidor, el cociente va de $(r3(minimum(huellas["FlipSchedule"].area_por_medidor))) a $(r3(maximum(huellas["FlipSchedule"].area_por_medidor))). La tabla ilustra mecanismos, no estima parámetros.

## $(HTML("<a id='s5.3'></a>"))5.3 Qué detecta cada familia (P4 y P5)

**Pregunta.** Con el mismo presupuesto de alertas, ¿quién encuentra qué?

**Se espera.** Que la forma quede en 0.10 en las tres anomalías de escala, que mejore con el nivel de la signatura y que detecte el desfase horario.
"""

# ╔═╡ c659fea1-4245-43c0-9a58-7dbf65b7c07a
V_huella = let
	col = ("ω", "A", "m", "H", "‖S4‖", "E", "máx/media", "CV", "ρ1", "ρ2", "ρ3", "ρ4")
	art = (("PartialBypass", "1.000 1.000 1.000 1.000 1.000 0.454 1.000 1.000 0 0 0 0"), ("SuddenDrop", "1.000 1.000 1.000 1.000 1.000 0.099 1.000 1.000 0 0 0 0"), ("Smoothing", "1.000 1.000 1.000 1.000 1.000 1.000 0.509 0.212 0 0 0 0"),
		("FlipSchedule", "1.010 0.154 1.001 0.985 1.117 1.000 1.000 1.000 0.26 0.65 0.92 1.22"), ("SpikeEvent", "0.510 0.025 0.445 1.022 0.670 1.111 2.056 1.692 0.13 0.28 0.41 0.55"),
		("FlatLine", "0.703 2.035 0.924 1.159 1.459 0.772 1.272 1.634 0.03 0.23 0.47 0.74"), ("SyntheticNoise", "1.212 0.792 1.034 0.668 0.859 0.992 1.060 1.122 0.07 0.20 0.29 0.35"))
	V = [verifica("recálculo", "$t: $c", a, v; tol=0.02) for (t, s) in art for (c, a, v) in zip(col, split(s), huellas[t].media)]
	push!(V, verifica("recálculo", "FlipSchedule: desviación típica de ρ4", "1.61", huellas["FlipSchedule"].sd4; tol=0.1))
end;

# ╔═╡ d025d2b2-39b4-4ab3-90ac-18a38d7856c7
marcador(vcat([cumple("recálculo", "Celdas de la tabla de huellas que coinciden en todos sus decimales", "85 de 85", "$(count(v -> v.estado == "exacto", V_huella)) de $(length(V_huella))", all(v.estado == "exacto" for v in V_huella))], filter(v -> v.estado != "exacto", V_huella)))

# ╔═╡ 5a0b5ff1-4870-4cd7-aa0f-5d795378b043
begin
	const VISIBLES = ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise"]
	dr_vis(R) = vec(mean(R.DR[:, [TIPO[t] for t in VISIBLES]]; dims=2))
	z2(a, b, n) = (p = (a + b) / 2; abs(a - b) / sqrt(2p * (1 - p) / n))
	"Las cifras del mapa que cita el texto, calculadas igual para lo publicado y para la réplica."
	function cifras_mapa(R, S)
		c, f = 1:13, 14:25; col(t) = R.DR[:, TIPO[t]]; F, P, K, X = col("FlatLine"), col("SpikeEvent"), col("FlipSchedule"), col("SyntheticNoise"); grupo = [DETECTOR[d] for d in ("KDE", "GMM", "HDBSCAN", "LOF", "OPTICS")]; sk = [DETECTOR["SigKernel_d$d"] for d in 2:4]
		["FlatLine: mejor de forma (SigMaHa_d4_k20)" => ("0.320", tasa(R, "SigMaHaKNN_d4_k20", "FlatLine")), "FlatLine: GMM" => ("0.205", tasa(R, "GMM", "FlatLine")), "FlatLine: densidad y agrupamiento salvo KMeans, mínimo" => ("0.186", minimum(F[grupo])),
		 "FlatLine: densidad y agrupamiento salvo KMeans, máximo" => ("0.205", maximum(F[grupo])), "FlatLine: RobustZMAD" => ("0.091", F[1]), "FlatLine: SigKernel, mínimo" => ("0.086", minimum(F[sk])), "FlatLine: SigKernel, máximo" => ("0.087", maximum(F[sk])),
		 "FlipSchedule: mejor de forma" => ("0.145", maximum(K[f])), "FlipSchedule: HDBSCAN" => ("0.288", tasa(R, "HDBSCAN", "FlipSchedule")), "SpikeEvent: RobustZMAD" => ("0.381", P[1]), "SpikeEvent: forma, mínimo" => ("0.030", minimum(P[f])),
		 "SpikeEvent: forma, máximo" => ("0.036", maximum(P[f])), "SyntheticNoise: máximo de todos" => ("0.152", maximum(X)), "DR visible, mejor de magnitud (año)" => ("0.221", maximum(dr_vis(R)[c])), "DR visible, mejor de forma (año)" => ("0.143", maximum(dr_vis(R)[f])),
		 "DR visible, mejor de magnitud (weekly_month)" => ("0.213", maximum(dr_vis(S)[c])), "DR visible, mejor de forma (weekly_month)" => ("0.157", maximum(dr_vis(S)[f]))]
	end
	profundidad(X) = sum(tasa(X[m], "SigMaHaKNN_d4_k$k", "FlatLine") > tasa(X[m], "SigMaHaKNN_d3_k$k", "FlatLine") > tasa(X[m], "SigMaHaKNN_d2_k$k", "FlatLine") for m in MODOS for k in (3, 10, 20))
	menor_z(R) = minimum(z2(maximum(R.DR[1:13, TIPO[t]]), maximum(R.DR[14:25, TIPO[t]]), R.M) for t in ("FlatLine", "FlipSchedule", "SpikeEvent"))
end;

# ╔═╡ 5ca9814c-efcd-4512-9d32-29f22d845eed
V_mapa = let
	V = [verifica("recálculo", q, a, v) for (q, (a, v)) in cifras_mapa(publicado["annual"], publicado["weekly_month"])]; append!(V, [verifica("réplica", q, a, v; tol=0.02) for (q, (a, v)) in cifras_mapa(replica["annual"], replica["weekly_month"])])
	push!(V, verifica("recálculo", "P4: casos con DR(d4) > DR(d3) > DR(d2) en FlatLine, de 39", "39", profundidad(publicado)), verifica("réplica", "P4: casos con DR(d4) > DR(d3) > DR(d2) en FlatLine, de 39", "39", profundidad(replica); tol=3),
		verifica("recálculo", "|z| más pequeño entre las mejores de cada familia", "29", menor_z(publicado["annual"])), verifica("réplica", "|z| más pequeño entre las mejores de cada familia", "29", menor_z(replica["annual"]); tol=0.15 * 29),
		cumple("réplica", "Los 13 de magnitud superan el azar en SpikeEvent", "13 de 13", "$(count(>(0.1), replica["annual"].DR[1:13, TIPO["SpikeEvent"]])) de 13", all(>(0.1), replica["annual"].DR[1:13, TIPO["SpikeEvent"]])))
end;

# ╔═╡ 178bad9d-da05-420b-a2d9-90101f81c3b2
marcador(V_mapa)

# ╔═╡ bc1bd0e9-e548-4183-b131-585853ef5080
energia_enero = let e = vec(sum(view(ventanas, :, columnas("monthly_Enero", indice)); dims=1)); p = vec(maximum(view(ventanas, :, columnas("monthly_Enero", indice)); dims=1)); (E=Float64.(e), pico=Float64.(p)) end;

# ╔═╡ a9c9d3b5-cfe5-43ec-8fb5-ac591b71b395
V_escala = let
	z = npzread(joinpath(MULTI, "crudo_semanal_Enero.npz"), ["descriptores"])["descriptores"]; panel = (E=Float64.(z[:, 19]), pico=Float64.(z[:, 21]))
	function reparto(via, (; E, pico), t)
		c = E .> 0; e = E[c]; l = log10.(e); med = median(e)
		[verifica(via, "Enero: décadas de energía entre los percentiles 1 y 99", "3.71", quantile(l, 0.99) - quantile(l, 0.01); tol=0.05t), verifica(via, "Enero: rango intercuartílico de log₁₀E", "0.42", quantile(l, 0.75) - quantile(l, 0.25); tol=0.02t),
		 verifica(via, "Percentil al que baja la mediana × 0.10", "5.0", 100mean(e .<= 0.10med); tol=0.5t), verifica(via, "Percentil al que baja la mediana × 0.45", "15.7", 100mean(e .<= 0.45med); tol=0.5t), verifica(via, "Semanas (%) con factor de pico mayor que 5", "46", 100mean(pico[c] ./ (e ./ 168) .> 5); tol=2t)]
	end
	clase(R, t) = mean(R.DR[1:13, TIPO[t]])
	vcat([verifica("recálculo", "$t: media de los 13 de magnitud", a, clase(publicado["annual"], t)) for (t, a) in (("SuddenDrop", "0.0021"), ("PartialBypass", "0.023"), ("Smoothing", "0.031"))],
		[verifica("réplica", "$t: media de los 13 de magnitud", a, clase(replica["annual"], t); tol=0.01) for (t, a) in (("SuddenDrop", "0.0021"), ("PartialBypass", "0.023"), ("Smoothing", "0.031"))],
		reparto("recálculo", panel, 0), reparto("réplica", energia_enero, 1))
end;

# ╔═╡ 66c0a749-1d89-49fb-8c6b-b305f798eacf
marcador(V_escala)

# ╔═╡ 0f8242b3-358d-4431-b840-a43c0b70e673
cambios = let
	D = joinpath(PREVIO, "fase1_2023", "intermedios"); E, C = Float64.(npzread(joinpath(D, "energia_mes.npy"))), npzread(joinpath(D, "cobertura_mes.npy")); dias = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]
	cambio(X) = [X[i, m+1] / X[i, m] - 1 for i in axes(X, 1), m in 1:10 if X[i, m] > 0 && C[i, m] >= 0.95 && C[i, m+1] >= 0.95]; (mes=cambio(E), dia=cambio(E ./ dias'))
end;

# ╔═╡ 77b81538-51fa-47ad-9397-d34c5626ef74
md"""
**Lectura.** El $(round(100mean(-0.7 .<= cambios.mes .<= -0.4); digits=1)) % de los cambios mensuales reales cae en la franja de una derivación. La comparación con el propio historial es, por tanto, una vía prometedora, pero su tasa de detección no se midió ni en el artículo ni aquí.

## $(HTML("<a id='s5.5'></a>"))5.5 El foso de Jaccard con anomalías inyectadas (P2 y P3)

**Pregunta.** ¿Se repiten las alertas de las dos familias?

**Cómo se mide.** Se calcula ``J`` entre cada par de los 25 detectores, sobre las ventanas alteradas. Resulta una matriz de ``25\times25``.
"""

# ╔═╡ f1fba30b-8e8f-49f1-ba48-dc51eefafbcd
V_historial = let
	q = 100 .* quantile(abs.(cambios.mes), (0.25, 0.5, 0.75))
	[verifica("recálculo", "Cambio mensual de un mismo medidor (%): mediana", "8.5", q[2]; tol=0.3), verifica("recálculo", "Cambio mensual (%): cuartil inferior", "3.8", q[1]; tol=0.3), verifica("recálculo", "Cambio mensual (%): cuartil superior", "17.2", q[3]; tol=0.5),
	 cumple("recálculo", "Mediana si se descuenta la duración de cada mes (28 a 31 días)", "no se informa", "$(round(100median(abs.(cambios.dia)); digits=1)) %", true)]
end;

# ╔═╡ 75b8f615-254d-4a36-aec2-6842b4927189
marcador(V_historial)

# ╔═╡ e0d2d278-6c0e-465c-807d-254e1f48730e
begin
	"Acierto del corte de Fiedler frente a la familia (entre los detectores con alguna alerta), segundo autovalor y modularidad de Newman."
	function espectro(J)
		W = J - Diagonal(J); d = vec(sum(W; dims=2)); s = ifelse.(d .> 0, d, 1.0); e = eigen(Symmetric(I - W ./ sqrt.(s * s'))); forma = 1:25 .> 13
		c = d .> 0; a = mean((e.vectors[c, 2] .> 0) .== forma[c]); misma = forma .== forma'; (acierto=max(a, 1 - a), λ2=e.values[2], Q=sum((W - d * d' ./ sum(d)) .* misma) / sum(d))
	end
	"Fila de la tabla de Jaccard: bloques, valor bajo independencia y cociente. J_ind se promedia sobre los 13 × 12 pares."
	function fila_jaccard(R, t)
		dr = t == "general" ? vec(mean(R.DR; dims=2)) : R.DR[:, TIPO[t]]; b = bloques(R.J[t]); ind = mean(jaccard_ind(x, y) for x in dr[1:13], y in dr[14:25])
		(; b.CC, b.SS, b.CS, ind, cociente=b.CS / ind, λ2=espectro(R.J[t]).λ2)
	end
	function calor(J, titulo; tope=0.8)
		p = heatmap(J - Diagonal(J), c=cgrad([:white, MAG]), clims=(0, tope), yflip=true, aspect_ratio=1, title=titulo, xticks=false, yticks=false, colorbar=false, lims=(0.5, 25.5))
		vline!(p, [13.5], c=FOR, lw=1.5, label=""); hline!(p, [13.5], c=FOR, lw=1.5, label="")
	end
end;

# ╔═╡ b937089e-c42e-43c9-abf0-fbe60f24b481
V_bloques = let
	resumen(X) = (e = [espectro(X[m].J[t]) for m in MODOS for t in vcat("general", TIPOS)]; (n=count(x -> x.acierto == 1, e), Q=extrema(x.Q for x in e), CS=extrema(bloques(X[m].J["general"]).CS for m in MODOS)))
	p, r = resumen(publicado), resumen(replica); D = publicado["annual"].DR[:, TIPO["SuddenDrop"]]; cota = mean(min(a, b) / max(a, b) for a in D[1:13], b in D[14:25])
	[verifica("recálculo", "Matrices (de 104) donde Fiedler recupera las familias (sin contar detectores aislados)", "104", p.n), verifica("réplica", "Matrices (de 104) donde Fiedler recupera las familias (sin contar detectores aislados)", "104", r.n; tol=6),
	 verifica("recálculo", "Modularidad mínima", "0.15", p.Q[1]), verifica("recálculo", "Modularidad máxima", "0.48", p.Q[2]), verifica("réplica", "Modularidad mínima", "0.15", r.Q[1]; tol=0.05), verifica("réplica", "Modularidad máxima", "0.48", r.Q[2]; tol=0.05),
	 verifica("recálculo", "Bloque cruzado general, mínimo de 13 modos", "0.080", p.CS[1]), verifica("recálculo", "Bloque cruzado general, máximo de 13 modos", "0.096", p.CS[2]), verifica("réplica", "Bloque cruzado general, mínimo de 13 modos", "0.080", r.CS[1]; tol=0.01), verifica("réplica", "Bloque cruzado general, máximo de 13 modos", "0.096", r.CS[2]; tol=0.01),
	 verifica("recálculo", "P3: cota de Fréchet media en SuddenDrop", "0.021", cota)]
end;

# ╔═╡ 67c4b13f-288a-42a6-b54a-bdb8928729de
marcador(V_bloques)

# ╔═╡ 47c73345-edda-4543-80e0-fa198f4654de
V_jaccard = let
	art = (("general", ".579 .383 .080 .058 1.38 .316", ""), ("FlatLine", ".538 .372 .106 .081 1.30 .395", "1.10 1.35"), ("FlipSchedule", ".584 .422 .136 .092 1.48 .462", "1.27 1.54"), ("SpikeEvent", ".624 .361 .029 .029 0.97 .129", "0.74 1.11"),
		("SyntheticNoise", ".568 .360 .083 .055 1.50 .337", "1.32 1.70"), ("SuddenDrop", ".392 .378 .009 .002 4.40 .048", "1.49 5.61"), ("PartialBypass", ".543 .378 .058 .019 3.12 .248", "2.24 3.92"), ("Smoothing", ".447 .379 .059 .023 2.59 .269", "2.43 3.47"))
	col = ("magnitud–magnitud", "forma–forma", "cruzado", "J_ind", "cociente J/J_ind", "λ₂"); V = []
	for (t, s, rango) in art
		append!(V, [verifica("recálculo", "$t: $c", a, v) for (c, a, v) in zip(col, split(s), values(fila_jaccard(publicado["annual"], t)))])
		append!(V, [verifica("réplica", "$t: $c", a, v; tol=occursin("cociente", c) ? 0.15parse(Float64, a) : 0.03) for (c, a, v) in zip(col, split(s), values(fila_jaccard(replica["annual"], t)))])
		isempty(rango) && continue
		q = [fila_jaccard(publicado[m], t).cociente for m in MODOS]; append!(V, [verifica("recálculo", "$t: cociente $n de los 13 modos", a, v) for (n, a, v) in zip(("mínimo", "máximo"), split(rango), extrema(q))])
	end
	V
end;

# ╔═╡ f871e6fe-8984-4f31-9988-d535e101bd1e
marcador(filter(v -> occursin("cociente J", v.que), V_jaccard))

# ╔═╡ b341838f-29e0-4cc3-852c-7059cc6f8632
begin
	corridas = vcat([(e, m) for e in ("diaria", "semanal", "mensual") for m in MESES], [("anual", "")]); nombre_corrida((e, m)) = isempty(m) ? e : "$(e)_$m"
	original = Dict(c => (z = npzread(joinpath(MULTI, "crudo_$(nombre_corrida(c)).npz"), ["puntajes", "descriptores"]); sin_inyeccion(Float64.(z["puntajes"]), permutedims(Float64.(z["descriptores"][:, [19, 21, 6, 5, 4, 9, 18, 11, 12, 13, 14]])))) for c in vcat(corridas, [("semanal", "agrupado")]))
end;

# ╔═╡ ad8c5b9f-08f7-4c25-9f80-e85f26a4aa6c
rehecho = let
	panel = Set(randperm(MersenneTwister(42), Int(maximum(indice[2, :])))[1:8000])
	Dict(map(corridas) do (e, m)
		r = guardado("escala_" * nombre_corrida((e, m))) do
			c = filter(j -> indice[2, j] in panel, isempty(m) ? axes(indice, 2) : columnas("monthly_$m", indice)); c = c[sortperm([(indice[2, j], indice[3, j]) for j in c])]
			replicar_escala(caminos(e, ventanas[:, c], indice[2, c], indice[3, c]), RETARDOS[e])
		end
		nt(d, ks) = NamedTuple{ks}(Tuple(d[string(k)] for k in ks)); ks = (:magnitud, :forma, :consenso)
		(e, m) => (N=r["N"], J=matriz(r["J"]), lift=nt(r["lift"], (:CC, :SS, :CS)), frac=nt(r["frac"], ks), d=map(lista, nt(r["d"], ks)), rho=matriz(r["rho"]))
	end)
end;

# ╔═╡ 0cc70143-16b0-47c2-be86-3acc8b96bc15
begin
	por_escala(X, f) = Dict(e => mean(f(X[c]) for c in corridas if c[1] == e) for e in ("diaria", "semanal", "mensual", "anual"))
	V_red = let V = []
		for (via, X, t) in (("recálculo", original, 0.0), ("réplica", rehecho, 1.0))
			J, L = por_escala(X, r -> bloques(r.J).CS), por_escala(X, r -> r.lift.CS); otras = ("semanal", "mensual", "anual")
			cc, ss = por_escala(X, r -> r.lift.CC), por_escala(X, r -> r.lift.SS); fam = vcat(collect(values(cc)), collect(values(ss))); s = [X[c] for c in corridas if c[1] == "semanal"]
			ac = [espectro(X[c].J).acierto for c in keys(X)]
			append!(V, [verifica(via, "Diaria: Jaccard cruzado", "0.052", J["diaria"]; tol=0.01t), verifica(via, "Diaria: lift cruzado", "0.99", L["diaria"]; tol=0.1t),
				verifica(via, "Semanal, mensual y anual: Jaccard cruzado mínimo", "0.082", minimum(J[e] for e in otras); tol=0.01t), verifica(via, "Semanal, mensual y anual: Jaccard cruzado máximo", "0.090", maximum(J[e] for e in otras); tol=0.01t),
				verifica(via, "Semanal, mensual y anual: lift cruzado mínimo", "1.5", minimum(L[e] for e in otras); tol=0.2t), verifica(via, "Semanal, mensual y anual: lift cruzado máximo", "1.6", maximum(L[e] for e in otras); tol=0.2t),
				verifica(via, "Lift dentro de cada familia, mínimo", "3.4", minimum(fam); tol=0.5t), verifica(via, "Lift dentro de cada familia, máximo", "6.3", maximum(fam); tol=0.5t),
				cumple(via, "Corridas donde Fiedler recupera las familias", "35 de 35", "$(count(==(1), ac)) de $(length(ac))", all(==(1), ac)),
				verifica(via, "Semanas marcadas solo por magnitud (%)", "6.3", 100mean(r.frac.magnitud for r in s); tol=1.0t), verifica(via, "Semanas marcadas solo por forma (%)", "6.1", 100mean(r.frac.forma for r in s); tol=1.0t), verifica(via, "Semanas marcadas por consenso (%)", "1.7", 100mean(r.frac.consenso for r in s); tol=0.5t)])
		end; V
	end
end;

# ╔═╡ 13752ba0-e16c-4545-8964-b93c83af10f6
marcador(V_red)

# ╔═╡ 6d3771ae-57e8-49de-94ea-44358ef8e3e0
V_cohen = let
	idx = [1, 2, 3, 4, 5, 6, 7, 11]; art = (magnitud="+1.29 +2.06 +0.04 −0.41 −0.09 +0.06 +0.04 −0.32", forma="−0.30 −0.58 +0.68 +0.95 +0.92 +0.41 +0.07 +2.15", consenso="+2.92 +1.71 −0.28 −0.23 +1.28 +1.82 −0.92 +1.95")
	[verifica(via, "$k: $(DESCRIPTORES[i])", a, mean(X[("semanal", m)].d[k][i] for m in MESES); tol) for (via, X, tol) in (("recálculo", original, 0.0), ("réplica", rehecho, 0.3)) for k in keys(art) for (i, a) in zip(idx, split(art[k]))]
end;

# ╔═╡ c9e9b52b-aa8d-458e-b974-b6c93e6f7f70
resumen(V_cohen)

# ╔═╡ 7e198af1-90a0-44fb-9890-5a51e318d878
rho24 = mean(MESES) do m
	z = npzread(joinpath(MULTI, "crudo_semanal_$m.npz"), ["puntajes", "descriptores"]); D = replace(z["descriptores"], NaN32 => 0f0)
	P, Q = [rangos(z["puntajes"][i, :]) for i in 1:25], [rangos(D[:, j]) for j in 1:24]; [std(q) == 0 ? 0.0 : cor(p, q) for p in P, q in Q]
end;

# ╔═╡ fec2fa99-7a0d-4051-9fa7-d88e7c581606
V_spearman = let V = []
	for (via, X, t) in (("recálculo", original, 0.0), ("réplica", rehecho, 1.0))
		# recálculo: los 24 descriptores del estudio (pico = 21, normas = 11 a 14); réplica: los 11 de este cuaderno (pico = 2, normas = 8 a 11)
		R = via == "réplica" ? mean(X[("semanal", m)].rho for m in MESES) : rho24; jp, normas = via == "réplica" ? (2, 8:11) : (21, 11:14)
		dom = [argmax(abs.(R[i, :])) for i in 1:25]; pico = [i for i in 1:13 if dom[i] == jp]; fm = [abs(R[i, dom[i]]) for i in 14:25]
		append!(V, [verifica(via, "Detectores de magnitud (de 13) cuya puntuación sigue sobre todo al pico", "11", length(pico); tol=2t), verifica(via, "Spearman con el pico, mínimo de esos detectores", "0.50", minimum(R[pico, jp]); tol=0.1t), verifica(via, "Spearman con el pico, máximo", "0.95", maximum(R[pico, jp]); tol=0.05t),
			verifica(via, "Detectores de forma (de 12) cuya puntuación sigue sobre todo a una norma de la signatura", "12", count(in(normas), dom[14:25]); tol=1t), verifica(via, "Spearman con esa norma, mínimo", "0.57", minimum(fm); tol=0.1t), verifica(via, "Spearman con esa norma, máximo", "0.82", maximum(fm); tol=0.1t)])
	end; V
end;

# ╔═╡ dc7efbcf-3a5c-4116-862c-47767c5c3710
marcador(V_spearman)

# ╔═╡ 98d210e9-84a0-4b86-aff8-92ec0c83dad4
begin
	meses_y_anio = vcat("monthly_" .* MESES, "annual"); fraccion(R) = min(1, 200_000 / R.N)
	recta(x, y) = (b = cov(x, y) / var(x); r = cor(x, y); n = length(x); t2 = r^2 * (n - 2) / (1 - r^2); (; b, r, p=beta_inc((n - 2) / 2, 0.5, (n - 2) / (n - 2 + t2))[1]))
	visible(R, d) = dr_vis(R)[DETECTOR[d]]; ventaja_k3(R) = (g = vec(mean(R.DR; dims=2)); maximum(g[14:25]) - maximum(g[1:13]))
	V_asimetria = let V = []
		for (via, X, t) in (("recálculo", publicado, 0.0), ("réplica", replica, 1.0))
			f = [fraccion(X[m]) for m in meses_y_anio]; y(d) = [visible(X[m], d) for m in meses_y_anio]; k3, k20, g = recta(f, y("SigMaHaKNN_d4_k3")), recta(f, y("SigMaHaKNN_d4_k20")), recta(f, y("GMM"))
			δ = [ventaja_k3(X["monthly_$m"]) for m in MESES]; ns = [X["monthly_$m"].N for m in MESES]; ρ = spearman(ns, δ); ruido = [tasa(X[m], "SigMaHaKNN_d4_k3", "SyntheticNoise") for m in meses_y_anio]; mejor = count(m -> argmax(vec(mean(X["monthly_$m"].DR; dims=2))) == DETECTOR["SigMaHaKNN_d4_k3"], MESES)
			append!(V, [verifica(via, "Fracción f, año", "0.057", f[12]), verifica(via, "Fracción f, mes con más ventanas", "0.38", minimum(f[1:11])), verifica(via, "Fracción f, mes con menos ventanas", "0.78", maximum(f[1:11])), verifica(via, "Cota superior del azar en el año", "0.106", 0.1 / (1 - f[12])),
				verifica(via, "Meses en que SigMaHa_d4_k3 es el mejor de los 25", "11", mejor; tol=1t), verifica(via, "Ventaja mensual mínima sobre el mejor de magnitud", "+0.006", minimum(δ); tol=0.015t), verifica(via, "Ventaja mensual máxima", "+0.085", maximum(δ); tol=0.015t), verifica(via, "Ventaja en el año", "−0.013", ventaja_k3(X["annual"]); tol=0.01t),
				verifica(via, "Spearman entre tamaño del mes y ventaja", "−0.83", ρ; tol=0.15t), verifica(via, "DR visible de k = 3 frente a f: correlación", "0.99", k3.r; tol=0.02t), verifica(via, "DR visible de k = 3 frente a f: pendiente", "0.23", k3.b; tol=0.03t),
				verifica(via, "Pendiente de k = 3 entre pendiente de k = 20", "10", k3.b / k20.b; tol=5.0), verifica(via, "GMM frente a f: correlación (sin relación)", "−0.23", g.r; tol=0.4t), verifica(via, "GMM frente a f: valor p", "0.46", g.p; tol=0.5t),
				verifica(via, "Ruido, k = 3, año", "0.092", ruido[12]; tol=0.02t), verifica(via, "Ruido, k = 3, meses: mínimo", "0.15", minimum(ruido[1:11]); tol=0.03t), verifica(via, "Ruido, k = 3, meses: máximo", "0.29", maximum(ruido[1:11]); tol=0.03t)])
		end; V
	end
end;

# ╔═╡ cb08c591-eda2-4cd3-860d-8e22042ab47f
marcador(V_asimetria)

# ╔═╡ 9dc8ccc8-e494-435b-99f7-d0f2b9e6484f
V_trayectoria = let
	X = Float64.(npzread(joinpath(MULTI, "crudo_anual.npz"), ["ventanas"])["ventanas"])
	function ρ4(α, w0)
		v = Vector{Float64}(undef, size(X, 1)); Threads.@threads for i in axes(X, 1)
			x = X[i, :]; y = copy(x); y[w0+1:end] .*= α; a, b = signatura4(normalizar(y))[15:30], signatura4(normalizar(x))[15:30]; v[i] = norm(a - b) / max(norm(b), 1e-12)
		end; mean(v)
	end
	[verifica("recálculo", "Trayectorias", "3000", size(X, 1)), cumple("recálculo", "ρ₄ si el escalón cubre todo el año (α = 0.45)", "0", round(ρ4(0.45, 0); sigdigits=1), ρ4(0.45, 0) < 1e-9), verifica("recálculo", "ρ₄ con α = 0.75 desde mitad de año", "0.53", ρ4(0.75, 20)),
	 verifica("recálculo", "ρ₄ con α = 0.45 desde mitad de año", "0.93", ρ4(0.45, 20)), verifica("recálculo", "ρ₄ con α = 0.45 desde el primer cuarto", "1.06", ρ4(0.45, 10)), verifica("recálculo", "ρ₄ con α = 0.10 desde mitad de año", "1.29", ρ4(0.10, 20))]
end;

# ╔═╡ ee3d0cf1-a925-4ae1-a918-6c11f5d5cb23
marcador(V_trayectoria)

# ╔═╡ dbc79afd-37e6-4cf1-abf4-0c010347aa62
V_discusion = let
	u = replica["annual"].union95["referencia"][1:13, 14:25]
	verificacion = let a = Dict{Tuple{String,String},Float64}(); for (k, r) in (("tab", TABLAS), ("ver", joinpath(TESIS, "outputs", "verificacion"))), l in split.(readlines(joinpath(r, "metricas_pu_monthly_Enero.csv"))[2:end], ','); a[(k, l[1])] = parse(Float64, l[3]); end; ([a[("tab", d)] for d in DETECTORES], [a[("ver", d)] for d in DETECTORES]) end
	[verifica("exacta", "Unión al 5 % + 5 %, lift 1.6", "0.096", 0.1 - 0.0025 * 1.6), verifica("exacta", "Unión al 5 % + 5 %, lift 1.0", "0.098", 0.1 - 0.0025 * 1.0; tol=0.001),
	 verifica("réplica", "Unión medida en la referencia: media de los 156 pares", "0.097", mean(u); tol=0.002),
	 verifica("exacta", "Tramo congelado: mínimo (%) de la energía del mes", "1.5", 100 * 0.9 * 12 / 744), verifica("exacta", "Tramo congelado: máximo (%) de la energía del mes", "7", 100 * 48 / 672),
	 verifica("recálculo", "Reejecución original de enero: diferencia máxima", "0.013", maximum(abs, verificacion[1] - verificacion[2])), verifica("recálculo", "Reejecución original de enero: correlación", "0.985", cor(verificacion...))]
end;

# ╔═╡ c060ec3d-2151-4c9d-8844-5dbbea7de192
marcador(V_discusion)

# ╔═╡ d2c0b35b-2368-452d-a042-af22882f4c3f
union_familias = let
	R = replica["annual"]; U = R.union95; cols = [TIPO[t] for t in VISIBLES]; filas = []
	mejor(rI, rJ) = argmax([i < j ? mean(U[t][i, j] for t in VISIBLES) : -1.0 for i in rI, j in rJ])
	for (n, i) in (("Un detector de magnitud", argmax(dr_vis(R)[1:13])), ("Un detector de forma", 13 + argmax(dr_vis(R)[14:25]))); push!(filas, vcat("$n: $(DETECTORES[i])", r3(R.AR[i]), r3.(R.DR[i, cols]), r3(dr_vis(R)[i]))); end
	for (n, rI, rJ) in (("Magnitud + magnitud", 1:13, 1:13), ("Forma + forma", 14:25, 14:25), ("Magnitud + forma", 1:13, 14:25))
		c = mejor(rI, rJ); i, j = rI[c[1]], rJ[c[2]]; v = [U[t][i, j] for t in VISIBLES]; push!(filas, vcat("$n: $(DETECTORES[i]) + $(DETECTORES[j])", r3(U["referencia"][i, j]), r3.(v), r3(mean(v))))
	end
	filas
end; tabla(vcat("Opción", "Alertas", VISIBLES, "Media"), union_familias)

# ╔═╡ c7a67574-e400-4ebc-9251-3511f44af8de
tabla(vcat("Opción", "Alertas", VISIBLES, "Media"), union_familias)

# ╔═╡ f34008e9-5d8c-43a4-90f4-ab4b1616ab98
repetidas = let
	vista = Dict{Tuple{Int32,Int32},Int}(); por_mes = zeros(Int, 11); iguales = 0
	for j in axes(indice, 2)
		c = (indice[2, j], indice[3, j]); a = get(vista, c, 0)
		a == 0 ? (vista[c] = j) : (por_mes[indice[1, j]] += 1; iguales += view(ventanas, :, a) == view(ventanas, :, j))
	end
	(distintas=length(vista), repetidas=size(indice, 2) - length(vista), por_mes, iguales)
end;

# ╔═╡ bab07f69-3478-40cb-b10d-3efac60500f6
tabla(("", "Valor"), [("Semanas del estudio", size(indice, 2)), ("Semanas distintas (medidor, lunes)", repetidas.distintas), ("Repetidas", "$(repetidas.repetidas) ($(round(100repetidas.repetidas / size(indice, 2); digits=1)) %)"),
	("De ellas, idénticas en sus 168 lecturas", repetidas.iguales), ("Repetidas que aporta el archivo de octubre", repetidas.por_mes[10]), ("Repetidas que aporta el archivo de noviembre", repetidas.por_mes[11])])

# ╔═╡ 276617e0-c568-425f-9190-9e1e364646cd
sin_repetir = let
	a, b = replica["annual"], replica["annual_sin_repetir"]; d = abs.(a.DR - b.DR); c(q, x, y) = (q, r3(x), r3(y), r3(abs(x - y))); fa, fb = fila_jaccard(a, "general"), fila_jaccard(b, "general")
	(dif_media=mean(d), dif_max=maximum(d), filas=vcat([("N", a.N, b.N, a.N - b.N)], [c(q, x[2], y[2]) for ((q, x), (_, y)) in zip(cifras_mapa(a, a)[1:15], cifras_mapa(b, b)[1:15])], [c("Jaccard cruzado general", fa.CS, fb.CS), c("Cociente J/J_ind general", fa.cociente, fb.cociente), c("Media de forma ante escala (azar = 0.10)", calibracion(a).media, calibracion(b).media)]))
end;

# ╔═╡ 0401121e-c377-4dfc-8832-0b467d41e7db
tabla(("Cifra", "Con repetidas", "Sin repetir", "Diferencia"), sin_repetir.filas)

# ╔═╡ 24cfde2d-c8b5-4d6f-aa6d-43bfebf43780
md"""
**Lectura.** La diferencia media entre las 175 tasas es $(r3(sin_repetir.dif_media)) y la máxima, $(r3(sin_repetir.dif_max)). Es el mismo tamaño que la diferencia entre la réplica y lo publicado ([Sección 5.0](#s5.0)). El bloque cruzado, el cociente con la independencia y la ceguera de la forma prácticamente no cambian: las conclusiones se mantienen.

## $(HTML("<a id='s7.2'></a>"))7.2 Cifras que ya se corrigieron en el artículo

El artículo se corrigió a partir de esta réplica. La columna «Artículo» de este cuaderno usa los valores nuevos.

| Tema | Decía | Dice ahora | Por qué |
|:--|:--|:--|:--|
| Media de calibración: año, `weekly_month`, octubre | 0.0986, 0.1006, 0.1012 | 0.0985, 0.1005, 0.1013 | Se habían promediado tasas ya redondeadas a tres decimales |
| Cociente ``J/J_{\mathrm{ind}}`` en los tipos visibles | de 1.0 a 1.5 en todos los modos | de 1.0 a 1.5 en el año; de 0.7 a 1.7 en los 13 modos | El intervalo sólo valía para el año |
| Cociente ``J/J_{\mathrm{ind}}`` en las anomalías de escala | de 2.2 a 5.2 | de 2.6 a 4.4 en el año; de 1.5 a 5.6 en los 13 modos | El mínimo real es el de SuddenDrop. Además, los cocientes usaban tasas redondeadas |
| Corte de Fiedler | 100 de 104 matrices | las 104, sin contar los detectores sin alertas | Las cuatro excepciones eran detectores con cero alertas, aislados en el grafo |
| Filas duplicadas | cerca de un 6 % | 20.1 % dentro de los archivos de un mes; 29.8 % entre todos | El 6 % venía de una muestra de 35 millones de filas |
| Semanas repetidas | no se mencionaban | 446 100, el 12.8 %, con su efecto medido | [Sección 7.1](#s7.1) |

## $(HTML("<a id='s7.3'></a>"))7.3 Sugerencias de redacción

Estas observaciones no cambian ninguna conclusión y **no se han aplicado** al artículo.
"""

# ╔═╡ 7c67d373-2cc4-4b2f-90ec-f1a172ed569b
otras = let
	filas = sum(values(carga["filas por año"])); f23 = carga["filas por año"]["2023"]; wm = columnas("weekly_month", indice); fuera = mean(j -> month(H0 + Hour(indice[3, j])) != indice[1, j], wm)
	por = Dict{Int32,Vector{Int32}}(); for j in axes(indice, 2); push!(get!(por, indice[2, j], Int32[]), indice[3, j]); end
	largas = [sort(v)[1:40] for v in values(por) if length(v) >= 40]; con_rep = mean(v -> length(unique(v)) < 40, largas); media_rep = mean(v -> 40 - length(unique(v)), largas)
	z = npzread(joinpath(MULTI, "crudo_anual.npz"), ["ventanas"])["ventanas"]; orig = mean(any(j -> r[j] == r[j-1] > 0, 2:40) for r in eachrow(z))      # en las trayectorias que guardó el estudio
	(dup_global=100 * (f23 - carga["horas distintas"]) / f23, dup_mes=100carga["repetidas en el mismo archivo mensual"] / filas, fuera=100fuera, con_rep=100con_rep, media_rep, orig=100orig)
end;

# ╔═╡ b668fd1f-4ea4-4a52-981b-7a435f837a19
V_datos = let
	anio = carga["filas por año"]; filas = sum(values(anio)); arch = filter(f -> startswith(f, "ACTIVE_"), readdir(CRUDOS)); d(q, a, v; tol=0.0) = verifica("dato", q, a, v; tol)
	por_mes = ["318349", "257228", "259349", "256808", "319617", "257118", "322121", "307120", "265554", "524741", "395389"]
	vcat([d("Archivos crudos", "115", length(arch)), d("Tamaño (GB)", "5.0", sum(f -> filesize(joinpath(CRUDOS, f)), arch) / 1e9; tol=0.4),
	 d("Filas de energía activa", "754952217", filas), d("Medidores", "67162", carga["medidores"]),
	 d("Cobertura (%): horas medidas / horas posibles", "97.9", 100carga["horas distintas"] / (carga["medidores"] * 334 * 24)),
	 d("Millones de filas fechadas en 2022", "3.74", anio["2022"] / 1e6), d("Filas con año inválido (1971–72)", "450", anio["1971"] + anio["1972"]),
	 d("Lecturas saturadas en 16 383 Wh", "6618", carga["saturadas"]), d("Semanas en total", "3483394", size(ventanas, 2)),
	 d("Filas repetidas dentro de los archivos de un mismo mes (%)", "20.1", otras.dup_mes), d("Filas repetidas entre todos los archivos (%)", "29.8", otras.dup_global),
	 d("Semanas repetidas entre archivos mensuales", "446100", repetidas.repetidas), d("Semanas repetidas (%)", "12.8", 100repetidas.repetidas / size(indice, 2)), d("Semanas distintas (medidor, lunes)", "3037294", repetidas.distintas)],
	 [d("Semanas de $(lowercase(m))", a, carga["ventanas"][m]) for (m, a) in zip(MESES, por_mes)],
	 let D = joinpath(PREVIO, "fase1_2023", "intermedios"); Q = npzread(joinpath(D, "reactiva_diaria.npy"))
		[verifica("recálculo", "Medidores con energía reactiva", "32620", count(any(isfinite, Q; dims=2)); tol=5), verifica("recálculo", "Cobertura de reactiva (%)", "46.4", 100JSON.parsefile(joinpath(D, "panel_meta.json"))["diagnostico"]["reactiva"]["cobertura_global"])]
	 end)
end;

# ╔═╡ a4ef161f-e519-4a44-b34a-fbe343f913bf
marcador(filter(v -> !startswith(v.que, "Semanas de "), V_datos))

# ╔═╡ cfd946d3-3be7-4906-8529-f1cfd2f91127
begin
	todas = vcat(V_chen, V_fisica, V_orden, V_paridad, V_umbral, V_ventaja, V_limite, V_velocidad, V_cotas, V_datos, V_conjuntoB, V_ceguera, V_cercania, V_calibracion, V_huella, V_mapa, V_escala, V_historial,
		V_jaccard, V_bloques, V_red, V_cohen, V_spearman, V_asimetria, V_trayectoria, V_discusion, V_sinmaterial)
	estados = ("exacto", "cercano", "se cumple", "difiere", "sin material"); vias = ("exacta", "simulación", "dato", "recálculo", "réplica", "—")
	resumen_global = tabla(vcat("Vía", marca.(estados)..., "Total"), vcat([vcat(v, [count(x -> x.via == v && x.estado == e, todas) for e in estados], count(x -> x.via == v, todas)) for v in vias],
		[vcat("<b>Total</b>", ["<b>$(count(x -> x.estado == e, todas))</b>" for e in estados], "<b>$(length(todas))</b>")]))
end;

# ╔═╡ b91e4160-ec12-4fbe-8b32-ee794f27be06
md"""
Cada semana se mira de dos maneras. Cada detector le pone una puntuación y marca el 10 % de semanas más raras. Después se hacen dos preguntas: qué anomalías encuentra cada familia y cuánto se repiten sus alertas.

### Símbolos

| Símbolo | Se lee | Significa |
|:--|:--|:--|
| ``w`` | ventana | una semana de consumo: 168 lecturas horarias |
| ``\tilde x`` | forma | la ventana reescalada entre 0 y 1 |
| ``s``, ``\tau`` | puntuación, umbral | qué tan rara es la ventana; valor desde el que se alerta |
| ``N``, ``M`` | tamaños | ventanas de referencia; ventanas alteradas por tipo de anomalía |
| ``\mathrm{AR}`` | tasa de alerta | fracción de ventanas de referencia marcadas (siempre 0.10) |
| ``\mathrm{DR}`` | tasa de detección | fracción de ventanas alteradas marcadas (0.10 equivale al azar) |
| ``S^{(k)}`` | nivel ``k`` de la signatura | ``2^k`` números que resumen el recorrido de la curva |
| ``\rho_k`` | desplazamiento | cuánto cambia el nivel ``k`` con una anomalía |
| ``J`` | Jaccard | alertas comunes entre alertas totales de dos detectores |
| ``J_{\mathrm{ind}}`` | Jaccard independiente | valor de ``J`` si los dos detectores no tuvieran relación |

### Cómo se contrasta cada cifra

| Vía | Qué significa |
|:---|:---|
| **exacta** | igualdad matemática evaluada con precisión de máquina |
| **simulación** | experimento aleatorio con semilla fija, programado aquí |
| **dato** | conteo directo sobre los archivos crudos |
| **recálculo** | la cifra se obtiene otra vez de las tablas y puntuaciones que guardó el estudio original |
| **réplica** | se repite todo el experimento desde los archivos crudos, con los 25 detectores reescritos en Julia |

La réplica no usa ni el código ni los números aleatorios del estudio original. Por eso no puede coincidir dígito a dígito: se verifica **por cercanía**, con una tolerancia escrita junto a cada cifra.

### Resultado global

$(resumen_global)

El detalle está en la [Sección 8](#s8) y las observaciones de coherencia, en la [Sección 7](#s7).
"""

# ╔═╡ 88cc934c-c8c9-4261-8109-62972d1534e6
md"""
| Tema | Qué dice el artículo | Qué se encontró | Sugerencia |
|:--|:--|:--|:--|
| `weekly_month` | «primera semana de cada mes» | En el $(round(otras.fuera; digits=1)) % de los casos el lunes cae en un mes anterior, porque se toma la primera semana de cada *archivo* mensual | Decir «primera semana de cada archivo mensual» |
| Trayectoria anual | «40 totales semanales» | El $(round(otras.con_rep; digits=1)) % de las trayectorias contiene alguna semana repetida (en promedio, $(round(otras.media_rep; digits=1)) de 40). También ocurre en las 3 000 trayectorias que guardó el estudio: el $(round(otras.orig; digits=1)) % tiene dos totales consecutivos idénticos | Aclararlo, o repetir la escala anual sin duplicados |
| Tramo congelado | «densidad y agrupamiento (0.186–0.205)» | KMeans, clasificado como agrupamiento, da 0.156 | Escribir 0.156–0.205 o excluir KMeans de forma explícita |
| Tabla de huellas | «cocientes alterada/original» | Son cocientes de promedios sobre los diez medidores | Decirlo en el título de la tabla |
| Energía de enero | «en enero» | Se calculó sobre 12 000 semanas del panel, sin las de consumo cero | Decirlo |
| OPTICS | «OPTICS» como detector de agrupamiento | Su puntuación ordena igual que la distancia al vecino más cercano en una muestra de 3 000 ventanas | Describirlo así en la tabla de detectores |
| Conjunto B | «depuración final» | Es exigir el perfil completo de 3 tipos de día × 24 h: reproduce 35 269 pares y 28 053 medidores | Nombrar el criterio |
| Cambio mensual | mediana de 8.5 % | Incluye la distinta duración de los meses; por día baja a la cifra de la [Sección 5.4](#s5.4) | Aclararlo |
| Orden en el nivel 3 | «el nivel 3 sí» cambia | Cambia salvo que el perfil esté equilibrado respecto al centro ([Sección 2.2](#s2.2)) | Añadir «en general» |
| Unión de dos detectores | alerta en 0.096–0.098 | Es una estimación con el lift medido al 10 %. La réplica la midió al 5 %: 0.094 de media | Decir que es una estimación, o dar «cerca de 0.094» |
| Último decimal | algunas cifras | Al recalcular con todos los decimales, $(count(x -> x.via == "recálculo" && x.estado == "cercano", todas)) cifras cambian muy poco, casi siempre una unidad del último decimal: son las marcadas ≈ en la columna «Tablas originales» del [Anexo E](#sE) | Opcional |
| Exactitud frente a DTW | «misma exactitud» | Se cumple con poco ruido; con ruido alto DTW acierta más ([Sección 2.3](#s2.3)) | Acotar la frase |

## $(HTML("<a id='s7.4'></a>"))7.4 Lo que no puede replicarse con el material disponible
"""

# ╔═╡ a4779b7b-758d-4580-9a90-1a417b144408
resumen_global

# ╔═╡ 34142ee5-359c-4847-8120-fdabe8f12c7b
marcador(filter(x -> any(y -> y.estado == "difiere" && y.que == x.que && y.articulo == x.articulo, todas), todas))

# ╔═╡ 5dbab133-841c-487f-bb01-8d6892675fa1
md"""
# $(HTML("<a id='sD'></a>"))Anexo D. Código de las figuras

Cada figura es una función sin argumentos. En el texto sólo aparece su llamada.
"""

# ╔═╡ 497c9cca-4469-457e-b18a-ebd401788e2d
fig_lectura() = let
	p = plot(xlims=(0, 10.6), ylims=(0, 3.6), axis=false, ticks=false, legend=false, size=(720, 260))
	function caja(x, y, a, l1, l2, c)
		plot!(p, Shape(x .+ [0, a, a, 0], y .+ [0, 0, 1, 1]), c=c, fillalpha=0.13, lc=c); annotate!(p, [(x + a / 2, y + 0.66, text(l1, 9)), (x + a / 2, y + 0.3, text(l2, 7, :gray30))])
	end
	caja(0.1, 1.3, 1.9, "Semana real", "168 lecturas en Wh", :gray50); caja(2.6, 2.3, 2.2, "Magnitud", "cuánto se consume", MAG); caja(2.6, 0.3, 2.2, "Forma", "curva 0–1 y su signatura", FOR)
	caja(5.4, 2.3, 1.9, "13 detectores", "de magnitud", MAG); caja(5.4, 0.3, 1.9, "12 detectores", "de forma", FOR); caja(7.9, 2.3, 2.6, "¿Detecta?", "tasa de detección DR", :seagreen); caja(7.9, 0.3, 2.6, "¿Coinciden?", "índice de Jaccard J", :seagreen)
	for (a, b, c, d) in ((2, 1.9, 2.6, 2.7), (2, 1.7, 2.6, 0.9), (4.8, 2.8, 5.4, 2.8), (4.8, 0.8, 5.4, 0.8), (7.3, 2.8, 7.9, 2.8), (7.3, 0.8, 7.9, 0.8), (7.3, 2.4, 7.9, 1.2), (7.3, 1.2, 7.9, 2.4)); plot!(p, [a, c], [b, d], arrow=true, c=:gray40); end
	p
end;

# ╔═╡ fd6aeda4-c769-45bd-a12c-bb9ec16045ec
fig_lectura()

# ╔═╡ 6b79b49a-91fe-4434-bca2-7671fa543246
fig_idea() = let
	w = semana(MersenneTwister(3)); t = 0:167
	p = plot(t, w, c=MAG, label="original", ylabel="Wh", title="Magnitud")
	plot!(p, t, 0.45w, c=:gray, label="con el 55 % desviado")
	q = plot(t, normalizar(w), c=FOR, lw=3, label="original", ylabel="entre 0 y 1", title="Forma", xlabel="hora de la semana")
	plot!(q, t, normalizar(0.45w), c=:black, ls=:dash, label="con el 55 % desviado (idéntica)")
	plot(p, q, layout=(2, 1), size=(680, 400))
end;

# ╔═╡ 2c395c72-bba3-48e8-a976-9046f7a8a49b
fig_idea()

# ╔═╡ 46abb405-5ec3-4633-84f4-1805d5e5011c
fig_umbral() = let
	x = -4:0.02:5; φ(x, μ) = exp(-(x - μ)^2 / 2) / √(2π); τ = cuantil_normal(0.9)
	P = map((("Ciega: nada cambia", 0.0), ("Detecta: la puntuación sube", 1.5), ("Anti-detecta: la puntuación baja", -1.2))) do (n, μ)
		p = plot(x, φ.(x, 0), c=:gray50, lw=2, label="de referencia", title="$n\nDR = $(r3(Φ(μ - τ)))", yticks=false, xlabel="puntuación", ylims=(0, 0.55)); z = τ:0.02:5
		plot!(p, z, φ.(z, μ), fillrange=0, fillalpha=0.35, c=:firebrick, lw=0, label=""); plot!(p, x, φ.(x, μ), c=:firebrick, lw=2, ls=μ == 0 ? :dash : :solid, label="alteradas"); vline!(p, [τ], c=:black, label="umbral")
	end
	plot(P..., layout=(1, 3), size=(720, 270), titlefontsize=8, legend=:topleft, legendfontsize=6, bottom_margin=4Plots.mm)
end;

# ╔═╡ 4942219e-862a-4ba7-9bbb-1d7e58631a74
fig_umbral()

# ╔═╡ 753c2cd9-3320-495d-9bfa-81a70491028c
fig_caminos() = let
	P = map((("Primero derecha, después arriba", [0, 1, 1], [0, 0, 1], MAG), ("Primero arriba, después derecha", [0, 0, 1], [0, 1, 1], FOR))) do (n, u, v, c)
		S = signatura4(u, v); p = plot([0, 1], [0, 1], fillrange=v[2], c=c, fillalpha=0.15, lw=0, label=""); plot!(p, [0, 1], [0, 1], c=:gray, ls=:dash, label="")
		plot!(p, u, v, c=c, lw=3, arrow=true, label="", xlabel="x", ylabel="y", title="$n\nSˣʸ = $(S[4]),  Sʸˣ = $(S[5]),  área = $((S[4] - S[5]) / 2)", xlims=(-0.1, 1.15), ylims=(-0.1, 1.15), aspect_ratio=1)
	end
	plot(P..., size=(680, 320), titlefontsize=8)
end;

# ╔═╡ ffbf0c07-e6dc-44b4-8d28-dccc1c9d99e3
fig_caminos()

# ╔═╡ d585cdd2-05b6-422d-a0c3-363b290baabc
fig_treinta() = let
	a, b = semana(MersenneTwister(3)), semana(MersenneTwister(12)); peso = vcat(fill(1, 2), fill(2, 4), fill(6, 8), fill(24, 16)); s(w) = signatura4(normalizar(w)) .* peso
	p = plot(xlabel="los 30 términos, agrupados por nivel", ylabel="valor (× k!)", title="La misma forma da la misma huella", legend=:outertop, legend_columns=3, size=(700, 340), xticks=([1.5, 4.5, 10.5, 22.5], ["nivel 1", "nivel 2", "nivel 3", "nivel 4"]))
	vline!(p, [2.5, 6.5, 14.5], c=:gray80, label=""); scatter!(p, 1:30, s(a), c=MAG, ms=7, msw=0, label="semana A"); scatter!(p, 1:30, s(0.45a), c=:gold, msc=:gold, ms=3, label="semana A con el 55 % desviado"); scatter!(p, 1:30, s(b), c=FOR, m=:diamond, ms=5, msw=0, label="semana B")
end;

# ╔═╡ fa8e6a50-2e04-45db-b12d-9e5843af0f22
fig_treinta()

# ╔═╡ 296f29c3-e6a0-40f5-befa-31b7af8c60a8
fig_area() = let
	h = 0:23; t = range(0, 1; length=24); casos = (("Pico corto", @. 0.1 + exp(-((h - 19) / 1.5)^2)), ("Consumo sostenido", @. 1 - 0.9exp(-((h - 4) / 2.0)^2)))
	P = map(casos) do (n, w)
		x = normalizar(w); S = signatura4(x); c = @. x[1] + (x[end] - x[1]) * t; m = S[5] + x[1]
		p = plot(t, c, fillrange=x, fillalpha=0.25, c=FOR, lw=0, label="área de Lévy (con signo)"); plot!(p, t, x, c=FOR, lw=2, label="forma x̃"); plot!(p, t, c, c=:black, ls=:dash, label="recta inicio–final")
		hline!(p, [m], c=MAG, ls=:dot, lw=2, label="altura media m", title="$n: m = $(r3(m)), A = $(r3((S[4] - S[5]) / 2))", xlabel="tiempo (un día)", ylims=(-0.05, 1.5))
	end
	plot(P..., size=(720, 300), titlefontsize=9, legendfontsize=6, legend=:topleft, bottom_margin=4Plots.mm)
end;

# ╔═╡ 49193a46-7d7d-4311-b693-af4a36d679cb
fig_area()

# ╔═╡ 9c6558f5-2cca-44b6-9e22-c3410fb8a8f2
fig_reconstruccion() = let
	x = normalizar(semana(MersenneTwister(8))[1:24]); v = range(0, 1; length=24)
	p = plot(0:23, x, c=:black, lw=2, label="día original", xlabel="hora", ylabel="x̃", title="Reconstrucción con los momentos que contiene la signatura")
	for (n, c) in ((4, FOR), (10, :seagreen), (20, MAG))
		B = Matrix(qr([(2s - 1)^j for s in v, j in 0:n-2]).Q)        # base ortonormal de polinomios de grado ≤ n−2
		plot!(p, 0:23, B * (B' * x), c=c, label="nivel $n (error $(r3(norm(x - B * (B' * x)) / norm(x))))")
	end
	p
end;

# ╔═╡ cd4c4609-1c97-4146-acc9-8569e6104d78
fig_reconstruccion()

# ╔═╡ 4a92a8fe-308c-42d6-b2cb-e77d8afbe818
fig_inverso() = let
	h = 0:24; x = normalizar(@. exp(-((h - 19) / 2.5)^2) + 0.3exp(-((h - 7) / 1.5)^2)); x[end] = x[1]; d = signatura4(x)[1:14] - signatura4(reverse(x))[1:14]; pal = ["t", "x", "tt", "tx", "xt", "xx", "ttt", "ttx", "txt", "txx", "xtt", "xtx", "xxt", "xxx"]
	p = plot(h, x, c=FOR, lw=2, label="día", title="Un día y su inverso", xlabel="hora"); plot!(p, h, reverse(x), c=:gray, lw=2, ls=:dash, label="al revés", legend=:top)
	q = bar(1:14, d, c=vcat(fill(MAG, 6), fill(FOR, 8)), lw=0, label="", title="Diferencia término a término", xticks=(1:14, pal), xrotation=60, xlabel="niveles 1 y 2 (iguales) | nivel 3 (distinto)"); vline!(q, [6.5], c=:black, ls=:dash, label="")
	plot(p, q, size=(720, 290), bottom_margin=7Plots.mm)
end;

# ╔═╡ 3af71ec2-b86f-4e17-98a1-a298b1bb585c
fig_inverso()

# ╔═╡ e9c2ad0e-75ca-4f88-9c45-a47cb39ca660
fig_giro() = let
	acum(X, Y) = vcat(0.0, cumsum((X[1:end-1] .* diff(Y) .- Y[1:end-1] .* diff(X)) ./ 2)); r(a, s) = difusion(parabola, a, 40.0, MersenneTwister(s)); c = Dict(2.0 => MAG, -2.0 => FOR)
	cam(a, n) = (Z = r(a, 7); plot(Z[1][1:400], Z[2][1:400], c=c[a], lw=1, label="", title=n, aspect_ratio=1, xlabel="posición X", ylabel="posición Y"))
	h = plot(title="Histograma de X: iguales", yticks=false); for a in (2.0, -2.0); stephist!(h, reduce(vcat, [r(a, s)[1] for s in 1:60]), bins=-4:0.2:4, normalize=:pdf, c=c[a], lw=2, label=a > 0 ? "giro +" : "giro −"); end
	A = plot(title="Área acumulada: signos opuestos", xlabel="tiempo", legend=:topleft); for a in (2.0, -2.0), s in 1:6; plot!(A, 0:0.02:39.98, acum(r(a, s)...), c=c[a], label=s == 1 ? (a > 0 ? "giro +" : "giro −") : ""); end
	plot(cam(2.0, "Giro antihorario"), cam(-2.0, "Giro horario"), h, A, layout=(2, 2), size=(700, 560), titlefontsize=9)
end;

# ╔═╡ 4154d263-c1aa-44e3-999c-b3196087cb78
fig_giro()

# ╔═╡ e6ec57a1-8de1-4285-831a-17ded203269b
fig_paridad() = let
	p = plot(ylabel="área bajo la curva ROC", ylims=(0.4, 1.03), xticks=(1:3, [c.nombre for c in paridad]), title="Distinguir un giro de su inverso", legend=:right)
	for (i, c) in enumerate(paridad)
		scatter!(p, i .+ range(-0.25, 0.25; length=12), c.auc[1:12], c=MAG, label=i == 1 ? "12 rasgos pares" : ""); scatter!(p, [i], [c.auc[13]], c=FOR, ms=8, m=:diamond, label=i == 1 ? "área de Lévy (impar)" : "")
	end
	hline!(p, [0.5], c=:gray, ls=:dash, label="azar")
end;

# ╔═╡ 359756ef-e3ff-49af-b4e4-fed474a74288
fig_paridad()

# ╔═╡ 0b899c42-138e-4535-9f39-d52cf71bd1c4
fig_umbral_giro() = let
	p = plot(xscale=:log10, yscale=:log10, xlabel="largo de la ventana T", ylabel="giro detectable", title="El umbral baja como 1/√T", xticks=([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"]), yticks=([0.1, 0.2, 0.4], ["0.1", "0.2", "0.4"]))
	for (u, c) in zip(umbral_giro, (MAG, FOR)); plot!(p, u.Ts, u.a75, m=:circle, c=c, label="$(u.nombre): pendiente $(round(u.pend; digits=2))"); end
	T = umbral_giro[1].Ts; plot!(p, T, umbral_giro[1].a75[1] .* sqrt.(T[1] ./ T), c=:gray, ls=:dash, label="pendiente −0.5")
end;

# ╔═╡ 1e108858-11cd-47ce-9a47-cd23b4004dad
fig_umbral_giro()

# ╔═╡ e7e8f24f-5532-4742-9257-61ec9751eea6
fig_esquina() = let
	rng = MersenneTwister(2); n = 1500; q = cuantil_normal(0.9); x, e = randn(rng, n), randn(rng, n); o = (; ms=1.6, msw=0, label="")
	P = map((0.0, 0.5, 0.95)) do ρ
		y = ρ .* x .+ √(1 - ρ^2) .* e; A, B = x .> q, y .> q; u, d = xor.(A, B), A .& B
		p = scatter(x, y; c=:gray80, title="correlación $ρ\nJ = $(r3(jaccard_limite(ρ, 0.1)))", xlabel="puntuación A", ylabel=ρ == 0 ? "puntuación B" : "", aspect_ratio=1, lims=(-3.6, 3.6), o...)
		scatter!(p, x[u], y[u]; c=:goldenrod, o...); scatter!(p, x[d], y[d]; c=:firebrick, o...); vline!(p, [q], c=:black, label=""); hline!(p, [q], c=:black, label="")
	end
	ρs = 0:0.01:0.99; k = plot(ρs, jaccard_limite.(ρs, 0.1), c=:firebrick, lw=2, label="Jaccard límite, 10 % y 10 %", xlabel="correlación entre las dos puntuaciones", ylabel="J", legend=:topleft); hline!(k, [jaccard_ind(0.1, 0.1)], c=:gray, ls=:dash, label="independencia: 0.053")
	plot(P..., k, layout=@layout([a b c; d{0.42h}]), size=(720, 520), titlefontsize=9)
end;

# ╔═╡ a2dcbba2-257a-41b0-bdd8-445eea68d4a7
fig_esquina()

# ╔═╡ 8a9023af-636d-4b0c-b5a0-74c96390ea54
fig_velocidad() = let
	p = plot(xscale=:log10, yscale=:log10, xlabel="número de ventanas N", ylabel="error típico de J", title="El error baja como 1/√N", xticks=(velocidad[1].Ns, string.(velocidad[1].Ns)), yticks=([0.01, 0.02, 0.04], ["0.01", "0.02", "0.04"]), legend=:bottomleft)
	for (v, c) in zip(velocidad, (MAG, FOR)); plot!(p, v.Ns, v.ecm, m=:circle, c=c, label="$(v.nombre): pendiente $(round(v.pend; digits=2))"); end
	N = velocidad[1].Ns; plot!(p, N, 0.9velocidad[1].ecm[1] .* sqrt.(N[1] ./ N), c=:gray, ls=:dash, label="pendiente −0.5")
	q = bar(["muestreo suelto", "por bloques"], 100 .* cobertura, c=[:gray70, :seagreen], lw=0, label="", ylims=(70, 100), title="Intervalos del 95 % que aciertan (%)"); hline!(q, [95], c=:black, ls=:dash, label="ideal: 95", legend=:topleft); plot(p, q, size=(720, 300), titlefontsize=9, bottom_margin=4Plots.mm)
end;

# ╔═╡ 9ffe67df-018c-438b-af0b-caab8ea29d1a
fig_velocidad()

# ╔═╡ b370fc93-474b-44fe-bb98-8b8954818b24
fig_frechet() = let
	a = 10 .^ (-3:0.01:0); b = 0.1; p = plot(a, min.(a, b) ./ max.(a, b), fillrange=max.(a .+ b .- 1, 0) ./ min.(1, a .+ b), fillalpha=0.15, c=MAG, lw=0, label="valores posibles de J", xscale=:log10, xlabel="fracción a que marca el otro detector", ylabel="J", title="Un detector marca el 10 %; ¿cuánto puede valer J?", xticks=([0.001, 0.002, 0.01, 0.023, 0.1, 1], ["0.001", "0.002", "0.01", "0.023", "0.1", "1"]), legend=:topleft)
	plot!(p, a, min.(a, b) ./ max.(a, b), c=MAG, lw=2, label="máximo (Fréchet)"); plot!(p, a, jaccard_ind.(a, b), c=:gray, ls=:dash, lw=2, label="independencia"); vline!(p, [0.002, 0.023], c=:firebrick, ls=:dot, label="caída (0.002) y derivación (0.023)")
end;

# ╔═╡ 26589071-bdc4-494f-bb32-8312168c0287
fig_frechet()

# ╔═╡ 59345f45-4f59-4b52-960c-d503107d900e
fig_medidor() = let
	rng = MersenneTwister(3); X = reshape(semana(rng), 24, 7); X = reduce(hcat, [X .* exp.(0.35 .* randn(rng, 24, 7)) .* (1 + 0.25sin(2π * s / 44)) for s in 1:44])
	heatmap(1:size(X, 2), 0:23, X, c=cgrad([:white, FOR, MAG]), clims=(0, quantile(vec(X), 0.99)), xlabel="día (44 semanas consecutivas)", ylabel="hora", title="Consumo horario de un hogar simulado (Wh)", size=(700, 280), yticks=0:6:23, bottom_margin=4Plots.mm)
end;

# ╔═╡ 200c50f7-f1fa-477e-9a81-c2836bc962b7
fig_medidor()

# ╔═╡ 52dcb530-00af-4ec0-8574-d909e833243c
ejemplo = round.(semana(MersenneTwister(3)));                      # semana simulada: la edición pública no dibuja medidores reales

# ╔═╡ f128d331-c394-4474-a4ad-00fc34df248d
fig_semanas() = let
	t = [carga["ventanas"][m] for m in MESES] ./ 1000; r = repetidas.por_mes ./ 1000
	p = bar(1:11, t, c=MAG, lw=0, label="semanas del archivo", xticks=(1:11, first.(MESES, 3)), ylabel="miles de semanas", title="Semanas por archivo mensual", legend=:topleft, size=(700, 300)); bar!(p, 1:11, r, c=:goldenrod, fillstyle=:/, lw=0, label="ya incluidas en otro archivo")
end;

# ╔═╡ 426daf99-1bf1-4d6c-a88e-e70da0fee0be
fig_semanas()

# ╔═╡ 77ac07a4-a0f3-4cb2-85c4-aababea82958
fig_anomalias() = let
	w = ejemplo
	P = reduce(vcat, map(TIPOS) do t
		a = anomalia(t, w, MersenneTwister(1)); c = t in TIPOS[1:3] ? MAG : FOR; o = (; label="", xticks=0:24:168, tickfontsize=6)
		p = plot(w; c=:gray70, title="$t: en Wh", o...); plot!(p, a; c, label=""); q = plot(normalizar(w); c=:gray70, title="$t: su forma", ylims=(-0.05, 1.05), o...); plot!(q, normalizar(a); c, label=""); [p, q]
	end)
	plot(P..., layout=(7, 2), size=(720, 860), titlefontsize=8)
end;

# ╔═╡ e90f3772-9819-4580-8120-1c5d3d3ff26b
fig_anomalias()

# ╔═╡ f71e14e1-a4e9-4c78-ab3f-9564baf37ab9
fig_representaciones() = let
	W = Float64.(muestra(MersenneTwister(1), view(ventanas, :, 1:carga["ventanas"]["Enero"]), 5000)); w = reshape(ejemplo, :, 1); v = Vistas(W)(w); o = (; label="", tickfontsize=6)
	P = [plot(w; c=:gray40, title="Semana simulada (Wh)", o...), plot(v.aug[1:168]; c=MAG, title="aug: escalada por columna", o...), bar(vec(v.pca); c=MAG, lw=0, title="pca: 10 componentes", o...),
		plot(w; c=:gray40, title="Semana simulada (Wh)", o...), plot(normalizar(vec(w)); c=FOR, title="Forma: entre 0 y 1", o...), bar(vec(v.sig4) .* vcat(fill(1, 2), fill(2, 4), fill(6, 8), fill(24, 16)); c=FOR, lw=0, title="sig4: 30 términos (× k!)", o...)]
	plot(P..., layout=(2, 3), size=(720, 330), titlefontsize=8)
end;

# ╔═╡ 2d982b23-0764-43e7-9061-9e6d101c9602
fig_representaciones()

# ╔═╡ 8b688f19-e843-4ac1-95a4-82f49cdd79a8
fig_detectores() = let
	rng = MersenneTwister(4); nube(a, b) = hcat([0.5, 0.5] .* randn(rng, 2, a), [3.0, 1.5] .+ [0.35, 0.9] .* randn(rng, 2, b)); X, X2 = nube(350, 250), nube(1400, 1000); g = h = -2.5:0.12:5; Q = reduce(hcat, [[a, b] for b in h for a in g])
	F = ("RobustZMAD" => zmad(X), "PCAT2Q" => t2(X), "KDE" => kde(X, rng), "GMM" => gmm(X, rng), "KMeans" => kmeansdet(X, rng), "OPTICS (vecino más cercano)" => opticsdet(X, rng), "IForest" => bosque(X, rng), "OCSVM" => ocsvm(X, rng), "SigMaHaKNN, k = 20" => (f = sigmaha(X, rng; ks=(20,)); Z -> vec(f(Z))))
	P = map(collect(F)) do (n, f)
		z = reshape(f(Q) .> quantile(vec(f(X2)), 0.9), length(g), length(h))'
		p = heatmap(g, h, Float64.(z), c=cgrad([:white, colorant"#f2c4bf"]), clims=(0, 1), colorbar=false, title=n, ticks=false); scatter!(p, X[1, :], X[2, :], c=:gray30, ms=1.2, msw=0, label="", lims=(-2.5, 5))
	end
	plot(P..., layout=(3, 3), size=(700, 640), titlefontsize=8)
end;

# ╔═╡ f2847485-e5fd-4a20-8163-b31b24fa6f9a
fig_detectores()

# ╔═╡ 94194327-ef33-4b6a-965b-d8ff037e1d8f
fig_cercania() = let
	paneles = map((("annual", "Año completo"), ("monthly_Enero", "Enero"))) do (m, nombre)
		a, b = publicado[m].DR, replica[m].DR
		p = plot([0, 0.45], [0, 0.45], c=:gray, ls=:dash, label="", xlabel="publicado", ylabel="réplica en Julia", title="$nombre: r = $(round(cor(vec(a), vec(b)); digits=4))", aspect_ratio=1, legend=:topleft)
		scatter!(p, vec(a[1:13, :]), vec(b[1:13, :]), c=MAG, ms=3, msw=0, label="magnitud"); scatter!(p, vec(a[14:25, :]), vec(b[14:25, :]), c=FOR, ms=3, msw=0, label="forma")
	end
	plot(paneles..., size=(680, 340))
end;

# ╔═╡ 5ec432ec-0e3e-4089-99e6-6cae1898fc59
fig_cercania()

# ╔═╡ 7478de4c-ed47-43d9-91a6-9f55ea9b97d9
fig_calibracion() = let
	p = plot(title="Tasas de forma ante anomalías de escala (publicado y réplica)", ylabel="DR", xticks=(1:13, replace.(MODOS, "monthly_" => "")), xrotation=45, legend=:outertop, legend_columns=3, size=(700, 380), bottom_margin=8Plots.mm)
	for (i, m) in enumerate(MODOS)
		ee = sqrt(0.09 / publicado[m].M); plot!(p, [i, i], [0.1 - 3ee, 0.1 + 3ee], c=:gray80, lw=14, label=i == 1 ? "0.10 ± 3 e.e." : "")
		scatter!(p, fill(i - 0.12, 36), vec(publicado[m].DR[14:25, 1:3]), c=:black, ms=2, msw=0, label=i == 1 ? "publicado" : ""); scatter!(p, fill(i + 0.12, 36), vec(replica[m].DR[14:25, 1:3]), c=FOR, ms=2, msw=0, label=i == 1 ? "réplica" : "")
	end
	p
end;

# ╔═╡ e4ddf7d8-f590-4bca-ac94-941738861f99
fig_calibracion()

# ╔═╡ 7e91f320-74b8-4b8a-ad8a-27a6f30582f7
fig_huella() = let
	p = plot(ylabel="desplazamiento ρₖ", title="Cuánto mueve cada anomalía a cada nivel de la signatura", xticks=(1:7, TIPOS), xtickfontsize=7, legend=:topright, size=(720, 300), bottom_margin=3Plots.mm)
	for k in 1:4; bar!(p, (1:7) .+ 0.2(k - 2.5), [huellas[t].media[8+k] for t in TIPOS], bar_width=0.19, lw=0, c=cgrad([:navajowhite, FOR])[k / 4], label="nivel $k"); end; p
end;

# ╔═╡ 264cbf1e-bec6-47ec-a62f-ac81c9c7168d
fig_huella()

# ╔═╡ 9bb2b158-1439-4627-8d27-3fcb1eeced72
function mapa(R, titulo)
	orden = ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise", "SuddenDrop", "PartialBypass", "Smoothing"]; M = [tasa(R, d, t) for t in orden, d in DETECTORES]
	color = cgrad([colorant"#b3261e", colorant"#f7f7f7", colorant"#1f5fa8"], [0, 0.1 / 0.4, 1])
	p = heatmap(M, c=color, clims=(0, 0.4), yflip=true, xticks=(1:25, replace.(DETECTORES, "SigMaHaKNN" => "SigMaHa")), xrotation=60, yticks=(1:7, orden), title=titulo, tickfontsize=7)
	annotate!(p, [(j, i, text(rpad(string(round(M[i, j]; digits=2)), 4, '0')[2:4], 5, M[i, j] > 0.28 ? :white : :black)) for i in 1:7 for j in 1:25]); vline!(p, [13.5], c=:black, lw=2, label=""); hline!(p, [4.5], c=:black, label="")
end;

# ╔═╡ c67425f4-171c-41c2-8ad7-fffc2d634ede
fig_mapas() = plot(mapa(publicado["annual"], "Publicado, año completo (0.10 = azar; línea vertical: magnitud | forma)"), mapa(replica["annual"], "Réplica en Julia"), layout=(2, 1), size=(720, 640), bottom_margin=6Plots.mm);

# ╔═╡ 1ff2b2bf-a93e-4fc8-8ed2-86679d0af0a0
fig_mapas()

# ╔═╡ b93249f0-08d1-495b-9dc1-1a23ae8aa125
fig_mejores() = let
	orden = ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise", "PartialBypass", "SuddenDrop", "Smoothing"]; m(R, r) = [maximum(R.DR[r, TIPO[t]]) for t in orden]; A, B = publicado["annual"], replica["annual"]
	p = bar((1:7) .- 0.2, m(A, 1:13), bar_width=0.38, c=MAG, lw=0, label="mejor de magnitud", xticks=(1:7, orden), xtickfontsize=7, ylabel="DR", title="El mejor detector de cada familia, año completo (barra: publicado; punto: réplica)", size=(720, 310), bottom_margin=3Plots.mm)
	bar!(p, (1:7) .+ 0.2, m(A, 14:25), bar_width=0.38, c=FOR, lw=0, label="mejor de forma"); scatter!(p, (1:7) .- 0.2, m(B, 1:13), c=:white, ms=5, label=""); scatter!(p, (1:7) .+ 0.2, m(B, 14:25), c=:white, ms=5, label=""); hline!(p, [0.1], c=:black, ls=:dash, label="azar")
end;

# ╔═╡ f945530b-db0a-4843-9d08-91d0b0013b44
fig_mejores()

# ╔═╡ 31e63a34-f045-4a69-a19a-c861c4d128d5
fig_energia() = let
	l = log10.(energia_enero.E[energia_enero.E.>0]); m = median(l)
	p = histogram(l, bins=2:0.05:7, normalize=:pdf, c=:gray80, lc=:gray70, label="semanas de enero", xlabel="log₁₀ de la energía semanal (Wh)", ylabel="densidad", title="Una derivación cae en una zona normal")
	for (x, n, c) in ((m, "mediana", :black), (m + log10(0.45), "mediana × 0.45", MAG), (m - 1, "mediana × 0.10", :firebrick)); vline!(p, [x], c=c, lw=2, label=n); end; p
end;

# ╔═╡ 691fc36d-8c7b-4e4f-9588-ebff3a3a1ed8
fig_energia()

# ╔═╡ 37419cec-b293-4844-a04d-c53488195cf9
fig_historial() = let
	p = histogram(100 .* filter(x -> abs(x) < 1, cambios.mes), bins=-100:2:100, normalize=:probability, c=:gray75, lc=:gray65, label="cambio real entre meses", xlabel="cambio de energía de un mes al siguiente (%)", yticks=false, title="Una derivación se sale del historial propio", size=(700, 300), bottom_margin=3Plots.mm)
	vspan!(p, [-70, -40], c=:firebrick, alpha=0.25, label="derivación: −70 % a −40 %"); vline!(p, 100 .* quantile(cambios.mes, [0.25, 0.75]), c=:black, ls=:dash, label="mitad central de los cambios")
end;

# ╔═╡ 468dd95a-536d-4bda-8c60-cfc62350a781
fig_historial()

# ╔═╡ 9f387a75-0049-4e14-b9b5-9acd7001d16f
fig_jaccard_publicado() = let
	nombres = vcat("general", TIPOS); f(R, q) = [calor(R.J[t], (b = bloques(R.J[t]); "$t\nC–S = $(r3(b.CS))")) for t in nombres]
	plot(f(publicado["annual"], "")..., layout=(2, 4), size=(720, 400), titlefontsize=8, plot_title="Publicado: Jaccard entre 25 detectores, año completo", plot_titlefontsize=10)
end;

# ╔═╡ bc442d49-2881-4093-a58f-2125e8f621df
fig_jaccard_publicado()

# ╔═╡ 9fb219cb-f82b-42db-8a1f-dbdde8adefe2
fig_jaccard_replica() = let
	f(R) = [calor(R.J[t], (b = bloques(R.J[t]); "$t\nC–S = $(r3(b.CS))")) for t in vcat("general", TIPOS)]
	plot(f(replica["annual"])..., layout=(2, 4), size=(720, 400), titlefontsize=8, plot_title="Réplica en Julia", plot_titlefontsize=10)
end;

# ╔═╡ 9d96ae50-24e4-4252-994d-7face9174dcd
fig_jaccard_replica()

# ╔═╡ 59d3bb3a-f4a9-42e5-bfec-914a5c3af319
fig_cociente() = let
	ts = vcat("general", ["FlatLine", "FlipSchedule", "SpikeEvent", "SyntheticNoise", "PartialBypass", "SuddenDrop", "Smoothing"]); q(X, m, t) = fila_jaccard(X[m], t).cociente
	p = plot(yscale=:log10, yticks=([0.7, 1, 1.5, 2, 3, 5], ["0.7", "1", "1.5", "2", "3", "5"]), xticks=(1:8, ts), xtickfontsize=7, ylabel="J / J_ind", title="Cuántas veces la coincidencia esperada por azar", legend=:topleft, size=(720, 320), bottom_margin=3Plots.mm)
	for (i, t) in enumerate(ts); v = [q(publicado, m, t) for m in MODOS]; plot!(p, [i, i], collect(extrema(v)), c=:gray75, lw=9, label=i == 1 ? "rango de los 13 modos (publicado)" : ""); end
	scatter!(p, 1:8, [q(publicado, "annual", t) for t in ts], c=:black, ms=6, label="año, publicado"); scatter!(p, 1:8, [q(replica, "annual", t) for t in ts], c=FOR, m=:diamond, ms=6, label="año, réplica"); hline!(p, [1], c=:black, ls=:dash, label="independencia")
end;

# ╔═╡ f7c332d2-44a8-4ce2-8eed-66c2e21786a6
fig_cociente()

# ╔═╡ 8ee1d497-28cd-477a-a02c-e99f921bd866
fig_red() = let
	es = ("diaria", "semanal", "mensual", "anual"); p1 = calor(original[("semanal", "Enero")].J, "Semanas de enero, sin inyección (publicado)"); p2 = calor(rehecho[("semanal", "Enero")].J, "Semanas de enero (réplica)")
	p3 = plot(xticks=(1:4, collect(es)), ylabel="Jaccard medio", title="Bloques en las cuatro escalas (línea: publicado; punto: réplica)", ylims=(0, 0.7), legend=:outerright)
	for (k, n, c) in ((:CC, "magnitud", MAG), (:SS, "forma", FOR), (:CS, "cruzado", :gray40))
		a, b = por_escala(original, r -> bloques(r.J)[k]), por_escala(rehecho, r -> bloques(r.J)[k]); plot!(p3, 1:4, [a[e] for e in es], c=c, lw=2, label=n); scatter!(p3, 1:4, [b[e] for e in es], c=c, ms=5, label="")
	end
	hline!(p3, [jaccard_ind(0.1, 0.1)], c=:black, ls=:dash, label="independencia"); plot(p1, p2, p3, layout=@layout([a b; c]), size=(700, 560))
end;

# ╔═╡ 1083c17b-30f8-457a-bfde-98ae9ca457b2
fig_red()

# ╔═╡ 33714796-255c-434a-8aed-0825e0471682
fig_cohen() = let
	idx = [1, 2, 3, 4, 5, 6, 7, 11]; f(X, k) = mean(X[("semanal", m)].d[k][idx] for m in MESES)
	P = map(((:magnitud, "Solo magnitud", MAG), (:forma, "Solo forma", FOR), (:consenso, "Consenso", :seagreen))) do (k, n, c)
		p = bar(1:8, f(original, k), c=c, lw=0, label="", title=n, xticks=(1:8, DESCRIPTORES[idx]), xrotation=60, ylims=(-1.2, 3.2), ylabel=k == :magnitud ? "d de Cohen" : ""); scatter!(p, 1:8, f(rehecho, k), c=:white, ms=4, label=""); hline!(p, [0], c=:black, label="")
	end
	plot(P..., layout=(1, 3), size=(720, 300), titlefontsize=9, bottom_margin=8Plots.mm)
end;

# ╔═╡ f459e06a-9c9f-4502-b853-1f363c4b9cdd
fig_cohen()

# ╔═╡ 661c37ba-f653-41fe-9cbe-8a0e888283df
fig_base() = let
	rng = MersenneTwister(9); W = Float64.(muestra(rng, view(ventanas, :, 1:carga["ventanas"]["Enero"]), 9000)); S = signaturas(W); f = sigmaha(S[:, 1:6000], rng; ks=(3, 20)); a, b = f(S[:, 1:3000]), f(S[:, 6001:9000])
	P = map(((1, 3, 6.0), (2, 20, 12.0))) do (i, k, xm)
		B = 0:xm/60:xm; p = histogram(a[i, :], bins=B, normalize=:pdf, c=:gray60, lw=0, alpha=0.7, label="dentro de la base", title="k = $k", xlabel="puntuación", yticks=false); histogram!(p, b[i, :], bins=B, normalize=:pdf, c=FOR, lw=0, alpha=0.6, label="fuera de la base"); vline!(p, [(k - 1) / √k], c=:black, ls=:dash, label="tope (k−1)/√k")
	end
	plot(P..., size=(720, 280), bottom_margin=4Plots.mm)
end;

# ╔═╡ 82d232c3-78e4-4678-9659-6d080cc0ea64
fig_base()

# ╔═╡ 00443784-957e-458a-b756-4fbf9fd989cf
fig_asimetria() = let
	p = plot(xlabel="fracción f de la referencia dentro de la base", ylabel="DR media en los tipos visibles", title="Hueco: publicado. Lleno: réplica", legend=:topleft)
	for (d, n, c) in (("SigMaHaKNN_d4_k3", "forma, k = 3", FOR), ("SigMaHaKNN_d4_k20", "forma, k = 20", :goldenrod), ("GMM", "GMM", MAG))
		scatter!(p, [fraccion(publicado[m]) for m in meses_y_anio], [visible(publicado[m], d) for m in meses_y_anio], c=:white, msc=c, label=""); scatter!(p, [fraccion(replica[m]) for m in meses_y_anio], [visible(replica[m], d) for m in meses_y_anio], c=c, ms=3, msw=0, label=n)
	end
	f = 0:0.01:0.7; plot!(p, f, 0.1 ./ (1 .- f), c=:gray, ls=:dash, label="cota del azar 0.10/(1−f)")
end;

# ╔═╡ 5c435909-21e3-4bf8-9092-22eec54478f3
fig_asimetria()

# ╔═╡ 3a094183-6615-4ab2-b544-7654f6677dd3
fig_trayectoria() = let
	X = Float64.(npzread(joinpath(MULTI, "crudo_anual.npz"), ["ventanas"])["ventanas"])[1:400, :]; esc(x, α, w0) = (y = copy(x); y[w0+1:end] .*= α; y); n4(x) = signatura4(normalizar(x))[15:30]; ρ(α, w0) = mean(norm(n4(esc(x, α, w0)) - n4(x)) / max(norm(n4(x)), 1e-12) for x in eachrow(X))
	x = 1 .+ 0.06 .* randn(MersenneTwister(5), 40); p = plot(normalizar(x), c=:gray50, lw=2, label="sin derivación", title="Forma anual de un medidor simulado", xlabel="semana", legend=:outertop); plot!(p, normalizar(esc(x, 0.45, 20)), c=FOR, lw=2, label="derivación del 55 % desde la semana 20")
	q = plot(title="Desplazamiento medio ρ₄", xlabel="semana en que empieza", legend=:outertop, legend_columns=3); for (α, c) in ((0.75, :goldenrod), (0.45, FOR), (0.10, :firebrick)); plot!(q, 0:4:36, [ρ(α, w) for w in 0:4:36], c=c, m=:circle, ms=3, label="queda el $(round(Int, 100α)) %"); end
	plot(p, q, size=(720, 300), titlefontsize=9, bottom_margin=4Plots.mm)
end;

# ╔═╡ d473d32d-9524-47fa-9774-63ab95add6a0
fig_trayectoria()

# ╔═╡ 6b45ee2c-f76e-40aa-877d-9e5146700856
fig_final() = let
	n = [count(x -> x.via == v && x.estado == e, todas) for v in vias, e in estados]; p = plot(xticks=(1:6, collect(vias)), ylabel="cifras contrastadas", title="Resultado de todas las comprobaciones", legend=:topleft, size=(700, 320)); base = zeros(6)
	for (j, e) in enumerate(estados); bar!(p, 1:6, base .+ n[:, j], fillrange=copy(base), bar_width=0.6, lw=0, c=COLOR[e], label=e); base .+= n[:, j]; end; p
end;

# ╔═╡ fa29c525-9562-4650-90f7-fad7af3bab69
fig_final()

# ╔═╡ b10c1cfd-2449-49c7-8dc2-3d70c893a597
fig_roc() = let
	x = -4:0.05:5; φ(x, μ) = exp(-(x - μ)^2 / 2) / √(2π); q = plot([0, 1], [0, 1], c=:gray, ls=:dash, label="azar: 0.50", xlabel="tasa de falsas alertas", ylabel="tasa de detección", title="Curva ROC", aspect_ratio=1, lims=(0, 1), legend=:bottomright)
	p = plot(x, φ.(x, 0), c=:gray50, lw=2, label="normales", title="Puntuaciones", yticks=false, ylims=(0, 0.62), legend=:topleft); for (μ, c) in ((0.7, :goldenrod), (2.0, :firebrick)); plot!(p, x, φ.(x, μ), c=c, lw=2, label="anómalas, separación $μ"); plot!(q, Φ.(-x), Φ.(μ .- x), c=c, lw=2, label="área $(round(Φ(μ / √2); digits=2))"); end
	plot(p, q, size=(680, 290), bottom_margin=4Plots.mm)
end;

# ╔═╡ 9c3f10ce-7512-4d93-b25e-af22f4350b33
fig_roc()

# ╔═╡ 0c475d9b-834c-4779-a8b3-0d59dc308316
fig_fiedler() = let
	W = [0 0.6 0.05 0.05; 0.6 0 0.05 0.05; 0.05 0.05 0 0.5; 0.05 0.05 0.5 0]; s = vec(sum(W; dims=2)); e = eigen(Symmetric(I - W ./ sqrt.(s * s'))); v = e.vectors[:, 2] .* sign(e.vectors[1, 2]); X = [(0, 1), (0, 0), (2, 1), (2, 0)]
	p = plot(axis=false, ticks=false, legend=false, title="Grosor = Jaccard", xlims=(-0.5, 2.5), ylims=(-0.4, 1.4)); for i in 1:4, j in i+1:4; plot!(p, [X[i][1], X[j][1]], [X[i][2], X[j][2]], lw=14W[i, j], c=:gray60); end
	scatter!(p, first.(X), last.(X), ms=16, c=[v > 0 ? MAG : FOR for v in v], msw=0); annotate!(p, [(X[i]..., text("$i", :white, 9)) for i in 1:4])
	plot(p, bar(1:4, v, c=[v > 0 ? MAG : FOR for v in v], lw=0, label="", title="Vector de Fiedler (λ₂ = $(r3(e.values[2])))", xticks=1:4, xlabel="detector"), size=(640, 250), bottom_margin=4Plots.mm)
end;

# ╔═╡ 5f3bd64f-93e5-4292-bda1-6e91b87cd5d7
fig_fiedler()

# ╔═╡ 155ac77b-cb66-44c6-9b1d-50d2c947a757
md"""
# $(HTML("<a id='sE'></a>"))Anexo E. Lista completa de cifras contrastadas

## $(HTML("<a id='sE1'></a>"))E1. Matemáticas y datos
"""

# ╔═╡ 73a52c16-f4b7-497c-a089-a86b171c1eb9
marcador(filter(x -> x.via in ("exacta", "simulación", "dato"), todas))

# ╔═╡ a815ccfe-f72b-47a7-8cb9-325467367d9c
md"""
## $(HTML("<a id='sE2'></a>"))E2. Resultados
"""

# ╔═╡ efc7626a-d282-4641-8a72-317f4301bbbc
marcador(filter(x -> x.via in ("recálculo", "réplica"), todas))

# ╔═╡ 7d8a6b73-7568-45a2-a102-e56cc0d48d4c
md"""
## $(HTML("<a id='sE3'></a>"))E3. Sin material para replicar
"""

# ╔═╡ 4ac44f65-5b21-4e6f-8098-3b2256c133d2
marcador(filter(x -> x.via == "—", todas))

# ╔═╡ Cell order:
# ╟─e0972138-f3d9-4dee-af34-0d092ea8e03d
# ╠═fd6aeda4-c769-45bd-a12c-bb9ec16045ec
# ╟─b91e4160-ec12-4fbe-8b32-ee794f27be06
# ╠═0ba6df4b-9c8a-4ec3-8ed0-e22c7c270e5c
# ╠═86c623d1-4091-45c8-bdcc-caae23460817
# ╟─7eb1d01e-f77b-4fb8-b31e-dd8c6e5b271a
# ╠═057af28b-b270-457d-b14b-87bde631ba56
# ╟─fbe5aa15-d309-458d-8dc8-7f53d385be2c
# ╟─90e32319-de21-4b03-adbc-de6dba7f64ee
# ╠═50d58a3f-c823-4728-b1ff-606ad0a22e89
# ╠═ef1f0628-07b2-4549-9383-ce842061f0c9
# ╠═2c395c72-bba3-48e8-a976-9046f7a8a49b
# ╟─96f08a9c-0210-4380-9239-83ecf7a6ec52
# ╠═4942219e-862a-4ba7-9bbb-1d7e58631a74
# ╟─23eb11ca-09c8-4e8b-bd65-907a8e601314
# ╟─54ec021a-36f6-40de-b129-72d2928b7f6e
# ╠═ffbf0c07-e6dc-44b4-8d28-dccc1c9d99e3
# ╟─35778dd6-4ef5-456e-b726-dc3eaaafe126
# ╠═a1135840-05ce-4d2b-97f7-acadf615be89
# ╠═bd9ef107-f660-4260-892a-3540ffb74965
# ╠═1f759e6f-dbe9-4523-b03d-4698ff97cfc6
# ╟─506e6242-964b-4994-b0a6-c1be080f7b35
# ╠═ed709ba2-8d79-482b-b516-a3a5ea7718cb
# ╟─1a9bc3c1-ade8-4448-b3fd-4bd31efcc6d4
# ╠═fa8e6a50-2e04-45db-b12d-9e5843af0f22
# ╟─ee1d82d1-26d6-4074-909d-88d6cb77cee7
# ╟─6303496c-af85-4e47-a763-1cc481a072ba
# ╠═49193a46-7d7d-4311-b693-af4a36d679cb
# ╠═187a8450-9af3-4756-b1d2-d031da6815b4
# ╟─8be890f0-b93f-4d7d-ae30-f7f5b08eb3dd
# ╠═cd4c4609-1c97-4146-acc9-8569e6104d78
# ╟─4223a945-1007-449d-b286-6209f0b9872c
# ╠═3af71ec2-b86f-4e17-98a1-a298b1bb585c
# ╟─27ecebbe-73ef-4582-9df6-599809395252
# ╠═17eefe07-fe15-4cd5-8ec4-25f0924f2217
# ╟─58cd393a-e5d5-4cee-9e10-0ddcc0644c78
# ╟─709d7868-1d98-4d3e-97b5-9c154387b3cf
# ╠═4154d263-c1aa-44e3-999c-b3196087cb78
# ╟─21b06345-198f-4067-aaad-38ce858d8767
# ╠═06eeeaf7-2581-483c-8a69-336ad89e42a3
# ╠═359756ef-e3ff-49af-b4e4-fed474a74288
# ╟─109c1969-e8ab-46a5-8809-0f7c4fc79ede
# ╠═1e108858-11cd-47ce-9a47-cd23b4004dad
# ╠═a983de32-f81a-4aa7-b875-35aa0cfdd037
# ╟─1c8a1d34-33e1-47fc-8e53-5265651c07fb
# ╠═4e481e33-a1df-474d-b4fd-5393bc412979
# ╟─d752a9ff-b58a-4dd3-a818-f4aff453b90d
# ╟─4f812c0f-668c-4498-ac41-f985a1171741
# ╠═a2dcbba2-257a-41b0-bdd8-445eea68d4a7
# ╟─2414856d-f5dc-4ba2-80e0-5b7329826c5f
# ╠═819b2f06-9519-4846-802f-6b936c871439
# ╟─05873497-a76f-4826-bcda-d914f35961a9
# ╠═9ffe67df-018c-438b-af0b-caab8ea29d1a
# ╠═2a5f523e-caea-4fcc-b798-668b7e953b5f
# ╟─e0d2e5bc-752f-421b-aff6-fc1f93193b7c
# ╠═26589071-bdc4-494f-bb32-8312168c0287
# ╟─7d5ab7c9-9665-46bd-8f28-bac78709a785
# ╟─8cc9cbfa-ab25-46e4-9afb-d1cda990d818
# ╠═0dc14e08-7997-4018-9094-571a95e58511
# ╟─b0325e77-1e93-4bd5-92f4-41bd829ea14b
# ╟─c45eba84-ed16-4c0b-8aed-63db0c752bec
# ╠═60dc38df-dbba-44d7-b3dd-13e4d5446c5f
# ╟─dc874f6a-2772-4cd5-8bdb-5808b0be703a
# ╠═200c50f7-f1fa-477e-9a81-c2836bc962b7
# ╟─372b8a38-498f-4de4-8278-ed8720f0fc31
# ╠═426daf99-1bf1-4d6c-a88e-e70da0fee0be
# ╠═a4ef161f-e519-4a44-b34a-fbe343f913bf
# ╟─19b4a339-f260-4947-b52f-2d66f4e18de5
# ╠═9fbbb557-c59d-4ad1-8185-fc264dfe1370
# ╟─74521330-fd45-4c71-be9d-e42e28ff0076
# ╠═1923a570-d1c3-4340-89ef-19fa7f012e14
# ╠═7f1a7136-a9ed-41ca-8e0c-f52aed2357f3
# ╠═e90f3772-9819-4580-8120-1c5d3d3ff26b
# ╟─77ac889a-f085-4b5c-bc4f-3736600c691a
# ╟─a306d99a-61c1-4c66-bfe7-9c8633acd6e0
# ╠═2d982b23-0764-43e7-9061-9e6d101c9602
# ╟─effabdf3-b40e-453a-95f2-d81833c753fd
# ╠═f2847485-e5fd-4a20-8163-b31b24fa6f9a
# ╟─2721c15a-0684-4316-9761-de0797ad5754
# ╟─50690d9b-485f-4152-a25f-611b959a734b
# ╠═13cf3b48-48e3-4bce-9d42-0d85dfd6b909
# ╟─fed4762c-00b8-4d89-9f5b-f4ede671dd80
# ╠═76149b03-e8e4-4ab3-bbe4-6986fef915d5
# ╟─5668f5c0-0f62-4d58-9ca0-2ac75fdc99fd
# ╟─f49a22c7-12f9-4718-a124-4e5112a68351
# ╠═5ec432ec-0e3e-4089-99e6-6cae1898fc59
# ╠═0454ece2-c122-4f6f-9538-d093ac9b7c25
# ╟─e33a32d9-5ee1-40ba-8c15-b4060994344d
# ╠═0603dea7-edea-4f75-b14a-0591c6ef437f
# ╟─3f8914f7-3ca9-4d71-944e-3bb1fa967350
# ╠═e4ddf7d8-f590-4bca-ac94-941738861f99
# ╟─ddf0f258-e8ee-4135-b196-cc5ec8f47567
# ╠═d83cb672-c004-4b69-b98d-fd64e118d2ee
# ╟─dc179801-1aeb-4cb7-9264-7a8fdc5a7775
# ╠═264cbf1e-bec6-47ec-a62f-ac81c9c7168d
# ╠═722f7757-55ab-4524-91cd-d4f160f834b6
# ╠═d025d2b2-39b4-4ab3-90ac-18a38d7856c7
# ╟─cd7e886e-520e-4e4d-bc6e-d6c139a8fedb
# ╠═1ff2b2bf-a93e-4fc8-8ed2-86679d0af0a0
# ╟─6dd72073-2e4c-46fb-9373-ea5f3b7c4efb
# ╠═f945530b-db0a-4843-9d08-91d0b0013b44
# ╠═178bad9d-da05-420b-a2d9-90101f81c3b2
# ╟─23722974-c0ee-4b66-9462-580dbb2b79df
# ╠═691fc36d-8c7b-4e4f-9588-ebff3a3a1ed8
# ╟─4fa98323-98e0-4289-a98b-fa41f554f0a3
# ╠═66c0a749-1d89-49fb-8c6b-b305f798eacf
# ╟─d2e0002b-8cb1-4705-8967-dbd08ba058b0
# ╠═468dd95a-536d-4bda-8c60-cfc62350a781
# ╠═75b8f615-254d-4a36-aec2-6842b4927189
# ╟─77b81538-51fa-47ad-9397-d34c5626ef74
# ╠═bc442d49-2881-4093-a58f-2125e8f621df
# ╠═9d96ae50-24e4-4252-994d-7face9174dcd
# ╟─6257539b-efea-43cd-bcee-5f30cd21bcc0
# ╠═67c4b13f-288a-42a6-b54a-bdb8928729de
# ╟─4a2400a3-23eb-483d-b407-3633142da257
# ╠═f7c332d2-44a8-4ce2-8eed-66c2e21786a6
# ╠═f871e6fe-8984-4f31-9988-d535e101bd1e
# ╟─342f7f07-b2a9-4cb4-a9d8-27e7706cdeb4
# ╟─7397add0-37a9-47c2-9da4-94cc77cf3d49
# ╠═13752ba0-e16c-4545-8964-b93c83af10f6
# ╠═1083c17b-30f8-457a-bfde-98ae9ca457b2
# ╟─587fab64-c62a-44f3-8a3c-d5cfcc7a9911
# ╠═f459e06a-9c9f-4502-b853-1f363c4b9cdd
# ╟─61bc20ca-519c-43d6-a480-7882d5ebd92a
# ╠═c9e9b52b-aa8d-458e-b974-b6c93e6f7f70
# ╠═dc7efbcf-3a5c-4116-862c-47767c5c3710
# ╟─65493bc3-f61b-4fef-ad23-3aa473a924be
# ╠═82d232c3-78e4-4678-9659-6d080cc0ea64
# ╟─dbd09328-ed5b-4a9e-b803-71f08b96d152
# ╠═cb08c591-eda2-4cd3-860d-8e22042ab47f
# ╠═5c435909-21e3-4bf8-9092-22eec54478f3
# ╟─018fe4c8-4094-4915-8542-64118bc0a634
# ╠═d473d32d-9524-47fa-9774-63ab95add6a0
# ╠═ee3d0cf1-a925-4ae1-a918-6c11f5d5cb23
# ╟─add08d88-ad76-4be9-81c7-4753127255bf
# ╟─c5142577-629f-40b1-bba9-b2e6c8429594
# ╠═c060ec3d-2151-4c9d-8844-5dbbea7de192
# ╟─cc3f4a32-478c-4246-898d-7f1d554b8bcb
# ╠═c7a67574-e400-4ebc-9251-3511f44af8de
# ╟─9c761434-820a-4b34-8713-a91ef68c8c1a
# ╟─094db7a7-91c0-4cc7-889e-401c2ca4ec26
# ╠═bab07f69-3478-40cb-b10d-3efac60500f6
# ╟─6dd11cb2-f8ad-4f6f-b756-b3f415473e1c
# ╠═0401121e-c377-4dfc-8832-0b467d41e7db
# ╟─24cfde2d-c8b5-4d6f-aa6d-43bfebf43780
# ╟─88cc934c-c8c9-4261-8109-62972d1534e6
# ╠═60fbfdb5-fae4-4840-b21d-e00f468775f5
# ╟─b17c027e-4545-48b6-b9b4-ad06bf202115
# ╟─ec621e4d-67a7-48f1-a3ca-3ffcfa87c7a3
# ╠═fa29c525-9562-4650-90f7-fad7af3bab69
# ╠═a4779b7b-758d-4580-9a90-1a417b144408
# ╟─99f00891-adfa-4f5f-bd53-13cc947adb37
# ╠═34142ee5-359c-4847-8120-fdabe8f12c7b
# ╟─5b979173-7137-4007-8f54-6745898de1b3
# ╟─c8a5323d-7827-4b7a-9271-0e9014068fe2
# ╠═9c3f10ce-7512-4d93-b25e-af22f4350b33
# ╟─971cb8e0-7f8c-46a6-ae25-7c47113737ab
# ╠═5f3bd64f-93e5-4292-bda1-6e91b87cd5d7
# ╟─6c51e4f6-33c9-4996-b316-5e14664b3c1d
# ╟─939f9b17-e955-4f90-b854-2c38766cd826
# ╟─64bcfca8-b54e-4e9b-9f40-d0675e07ce5b
# ╠═803a0831-adcb-4adc-8fed-631618041a6a
# ╠═ecc374d6-2af9-49b6-ad10-c805ec2477c3
# ╟─cc6a5a6b-810a-4759-82bc-c6b111650266
# ╠═a549a0a9-1f92-4f24-9da6-3a8ee1ca375b
# ╠═37401979-ef04-4790-8394-b2d8d458eedf
# ╟─fe663182-d0c3-4d9a-91ee-9fc5955b8ebb
# ╠═316cb9a2-0efe-4a25-b806-f747a327f4ac
# ╠═29e7a278-d274-4f0b-a5df-9015b48c941f
# ╠═fd210e4c-a28a-43ed-b352-9aec5c653efd
# ╠═ee1e0253-7fbb-4323-8fd4-0474dae8a297
# ╠═c32d863c-46fe-4846-805c-b61cbe728b88
# ╠═1218b54c-aa29-47a6-b737-20b1778680b4
# ╠═c626faae-cf6c-44fa-be1c-a07233ef9f1b
# ╠═8bdca6af-564a-44ee-865a-349e1960a075
# ╠═588f4b0c-1646-4333-8416-efe9f2118954
# ╠═a72fc2c8-ffc5-4cff-9eff-b01bfa4cd1ad
# ╠═e51711f2-473a-409b-8231-0e45f636619b
# ╠═e23df67a-b42a-4b76-a46a-69531c539bea
# ╟─12454508-b7d7-429a-a14c-23aba6f76b95
# ╠═c070321c-6f70-461a-a25d-ffc26d7a20f6
# ╠═45e9e183-812c-44e2-aca2-6929ca89f213
# ╠═863182f1-fbc1-406a-a9ed-dc86ca80acdd
# ╠═5080f7e1-31aa-49e1-b32e-c05481d0d23e
# ╠═b7d39b9a-482a-421c-9a72-24c05e124fed
# ╟─5b2f72c5-e429-45a9-b6af-23b420b33eee
# ╠═d3b11484-935c-421f-9b3f-925295152823
# ╠═4a103b4b-1c80-4049-840f-d43675d9b4f0
# ╠═957bc9ff-86a6-473b-b727-51a5441f3a77
# ╠═479180d2-9f21-4c6c-9323-72c52e7bedf6
# ╠═5e45b92a-07ed-4a5b-8e4c-9b9324803fb5
# ╠═3f47d030-117a-4465-b743-b42e8701695d
# ╠═21a0a167-96d4-4ebc-8fb1-b48bc729c321
# ╠═e51afdb5-9409-422b-bdff-c0f6ff0dd2c8
# ╠═a873b17a-62bc-4956-bcd0-f5a97059b3ef
# ╠═1577d7f8-8a20-4978-9f0e-c15c79a12ee3
# ╠═6bab39db-88f5-4f18-93c0-9eef9dcf7ac8
# ╠═d1fa47fa-3f65-4325-be9d-f50469254780
# ╠═1aacc5df-b6a5-4646-93c7-a61f068f8e80
# ╠═9faa16f3-f6f9-4c81-879b-2221b386537c
# ╠═42384ec6-1da4-49ab-84a0-0d1d23a07ac9
# ╠═a8a8d085-d5d1-477e-88dc-5ed388341e9f
# ╠═7554a693-7677-4191-9377-918ac524f4bd
# ╠═0ffea500-2745-416b-8d05-5eae13c4dea2
# ╠═32aeb9a0-ddf4-4f5b-b5e8-81a087f0548f
# ╠═0fc93d51-79e6-4c02-bc23-177ae6847633
# ╟─f021bf96-84ea-4164-8d59-36b5bc2bc4f3
# ╠═113fffd2-177d-4338-82e3-a430528f350b
# ╠═5c938478-bd67-4afa-a689-16093a6a62f9
# ╠═c6fb7229-7ac3-4780-8667-854adcae5114
# ╠═b707b486-68cc-4a53-a806-00179997111a
# ╠═090f983a-cf73-40f0-b535-a113ac042bb4
# ╠═d3e27356-0ecb-4983-8e29-9cd744c5eebb
# ╠═c9a03f49-3163-4af8-9fb4-023341952123
# ╠═75ce4692-44e0-4cdb-b671-eae38b0da3cc
# ╠═2a29dd19-ce12-4dd1-b235-96a56b02db7c
# ╠═354c5cc4-9cfe-42e8-b3de-5727c9b7b4d6
# ╠═96c10060-d9ca-488c-8ea7-e8b1e97f569d
# ╠═1c09a0ac-4951-4a44-8129-5b6042771a8a
# ╟─9acf098c-f90c-4576-a8b1-ed69f76e3b75
# ╠═b668fd1f-4ea4-4a52-981b-7a435f837a19
# ╠═b0f73181-83f5-462d-93a3-7ffcc7aba709
# ╠═b5d039bd-ecb2-4258-ab78-f4ebd5ee8c72
# ╠═cf6d16dd-5126-4dc5-b252-d3f9dc1dc3c7
# ╠═f9eaefc9-2b37-404b-bd86-5ee3ed1ba3a1
# ╠═f40dcd11-dbb7-4b02-9f8b-2fcc322b567f
# ╠═b58084b4-c1cd-4e7e-96d7-29f353a6559e
# ╠═9e580e73-3840-463f-9b49-586861e789fe
# ╠═a4cc8028-947a-4274-b22a-fa5595b2a24c
# ╠═c659fea1-4245-43c0-9a58-7dbf65b7c07a
# ╠═5a0b5ff1-4870-4cd7-aa0f-5d795378b043
# ╠═5ca9814c-efcd-4512-9d32-29f22d845eed
# ╠═bc1bd0e9-e548-4183-b131-585853ef5080
# ╠═a9c9d3b5-cfe5-43ec-8fb5-ac591b71b395
# ╠═0f8242b3-358d-4431-b840-a43c0b70e673
# ╠═f1fba30b-8e8f-49f1-ba48-dc51eefafbcd
# ╠═e0d2d278-6c0e-465c-807d-254e1f48730e
# ╠═b937089e-c42e-43c9-abf0-fbe60f24b481
# ╠═47c73345-edda-4543-80e0-fa198f4654de
# ╠═b341838f-29e0-4cc3-852c-7059cc6f8632
# ╠═ad8c5b9f-08f7-4c25-9f80-e85f26a4aa6c
# ╠═0cc70143-16b0-47c2-be86-3acc8b96bc15
# ╠═6d3771ae-57e8-49de-94ea-44358ef8e3e0
# ╠═7e198af1-90a0-44fb-9890-5a51e318d878
# ╠═fec2fa99-7a0d-4051-9fa7-d88e7c581606
# ╠═98d210e9-84a0-4b86-aff8-92ec0c83dad4
# ╠═9dc8ccc8-e494-435b-99f7-d0f2b9e6484f
# ╠═dbc79afd-37e6-4cf1-abf4-0c010347aa62
# ╠═d2c0b35b-2368-452d-a042-af22882f4c3f
# ╠═f34008e9-5d8c-43a4-90f4-ab4b1616ab98
# ╠═276617e0-c568-425f-9190-9e1e364646cd
# ╠═7c67d373-2cc4-4b2f-90ec-f1a172ed569b
# ╠═cfd946d3-3be7-4906-8529-f1cfd2f91127
# ╟─5dbab133-841c-487f-bb01-8d6892675fa1
# ╠═497c9cca-4469-457e-b18a-ebd401788e2d
# ╠═6b79b49a-91fe-4434-bca2-7671fa543246
# ╠═46abb405-5ec3-4633-84f4-1805d5e5011c
# ╠═753c2cd9-3320-495d-9bfa-81a70491028c
# ╠═d585cdd2-05b6-422d-a0c3-363b290baabc
# ╠═296f29c3-e6a0-40f5-befa-31b7af8c60a8
# ╠═9c6558f5-2cca-44b6-9e22-c3410fb8a8f2
# ╠═4a92a8fe-308c-42d6-b2cb-e77d8afbe818
# ╠═e9c2ad0e-75ca-4f88-9c45-a47cb39ca660
# ╠═e6ec57a1-8de1-4285-831a-17ded203269b
# ╠═0b899c42-138e-4535-9f39-d52cf71bd1c4
# ╠═e7e8f24f-5532-4742-9257-61ec9751eea6
# ╠═8a9023af-636d-4b0c-b5a0-74c96390ea54
# ╠═b370fc93-474b-44fe-bb98-8b8954818b24
# ╠═59345f45-4f59-4b52-960c-d503107d900e
# ╠═52dcb530-00af-4ec0-8574-d909e833243c
# ╠═f128d331-c394-4474-a4ad-00fc34df248d
# ╠═77ac07a4-a0f3-4cb2-85c4-aababea82958
# ╠═f71e14e1-a4e9-4c78-ab3f-9564baf37ab9
# ╠═8b688f19-e843-4ac1-95a4-82f49cdd79a8
# ╠═94194327-ef33-4b6a-965b-d8ff037e1d8f
# ╠═7478de4c-ed47-43d9-91a6-9f55ea9b97d9
# ╠═7e91f320-74b8-4b8a-ad8a-27a6f30582f7
# ╠═9bb2b158-1439-4627-8d27-3fcb1eeced72
# ╠═c67425f4-171c-41c2-8ad7-fffc2d634ede
# ╠═b93249f0-08d1-495b-9dc1-1a23ae8aa125
# ╠═31e63a34-f045-4a69-a19a-c861c4d128d5
# ╠═37419cec-b293-4844-a04d-c53488195cf9
# ╠═9f387a75-0049-4e14-b9b5-9acd7001d16f
# ╠═9fb219cb-f82b-42db-8a1f-dbdde8adefe2
# ╠═59d3bb3a-f4a9-42e5-bfec-914a5c3af319
# ╠═8ee1d497-28cd-477a-a02c-e99f921bd866
# ╠═33714796-255c-434a-8aed-0825e0471682
# ╠═661c37ba-f653-41fe-9cbe-8a0e888283df
# ╠═00443784-957e-458a-b756-4fbf9fd989cf
# ╠═3a094183-6615-4ab2-b544-7654f6677dd3
# ╠═6b45ee2c-f76e-40aa-877d-9e5146700856
# ╠═b10c1cfd-2449-49c7-8dc2-3d70c893a597
# ╠═0c475d9b-834c-4779-a8b3-0d59dc308316
# ╟─155ac77b-cb66-44c6-9b1d-50d2c947a757
# ╠═73a52c16-f4b7-497c-a089-a86b171c1eb9
# ╟─a815ccfe-f72b-47a7-8cb9-325467367d9c
# ╠═efc7626a-d282-4641-8a72-317f4301bbbc
# ╟─7d8a6b73-7568-45a2-a102-e56cc0d48d4c
# ╠═4ac44f65-5b21-4e6f-8098-3b2256c133d2
