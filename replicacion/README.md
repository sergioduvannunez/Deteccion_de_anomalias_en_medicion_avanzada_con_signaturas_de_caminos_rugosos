# Detección de anomalías en medición avanzada: magnitud y forma de la curva de carga con signaturas de caminos rugosos
### Cuaderno de demostraciones y réplica verificable en Pluto.jl

Este directorio contiene el cuaderno interactivo público ([`replicacion.jl`](replicacion.jl) y su exportación estática [versión en línea](https://sergioduvannunez.github.io/Deteccion_de_anomalias_en_medicion_avanzada_con_signaturas_de_caminos_rugosos/)) que demuestra rigurosamente, ilustra geométricamente y verifica numéricamente todas las afirmaciones del artículo.

### Cómo abrir el cuaderno

Con **Julia ≥ 1.10** instalado:

```bash
julia --project=entorno -e "using Pkg; Pkg.instantiate()"   # sólo la primera vez
julia --project=entorno abrir.jl
```

O bien, para consultar directamente todos los resultados, demostraciones y figuras sin instalar Julia, basta abrir [versión en línea](https://sergioduvannunez.github.io/Deteccion_de_anomalias_en_medicion_avanzada_con_signaturas_de_caminos_rugosos/) en cualquier navegador web moderno.

### Arquitectura modular en Git (`src/` y `cache/`)

Para mantener el cuaderno claro, pedagógico y legible como documento científico —sin ocultar ningún detalle de implementación—, los algoritmos centrales se muestran en el cuaderno y la ingeniería completa está organizada en módulos auditables dentro de `src/`:

| Archivo | Propósito |
|:--|:--|
| [`replicacion.jl`](replicacion.jl) | Documento principal en Pluto: intuición geométrica, demostraciones de análisis real, figuras interactivas y contraste empírico. |
| [`src/signatura.jl`](src/signatura.jl) | Signatura truncada a profundidad 4 por identidad de Chen en $O(L)$, cuadratura directa de Riemann–Stieltjes, cópula gaussiana y ultramétrica de enlace simple. |
| [`src/simulaciones.jl`](src/simulaciones.jl) | Difusiones de Langevin 2D no reversibles (paridad e información de Fisher nula), escalamiento $T^{-1/2}$, comparación con DTW, convergencia $O(N^{-1/2})$ bajo mezcla $\beta$ y bootstrap de bloques móviles. |
| [`src/detectores.jl`](src/detectores.jl) | Las 7 anomalías sintéticas, las 5 vistas (`aug`, `pca`, `sig2..4`), los 25 detectores no supervisados desde cero en Julia, el protocolo a presupuesto fijo ($\mathrm{AR}=0.10$) y el corte espectral de Fiedler. |
| [`src/datos.jl`](src/datos.jl) | Ingesta con DuckDB desde archivos Parquet crudos, construcción de trayectorias en 4 escalas temporales y capa de portabilidad pública (`cache/referencia_publicada.json`). |
| [`src/auditoria.jl`](src/auditoria.jl) | Contraste automatizado de las >520 cifras y afirmaciones del artículo por 5 vías (`exacta`, `simulación`, `dato`, `recálculo` y `réplica`). |
| [`src/figuras.jl`](src/figuras.jl) | Visualizaciones científicas y diagramas geométricos de las demostraciones y métodos. |

### Dos modos de reproducción

1. **Modo público instantáneo (por defecto al clonar de GitHub):** No requiere acceso a los 5 GB de archivos Parquet confidenciales de la empresa distribuidora ni al binario intermedio `ventanas_2023.f32` (2.34 GB, excluido en `.gitignore`). Lee los resultados agregados de `cache/*.json`, que no contienen lecturas de ningún medidor, y simula la semana de ejemplo. El mapa horario del año es el promedio de los medidores con las 47 semanas completas, no el de un hogar: es una medida de prudencia, porque una curva individual puede reconocerse aunque no lleve identificador. Ejecuta en vivo todas las identidades matemáticas, figuras y contrastes en pocos segundos.
2. **Modo de reejecución completa desde datos crudos:** Si se dispone de los directorios originales de Parquet, basta definir las variables de entorno `AMI_TESIS_DIR` y `AMI_PREVIO_DIR` (o ajustar las rutas al inicio del cuaderno) y eliminar los archivos `cache/replica_*.json` o `cache/simulaciones_marco.json` que se deseen recalcular desde cero.
