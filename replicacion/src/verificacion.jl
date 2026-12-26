# ==============================================================================
# src/verificacion.jl
# Sistema de contraste cuantitativo (5 vías) y componentes visuales HTML
# para el cuaderno público de réplica en Pluto.jl.
# ==============================================================================

const MAG   = "#1f3b73"   # Azul profundo: familia de magnitud (A–D)
const FOR   = "#d96b00"   # Ámbar intenso: familia de forma / signaturas (E)
const VERDE = "#1b7f4d"   # Verde esmeralda: coincidencia exacta / consenso
const ROJO  = "#b3261e"   # Carmesí: anti-detección o discrepancia

const COLOR_ESTADO = Dict(
    "exacto"       => "#1b7f4d",
    "cercano"      => "#1f5fa8",
    "se cumple"    => "#3d6b2c",
    "difiere"      => "#b3261e",
    "sin material" => "#6b6b6b",
)

const VIAS_CONTRASTE = (
    "exacta"     => "Valor exacto",
    "simulación" => "Simulación",
    "dato"       => "Conteo directo",
    "recálculo"  => "Tablas originales",
    "réplica"    => "Desde cero (Julia)",
    "—"          => "Motivo",
)

r3(x) = round(x; digits=3)
r4(x) = round(x; digits=4)

"""
    verifica(via, que, articulo, valor; tol=0.0)

Contrasta un valor numérico `valor` obtenido por la `via` indicada contra la cifra
impresa `articulo` en el manuscrito:
- `"exacto"`: coincide al redondear al mismo número de decimales impresos (`≤ 0.5 · 10⁻ᵈ`);
- `"cercano"`: difiere a lo sumo en `max(tol, 10⁻ᵈ)` (tolerancia predefinida o 1 ULP decimal);
- `"difiere"`: supera la tolerancia.
"""
function verifica(via, que, articulo, valor; tol=0.0)
    limpio = replace(articulo, " " => "", "−" => "-", "+" => "")
    a = parse(Float64, limpio)
    dec = occursin('.', limpio) ? length(split(limpio, '.')[2]) : 0
    d = abs(valor - a)
    estado = d <= 0.5 * 10.0^-dec + 1e-9 ? "exacto" :
             d <= max(tol, 10.0^-dec) + 1e-9 ? "cercano" : "difiere"
    aqui = dec == 0 && isinteger(round(valor; digits=6)) ?
           string(round(Int, valor)) :
           string(round(valor; digits=dec + 1))
    (; via, que, articulo, aqui, tol, estado)
end

cumple(via, que, articulo, aqui, si::Bool) =
    (; via, que, articulo, aqui=string(aqui), tol=0.0, estado=si ? "se cumple" : "difiere")

sin_material(que, articulo, razon) =
    (; via="—", que, articulo, aqui=razon, tol=0.0, estado="sin material")

"Tabla HTML limpia y adaptable al modo claro/oscuro de Pluto."
function tabla(cab, filas)
    compacta = length(cab) > 9
    fs = compacta ? "0.74em" : "0.87em"
    pad = compacta ? "3px 5px" : "5px 9px"
    th_style = "padding:$pad;border-bottom:2px solid rgba(128,128,128,0.35);text-align:left;font-weight:600"
    td_style = "padding:$pad;border-bottom:1px solid rgba(128,128,128,0.16)"
    enc = "<tr>" * join("<th style='$th_style'>$c</th>" for c in cab) * "</tr>"
    cuerpo = join("<tr>" * join("<td style='$td_style'>$x</td>" for x in f) * "</tr>" for f in filas)
    HTML("<div style='overflow-x:auto;margin:6px 0'><table style='font-size:$fs;border-collapse:collapse;width:100%'>$enc$cuerpo</table></div>")
end

marca(e) = "<b style='color:white;background:$(COLOR_ESTADO[e]);padding:2px 8px;border-radius:10px;white-space:nowrap;font-size:0.9em'>$e</b>"

function marcacorta(v)
    icono = v.estado == "difiere" ? "✗" : v.estado == "cercano" ? "≈" : v.estado == "sin material" ? "•" : "✓"
    "$(v.aqui) <span style='color:$(COLOR_ESTADO[v.estado]);font-weight:600;white-space:nowrap'>$icono $(v.estado)</span>"
end

"Construye una tabla comparativa con una fila por afirmación del artículo y una columna por vía."
function marcador(V)
    dict_via = Dict(VIAS_CONTRASTE)
    col = [k for (k, _) in VIAS_CONTRASTE if any(v -> v.via == k, V)]
    de(q, k) = join((marcacorta(v) for v in V if v.via == k && (v.que, v.articulo) == q), "<br>")
    con_tol = any(v -> v.tol > 0, V)
    tol_str(q) = (t = maximum(v.tol for v in V if (v.que, v.articulo) == q); t == 0 ? "" : "±$(r3(t))")
    cab = vcat("Qué se comprueba", "Artículo", [dict_via[k] for k in col], con_tol ? ["Tol."] : String[])
    pares = unique((v.que, v.articulo) for v in V)
    filas = [vcat(q..., [de(q, k) for k in col], con_tol ? [tol_str(q)] : String[]) for q in pares]
    tabla(cab, filas)
end

"Recuento compacto de estados por vía de verificación."
function resumen(V)
    es = [e for e in ("exacto", "cercano", "se cumple", "difiere") if any(v -> v.estado == e, V)]
    cab = vcat("Vía", marca.(es)...)
    filas = [vcat(n, [count(v -> v.via == k && v.estado == e, V) for e in es])
             for (k, n) in VIAS_CONTRASTE if any(v -> v.via == k, V)]
    tabla(cab, filas)
end

"Tarjeta visual destacada para intuición geométrica, enunciados formales o lecturas operativas."
function tarjeta(tipo::String, titulo::String, cuerpo_html::String)
    paleta = Dict(
        "intuicion" => ("#1f5fa8", "rgba(31,95,168,0.07)", "Intuición geométrica"),
        "teorema"   => ("#1f3b73", "rgba(31,59,115,0.08)", "Resultado formal"),
        "prueba"    => ("#3d6b2c", "rgba(61,107,44,0.07)", "Demostración (Análisis Real)"),
        "lectura"   => ("#d96b00", "rgba(217,107,0,0.08)", "Lectura física y operativa"),
    )
    borde, fondo, etiq = get(paleta, tipo, ("#555555", "rgba(128,128,128,0.07)", tipo))
    enc = isempty(titulo) ? etiq : "$etiq — $titulo"
    HTML("""
    <div style="border-left:4px solid $borde;background:$fondo;padding:10px 14px;margin:8px 0;border-radius:0 6px 6px 0;line-height:1.48">
        <div style="font-weight:700;color:$borde;font-size:0.92em;letter-spacing:0.01em;margin-bottom:4px">$enc</div>
        <div style="font-size:0.95em">$cuerpo_html</div>
    </div>
    """)
end
