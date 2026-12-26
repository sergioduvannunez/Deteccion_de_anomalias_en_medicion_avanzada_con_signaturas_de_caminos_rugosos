# Ejecuta un cuaderno en Pluto sin navegador y resume cada celda.  Uso: julia ejecutar.jl cuaderno.jl [html]
import Pluto
ses = Pluto.ServerSession(); ses.options.server.launch_browser = false; ses.options.evaluation.workspace_use_distributed = true; ses.options.compiler.threads = "5"
t = @elapsed nb = Pluto.SessionActions.open(ses, abspath(ARGS[1]); run_async=false)
limpia(s) = replace(replace(replace(string(s), r"</tr>" => "\n"), r"</t[dh]>" => " | "), r"<[^>]*>" => "")
errores = 0
for c in nb.cells
    nombre = first(replace(c.code, r"\s+" => " "), 70)
    if c.errored; global errores += 1; b = c.output.body; println("✗ ", nombre, "\n    ", first(b isa Dict ? string(get(b, :msg, b)) : string(b), 900)); end
    length(c.output.body isa AbstractString || c.output.body isa Vector ? c.output.body : "") > 250_000 && println("TAMAÑO ", length(c.output.body) ÷ 1000, " kB ", nombre)
    if !c.errored && (occursin("<table", string(c.output.body)) && !startswith(c.code, "md") || (c.runtime !== nothing && c.runtime > 3e9)); println("── ", nombre, "  [", round(something(c.runtime, 0) / 1e9; digits=1), " s]"); end
    if !c.errored && !startswith(c.code, "md") && occursin("<table", string(c.output.body)) && length(string(c.output.body)) < 60_000; println(limpia(c.output.body)); end
end
println("CELDAS ", length(nb.cells), "  ERRORES ", errores, "  TIEMPO ", round(t; digits=1), " s")
ruta = nb.path; nb.path = "replicacion.jl"
if length(ARGS) > 1; write(ARGS[2], Pluto.generate_html(nb)); println("html ", filesize(ARGS[2]) ÷ 1024, " kB"); end
nb.path = ruta
Pluto.SessionActions.shutdown(ses, nb)
