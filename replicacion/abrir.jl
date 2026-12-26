# Abre el cuaderno en el navegador.
import Pluto
Pluto.run(notebook=joinpath(@__DIR__, "replicacion.jl"), threads=string(max(1, Sys.CPU_THREADS - 2)))
