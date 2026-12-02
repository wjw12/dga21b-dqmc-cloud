"""Make a fresh-run-only copy of the Julia driver with raw spin-field capture."""
from pathlib import Path
import sys

source = Path(__file__).resolve().parents[2] / "dqmc_run.jl"
text = source.read_text()
anchor = "    for measurement in n_measurements:N_measurements"
assert text.count(anchor) == 1
text = text.replace(anchor, '''    @assert !simulation_info.resuming && !dens
    @assert hst_parameters.sites == collect(1:Lx*Ly)
    field_io = open(joinpath(datafolder, "fields.i8"), "w")
''' + anchor)
anchor = "        t_b = time()"
assert text.count(anchor) == 1
text = text.replace(anchor, "        write(field_io, Int8.(hst_parameters.s))\n" + anchor)
text = text.replace("    s = status(true, N_measurements)", "    close(field_io)\n    s = status(true, N_measurements)")
Path(sys.argv[1]).write_text(text)
