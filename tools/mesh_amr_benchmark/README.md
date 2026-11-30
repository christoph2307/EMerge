# Mesh / adaptive refinement benchmark

[Written by Claude]

`bench.py <model> <out.json> [key=value ...]` builds one of four models (`post`: WR-90 with copper posts,
`filt`: microstrip stepped impedance filter, `patch`: patch antenna with ABC, `gap`: gap coupled microstrip),
meshes it, runs `adaptive_mesh_refinement` and a 5 point sweep on the final mesh, and writes tets, times, the
per pass report and the S-parameters. Keys go to `adaptive_mesh_refinement` (values are Python literals, strings
quoted: `indicator="'max'"`), except `res=` (resolution), `amr=False`, `device=GPU|CPU|HYBRID`
(`model.set_device`) and `mesh_<attribute>=` (Mesher attributes, `mesh_alg=HXT` for the 3D algorithm).

`run_sweep.sh` runs every model at the |ΔS| limits 0.02, 0.01, 0.005, 0.0025 for the reference and the new
EMerge; `analyze_sweep.py` prints tets, time and max |S − S_ref| per run, and the time to reach an error.
The reference S-parameters come from a fine run of the old EMerge (`ref/`, resolution 0.2, |ΔS| ≤ 0.002).
