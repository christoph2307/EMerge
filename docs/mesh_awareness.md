# Situational awareness of the mesh and the adaptive refinement

[Written by Claude]

EMerge meshes with GMSH and refines adaptively with AURA. GMSH only sees curves, faces and volumes, and the
adaptive refinement used to refine wherever the field residual was large. These changes let both use what the
simulation knows: the element order, which bodies are conductors, which faces are ports, which S-parameters the
refinement is for, and how the S-parameters converged in the previous passes. The goal is fewer tetrahedra and
fewer solve passes for the same accuracy.

## Initial mesh

| Change | Default | Switch |
|---|---|---|
| Distance refinements (`set_boundary_size`, `set_trace_refinement`, `refine_conductor_edge`) are merged into one gmsh field per size | on | — |
| Lossy volumes solved inside (0 < σ ≤ 10⁴ S/m): the mesh at their boundary is refined to the skin depth where that is finer than the wavelength size (at most 10×) | on | `model.mesher.set_conductor_meshing(skin_depth_factor=...)` |
| The resolution limit depends on the element order: second order elements accept up to 0.8 λ (first order 0.5 λ). The default stays 0.33 λ. | — | `model.mw.set_resolution(x)` |
| Curvature sizing by chord deviation (sag), as AEDT's surface approximation: h = √(8 R δ), between 10 and 6 segments per 2π, δ = λ/400 | off | `model.mesher.set_curvature_meshing("deviation")` |
| Narrow gaps between different conductors are meshed with `quality` elements across | off | `model.mesher.set_gap_refinement()` |
| Refinement along all conducting sheet edges | off | `model.mesher.set_edge_refinement(0.1)` |

Benchmarked and not made default: a 0.5 λ initial resolution for second order elements and the deviation based
curvature sizing. Both start coarser, and on a waveguide with a thin copper rod they left an S-parameter error
(0.028 against 0.015 of the reference) that the refinement did not remove: the faceting of curved surfaces is
invisible to the error estimate. A coarse mesh inside good conductors was removed again: it changed nothing,
because their wavelength size already is the free space size.

`model.mesher.report` lists what was applied after `generate_mesh()`.

## Adaptive mesh refinement

`Simulation.adaptive_mesh_refinement` has these new arguments:

| Argument | Default | What it does |
|---|---|---|
| `growth` | `"predict"` | Fits the history of max \|ΔS\| to C·N⁻ᵖ (N tets) and grows the mesh to the size that is predicted to converge, clamped by `growth_limits` `(0.1, 1.0)`. Without a usable history (the first pass, or a \|ΔS\| that stalls or falls slower than N⁻⁰·⁵, where extrapolating would ask for an enormous mesh): `"bulk"`. A pass never plans more than `max_tets`. The old behaviour is `growth=0.3`. |
| `growth="bulk"`, `bulk_theta` | 0.6 | Dörfler marking: the smallest set of tets that holds `bulk_theta` of the squared error is refined, so a local hot spot gives a small growth. |
| `indicator` | `"goal"` | Goal oriented: with the solution of port i as the adjoint for S_ij (reciprocity), the error of S_ij is bounded by Σ η(E_j)·η(E_i). `"max"` is the old indicator. |
| `targets` | `None` | S-parameters that matter, e.g. `[(2, 1)]`: then only regions where both port fields have error are refined. |
| `port_tolerance` | `1e-3` | The relative change of the propagation constants of every `ModalPort`/`WavePort` mode between passes. Above it the pass does not count as converged and the tets at the port face are refined. `None` switches it off. |
| `reuse_port_modes` | `True` | Port faces are never smoothed or flipped by the refinement (they are only split), and a port face that a pass did not refine keeps its modes instead of solving them again. |

The error is no longer refined inside surface impedance conductors and void volumes: their field is not part
of the solution. `model.amr_report` holds per pass: tets, solve, estimate and refinement times, max |ΔS|, the
growth and the port convergence.

## GPU

SPARTA, the default solver, runs on Vulkan GPUs, which includes AMD Radeon integrated graphics (e.g. the
Radeon 780M) and Intel Iris Xe / Arc graphics with a Vulkan driver:

```python
model.set_device("GPU")      # or "HYBRID": GPU and CPU together
```

Check that SPARTA sees the GPU with `python -c "import sparta; print(sparta.gpu_status())"`. On Linux this
needs the Vulkan loader (`libvulkan1`) and Mesa's RADV (AMD) or ANV (Intel) driver; on Windows the vendor
graphics driver. The GPU factorization is single precision with iterative refinement. Integrated GPUs share the
memory bandwidth of the CPU, so measure `"GPU"`, `"HYBRID"` and `"CPU"` on your own models.

## Benchmark

Four models (`tools/mesh_amr_benchmark`), adaptive refinement at the highest frequency with |ΔS| limits 0.02, 0.01,
0.005 and 0.0025, then a 5 point sweep on the final mesh. Error: max |S − S_ref| over all S-parameters and
frequencies, against a fine reference of the old EMerge (resolution 0.2, |ΔS| ≤ 0.002, 56k–145k tets). Time:
mesh + adaptive refinement, 4 cores, SPARTA (CPU). Old = EMerge 3.0.10, new = this branch, default arguments.

| Model | \|ΔS\| limit | Old: tets / s / error | New: tets / s / error |
|---|---|---|---|
| WR-90 + copper posts | 0.02 | 7 431 / 3.1 / 0.015 | 6 210 / 2.3 / 0.014 |
| | 0.005 | 7 431 / 2.9 / 0.015 | 6 210 / 2.0 / 0.014 |
| | 0.0025 | 9 793 / 5.6 / 0.013 | 14 357 / 12.5 / 0.022 |
| Stepped impedance filter | 0.02 | 21 976 / 12.1 / **0.176** | 26 125 / 17.3 / 0.094 |
| | 0.01 | 28 865 / 19.4 / **0.170** | 36 212 / 15.3 / 0.060 |
| | 0.005 | 147 455 / 127 / 0.003 | 52 638 / 43 / 0.042 |
| | 0.0025 | 147 455 / 140 / 0.003 | 90 865 / 112 / 0.018 |
| Gap coupled microstrip | 0.02 | 4 885 / 4.0 / 0.038 | 8 729 / 7.3 / 0.018 |
| | 0.005 | 8 457 / 6.5 / 0.018 | 14 939 / 8.2 / 0.011 |
| | 0.0025 | 19 251 / 16.2 / 0.014 | 53 743 / 43.5 / 0.010 |
| Patch antenna (ABC) | 0.02 | 23 983 / 9.4 / 0.135 | 15 459 / 5.6 / 0.348 |
| | 0.005 | 41 157 / 22.5 / 0.027 | 63 847 / 32.4 / 0.032 |
| | 0.0025 | 41 157 / 25.0 / 0.027 | 136 861 / 125 / 0.026 |

- The old fixed 30 % growth declared the filter converged at |ΔS| ≤ 0.01 with an S-parameter error of 0.17:
  small steps change S little even when it is far off. The predicted growth takes larger steps after a large
  |ΔS| and reaches an error ≤ 0.05 in 43 s instead of 127 s.
- On the waveguide with posts the new defaults reach the same accuracy with 16 % fewer tets.
- On the patch antenna the new defaults are slower for the same error (about 1.4×), and at |ΔS| ≤ 0.02 they
  stop earlier at a larger error. Use `growth=0.3` there if that matters.
- The error estimate takes 1–3 % of a pass; most of a pass is the factorization (SPARTA), port modes and assembly.

