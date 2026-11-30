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
| Resolution from the element order: 0.5 λ for second order elements (20/30 DoF per tet), 0.33 λ for first order | on | `model.mw.set_resolution(x)` sets it explicitly, `None` restores the default |
| Curvature sizing by chord deviation (sag), as AEDT's surface approximation: h = √(8 R δ), never finer than 10 and never coarser than 6 segments per 2π, δ = λ/400 | on | `model.mesher.set_curvature_meshing("segments")` restores the gmsh rule |
| Good conductors (σ > 10⁴ S/m, modelled by a surface impedance) are meshed coarsely inside | on | `model.mesher.set_conductor_meshing(coarse=False)` |
| Lossy volumes solved inside (0 < σ ≤ 10⁴ S/m): the mesh at their boundary is refined to the skin depth where that is finer than the wavelength size (at most 10×) | on | `set_conductor_meshing(skin_depth_factor=...)` |
| Distance refinements (`set_boundary_size`, `set_trace_refinement`, `refine_conductor_edge`) are merged into one gmsh field per size | on | — |
| Narrow gaps between different conductors are meshed with `quality` elements across | off | `model.mesher.set_gap_refinement()` |
| Refinement along all conducting sheet edges | off | `model.mesher.set_edge_refinement(0.1)` |

`model.mesher.report` lists what was applied after `generate_mesh()`.

## Adaptive mesh refinement

`Simulation.adaptive_mesh_refinement` has these new arguments:

| Argument | Default | What it does |
|---|---|---|
| `growth` | `"predict"` | Fits the history of max \|ΔS\| to C·N⁻ᵖ (N tets) and grows the mesh to the size that is predicted to converge, clamped by `growth_limits` (now `(0.1, 1.5)`). Before there is a history (first pass): `"bulk"`. The old behaviour is `growth=0.3, growth_limits=(0.1, 1.0)`. |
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

Draft: the benchmark is still running. Defaults may still change (the 0.5 λ resolution default is under review).
