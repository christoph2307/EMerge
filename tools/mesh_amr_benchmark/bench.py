"""AMR / meshing benchmark for EMerge.

Usage: python bench.py <model> <out.json> [key=value ...]

Runs: geometry -> generate_mesh (timed) -> adaptive_mesh_refinement (timed) -> run_sweep on the final mesh.
Extra key=value pairs are passed to adaptive_mesh_refinement (values eval'd), except keys starting with
'res' (resolution) and 'mesh_' (handled below).
"""
import json
import sys
import time

import numpy as np

import emerge as em

mm = 1e-3


def _kw(args):
    out = {}
    for a in args:
        k, v = a.split("=", 1)
        try:
            out[k] = eval(v)
        except Exception:
            out[k] = v
    return out


def post(model, res):
    """WR-90 with a copper post and a thin copper rod (conductor volumes, curved faces)."""
    a, b, L = 22.86 * mm, 10.16 * mm, 40 * mm
    box = em.geo.Box(a, L, b)
    p = em.geo.Cylinder(2 * mm, b, em.ZAX.construct_cs((a / 3, L / 2, 0))).set_material(em.lib.COPPER)
    r = em.geo.Cylinder(0.4 * mm, b, em.ZAX.construct_cs((2 * a / 3, L / 2 + 6 * mm, 0))).set_material(em.lib.COPPER)
    model.commit_geometry()
    model.mw.set_frequency_range(8e9, 12e9, 5)
    if res is not None:
        model.mw.set_resolution(res)
    model.generate_mesh()
    model.mw.bc.ModalPort(box.face("front"), 1)
    model.mw.bc.ModalPort(box.face("back"), 2)
    return 12e9


def filt(model, res):
    """Microstrip stepped impedance filter (demo 1)."""
    mil = 0.0254 * mm
    L0, L1, L2, L3 = 400, 660, 660, 660
    W0, W1, W2, W3 = 50, 128, 8, 224
    pcb = em.geo.PCB(62, unit=mil, material=em.Material(er=2.2), layers=3)
    pcb.new(0, 0, W0, (1, 0), trace_layer=1).store("p1").straight(L0, W0).straight(L1, W1).straight(L2, W2).straight(
        L3, W3
    ).straight(L2, W2).straight(L1, W1).straight(L0, W0).store("p2")
    p1 = pcb.modal_port(pcb.load("p1"), 1, height=0)
    p2 = pcb.modal_port(pcb.load("p2"), 2, height=0)
    polies = pcb.compile_paths(True)
    pcb.determine_bounds(leftmargin=0, topmargin=200, rightmargin=0, bottommargin=200)
    pcb.generate_pcb(True, merge=True)
    model.commit_geometry()
    if res is not None:
        model.mw.set_resolution(res)
    model.mw.set_frequency_range(0.2e9, 8e9, 5)
    model.mesher.set_boundary_size(polies, 1.5 * mm)
    model.mesher.set_face_size(p1, 1.0 * mm)
    model.mesher.set_face_size(p2, 1.0 * mm)
    model.generate_mesh()
    return 8e9


def patch(model, res):
    """Inset fed patch antenna in an air sphere with an ABC (demo 4), lumped port."""
    Wp, Lp, wl, ws, ls = 53 * mm, 52 * mm, 3.2 * mm, 7 * mm, 15.5 * mm
    wsub = hsub = 100 * mm
    th = 1.524 * mm
    diel = em.geo.Box(wsub, hsub, th, position=(-wsub / 2, -hsub / 2, -th))
    air = em.geo.Sphere(100 * mm).background()
    rp = em.geo.XYPlate(Wp, Lp, position=(-Wp / 2, -Lp / 2, 0))
    gnd = em.geo.XYPlate(wsub, hsub, position=(-wsub / 2, -hsub / 2, -th)).set_material(em.lib.PEC)
    c1 = em.geo.XYPlate(ws, ls, position=(-wl / 2 - ws, -Lp / 2, 0))
    c2 = em.geo.XYPlate(ws, ls, position=(wl / 2, -Lp / 2, 0))
    line = em.geo.XYPlate(wl, ls, position=(-wl / 2, -Lp / 2, 0))
    port = em.geo.Plate(np.array([-wl / 2, -Lp / 2, -th]), np.array([wl, 0, 0]), np.array([0, 0, th]))
    rp = em.geo.add(em.geo.remove(em.geo.remove(rp, c1), c2), line)
    rp.set_material(em.lib.PEC)
    diel.set_material(em.Material(3.38))
    if res is not None:
        model.mw.set_resolution(res)
    model.mw.set_frequency_range(1.5e9, 1.65e9, 5)
    model.commit_geometry()
    model.mesher.set_boundary_size(rp, 2 * mm)
    model.mesher.set_face_size(port, 1 * mm)
    model.generate_mesh()
    model.mw.bc.LumpedPort(port, 1, width=wl, height=th, direction=em.ZAX, Z0=50)
    model.mw.bc.AbsorbingBoundary(air.boundary())
    return 1.65e9


def gap(model, res):
    """Gap coupled microstrip: two lines with a 0.1 mm series gap (narrow gap between different conductors)."""
    pcb = em.geo.PCB(0.508, unit=mm, material=em.Material(er=3.38))
    pcb.new(0, 0, 1.1, (1, 0)).store("p1").straight(10).store("e1")
    pcb.new(10.1, 0, 1.1, (1, 0)).straight(10).store("p2")
    pcb.compile_paths(merge=False)
    pcb.determine_bounds(topmargin=5, bottommargin=5)
    pcb.generate_pcb()
    pcb.generate_air(4)
    pcb.modal_port(pcb["p1"], 1, width_multiplier=5, height=4)
    pcb.modal_port(pcb["p2"], 2, width_multiplier=5, height=4)
    model.commit_geometry()
    model.mw.set_frequency_range(2e9, 10e9, 5)
    if res is not None:
        model.mw.set_resolution(res)
    model.generate_mesh()
    return 10e9


MODELS = dict(post=post, filt=filt, patch=patch, gap=gap)


def main():
    name, out = sys.argv[1], sys.argv[2]
    kw = _kw(sys.argv[3:])
    res = kw.pop("res", None)
    amr = kw.pop("amr", True)
    mesher_opts = {k[5:]: kw.pop(k) for k in list(kw) if k.startswith("mesh_")}
    device = kw.pop("device", None)
    em.cleanup()
    model = em.Simulation("Bench_" + name, loglevel=kw.pop("loglevel", "WARNING"))
    if device is not None:
        model.set_device(device)
    for k, v in mesher_opts.items():
        if k == "alg":
            model.mesher.set_algorithm(getattr(em.Algorithm3D, v), 4)
        else:
            setattr(model.mesher, k, v)
    t0 = time.perf_counter()
    fmax = MODELS[name](model, res)
    t_mesh = time.perf_counter() - t0
    n0 = model.mesh.n_tets
    result = dict(model=name, n_tets_initial=int(n0), t_mesh=t_mesh, kwargs={k: repr(v) for k, v in kw.items()}, res=res)
    t1 = time.perf_counter()
    passes = []
    if amr:
        from loguru import logger

        def sink(msg):
            m = msg.record["message"]
            if m.startswith("Pass ") and "Convergence" in m:
                passes.append(m)

        hid = logger.add(sink, level="INFO")
        kw.setdefault("max_steps", 10)
        kw.setdefault("max_tets", 600_000)
        model.adaptive_mesh_refinement(frequency=fmax, **kw)
        logger.remove(hid)
    t_amr = time.perf_counter() - t1
    result["amr_report"] = getattr(model, "amr_report", None)
    result["mesher_report"] = getattr(model.mesher, "report", None)
    result["device"] = device
    t2 = time.perf_counter()
    data = model.mw.run_sweep()
    t_sweep = time.perf_counter() - t2
    g = data.scalar.grid
    nports = len(model.mw.bc.oftype(em._emerge.physics.microwave.bcs.port_bcs.PortBC)) if False else None
    S = {}
    for i in (1, 2):
        for j in (1, 2):
            try:
                s = np.asarray(g.S(i, j))
                S[f"S{i}{j}"] = [[float(z.real), float(z.imag)] for z in s.ravel()]
            except Exception:
                pass
    result.update(
        n_tets_final=int(model.mesh.n_tets),
        t_amr=t_amr,
        t_sweep=t_sweep,
        n_passes=len(passes) + 1 if amr else 0,
        passes=passes,
        freq=[float(f) for f in np.asarray(g.freq).ravel()],
        S=S,
    )
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k not in ("S", "passes", "amr_report")}))


if __name__ == "__main__":
    main()
