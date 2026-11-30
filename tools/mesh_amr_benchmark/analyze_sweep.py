import glob, json, os, numpy as np
H=os.path.dirname(os.path.abspath(__file__))
def S(d): return {k: np.array([complex(*z) for z in v]) for k,v in d["S"].items()}
rows={}
for f in glob.glob(H+"/sweep/*.json"):
    m,c,conv=os.path.basename(f)[:-5].split("__")
    d=json.load(open(f)); r=json.load(open(f"{H}/ref/{m}.json"))
    a,b=S(d),S(r); e=max(float(np.max(np.abs(a[k]-b[k]))) for k in b if k in a)
    rows.setdefault(m,{}).setdefault(c,[]).append((float(conv),d["n_tets_final"],d["t_mesh"]+d["t_amr"],d["t_sweep"],e,d["n_passes"]))
for m in sorted(rows):
    print(f"\n== {m}  (error = max|S-Sref|, time = mesh+AMR s)")
    print(f"{'config':9}" + "".join(f" | conv {c:<6} tets  time   err" for c in (0.02,0.01,0.005,0.0025)))
    for c in ("baseline","new","new2","fixed","res033","max"):
        if c not in rows[m]: continue
        d={x[0]:x for x in rows[m][c]}
        print(f"{c:9}"+"".join(f" | {'':5}{d[k][1]:7d} {d[k][2]:5.1f} {d[k][4]:.3f}" if k in d else f" | {'missing':>25}" for k in (0.02,0.01,0.005,0.0025)))
    # cost to reach error thresholds
    for thr in (0.05,0.02,0.01):
        out=[]
        for c in ("baseline","new","new2","fixed","res033","max"):
            pts=[x for x in rows[m].get(c,[]) if x[4]<=thr]
            out.append(f"{c}: " + (f"{min(p[2] for p in pts):5.1f}s/{min(p[1] for p in pts)}" if pts else "  never"))
        print(f"  reach err<={thr}: " + ", ".join(out))
