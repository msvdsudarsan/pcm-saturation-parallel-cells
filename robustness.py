"""Robustness runs: reversible heat, geometry-derived G_nb and phi, and a joint parameter ensemble.
Same saturation-effect metric as sweep.py (coupled run vs latent heat x10 control)."""
import json, sys, numpy as np
from transition import case, metrics, pick_ref
geo = json.load(open("geometry.json"))
Gair = {c["gap_mm"]: c["G_total"] for c in geo["cases"] if c["medium"] == "air"}
Gfill = {c["medium"]: c["G_total"] for c in geo["cases"] if c["medium"] != "air"}
pg = (round(geo["phi_edge"], 3), round(geo["phi_interior"], 3), round(geo["phi_interior"], 3), round(geo["phi_edge"], 3))
base = dict(aged_idx=1, kR=1.6, G_nb=0.05, phi=(0.75,.5,.5,.75), h_out=20., Cb=3.0)
V = [("base", {}), ("rev=ORegan", dict(rev=1.0)), ("rev=+0.4mV/K", dict(rev=1.0, rev_const=0.4e-3)),
     ("rev=-0.4mV/K", dict(rev=1.0, rev_const=-0.4e-3)),
     ("geo air 0.2mm", dict(G_nb=Gair[0.2], phi=pg)), ("geo air 0.5mm", dict(G_nb=Gair[0.5], phi=pg)),
     ("geo air 1.0mm", dict(G_nb=Gair[1.0], phi=pg)), ("geo filler k=0.5", dict(G_nb=Gfill["filler k=0.5"], phi=pg)),
     ("geo filler k=1", dict(G_nb=Gfill["filler k=1.0"], phi=pg)), ("geo filler k=3", dict(G_nb=Gfill["filler k=3.0"], phi=pg)),
     ("geo air 0.5mm + rev", dict(G_nb=Gair[0.5], phi=pg, rev=1.0)),
     ("geo air 0.5mm, aged at edge", dict(G_nb=Gair[0.5], phi=pg, aged_idx=0))]
for ids in (10e3, 15e3, 20e3):
    for kR in (1.3, 1.6, 2.0):
        if (ids, kR) != (15e3, 1.6): V.append((f"ens ids={int(ids/1e3)}k kR={kR}", dict(ids=ids, kR=kR, G_nb=Gair[0.5], phi=pg, rev=1.0)))
part, npart = int(sys.argv[1]), int(sys.argv[2]); V = V[part::npart]
res = []
for name, kw in V:
    cfg = dict(base); cfg.update(kw); nb = 7
    r = case(nb=nb, **cfg); c = case(nb=nb, Lmul=10.0, **cfg); m = metrics(r)
    ts = np.array(m["t_sat"]); ai = cfg["aged_idx"]
    row = dict(name=name, cfg={k: v for k, v in cfg.items()}, t_sat=ts.tolist(), order=[int(i) for i in np.argsort(ts)],
               t_sat_ctrl_equal=None, peakT=float(r["Tc"].max()), peakT_ctrl=float(c["Tc"].max()),
               maxmin=m["maxmin_dis_max"], Erel=float(r["energy_rel_err"]), Qerr=float(r["charge_err_As"]), nonconv=int(r["nonconv"]))
    if np.isfinite(ts).any():
        s = int(np.argmin(ts)); fresh = [j for j in range(4) if j != ai and j != s]
        ref, ref_unsat = pick_ref(ts, r["fl"][-1], fresh)
        t = r["t"]; dis = (r["Itot"] > 0) & (t >= ts[s]); pre = (r["Itot"] > 0) & (t < ts[s]) & (t >= ts[s] - 2400)
        d = r["I"][:, s]/r["I"][:, ref] - c["I"][:, s]/c["I"][:, ref]
        lag = np.sort(ts[np.isfinite(ts)])
        row.update(s=s, ref=ref, ref_unsaturated=ref_unsat, aged_first=bool(s == ai), drho_after_mean=float(d[dis].mean()), drho_after_max=float(d[dis].max()),
                   drho_before_mean=float(d[pre].mean()), dT_after_max=float((r["Tc"][:, s]-r["Tc"][:, ref])[dis].max()),
                   lag_others_s=[float(x - lag[0]) for x in lag[1:]])
    # equal-current control for the ordering claim
    e = case(nb=nb, equal=True, **cfg); te = np.array(metrics(e)["t_sat"]); row["t_sat_equal"] = te.tolist()
    row["first_equal"] = int(np.argmin(te)) if np.isfinite(te).any() else None
    res.append(row); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "cfg"}), flush=True)
json.dump(res, open(f"robustness_{part}.json", "w"), indent=1, default=float)
