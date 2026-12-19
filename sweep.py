"""Gate E with a saturation-effect metric that does not depend on where in a burst the first jacket saturates.
For each configuration: coupled run vs the same run with latent heat x10 (no saturation). Effect = change in the current share
rho = I_s / I_ref (s = first-saturating cell, ref = other fresh cell with the latest finite saturation time, or, if none saturates, the unsaturated fresh cell with the highest final liquid fraction) during discharge after first saturation."""
import json, sys, numpy as np
from transition import case, metrics, pick_ref
base = dict(aged_idx=1, kR=1.6, G_nb=0.05, phi=(0.75,.5,.5,.75), h_out=20., Cb=3.0)
V = [("base", {})]
for k, vals in (("kR",[1.3,2.0]), ("G_nb",[0.01,0.2]), ("phi",[(0.6,.5,.5,.6),(1.0,.5,.5,1.0)]), ("h_out",[10.,40.]),
                ("Cb",[2.0]), ("aged_idx",[None,0]), ("Ea_ct",[40e3,70e3]), ("Ea_ohm",[5e3,25e3]), ("ids",[10e3,20e3]),
                ("Ric",[2e-3]), ("Rmul",[0.7,1.4]), ("T_amb",[25.])):
    for v in vals: V.append((f"{k}={v}", {k: v}))
part = int(sys.argv[1]); V = V[part::3]
res = []
for name, kw in V:
    cfg = dict(base); cfg.update(kw); nb = 7
    r = case(nb=nb, **cfg); c = case(nb=nb, Lmul=10.0, **cfg); m = metrics(r)
    ts = np.array(m["t_sat"]); row = dict(name=name, t_sat=ts.tolist(), peakT=float(r["Tc"].max()), peakT_ctrl=float(c["Tc"].max()),
          maxmin=m["maxmin_dis_max"], maxmin_ctrl=metrics(c)["maxmin_dis_max"], aged_fresh=m.get("aged_fresh_dis"),
          Erel=float(r["energy_rel_err"]), Qerr=float(r["charge_err_As"]), nonconv=int(r["nonconv"]))
    if np.isfinite(ts).any():
        s = int(np.argmin(ts)); fresh = [j for j in range(4) if j != cfg["aged_idx"] and j != s]
        ref, ref_unsat = pick_ref(ts, r["fl"][-1], fresh)
        t = r["t"]; dis = (r["Itot"] > 0) & (t >= ts[s])
        rf = r["I"][:, s]/r["I"][:, ref]; rc = c["I"][:, s]/c["I"][:, ref]
        d = rf - rc
        # same comparison just before saturation (latent-buffered stage) for contrast
        pre = (r["Itot"] > 0) & (t < ts[s]) & (t >= ts[s] - 2400)
        row.update(s=s, ref=ref, ref_unsaturated=ref_unsat, phase_in_burst_s=float(ts[s] % r["per"]), drho_after_mean=float(d[dis].mean()), drho_after_max=float(d[dis].max()),
                   drho_before_mean=float(d[pre].mean()), dT_after_max=float((r["Tc"][:, s]-r["Tc"][:, ref])[dis].max()),
                   dT_before_max=float((r["Tc"][:, s]-r["Tc"][:, ref])[pre].max()), kink=m["kink"])
    res.append(row); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "kink"}), flush=True)
json.dump(res, open(f"sweep_{part}.json", "w"), indent=1, default=float)
