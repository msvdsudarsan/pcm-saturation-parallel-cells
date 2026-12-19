"""Base burst case with a cell-jacket interface resistance equal, per unit area, to the value fitted in deng_check.py.
Runs: coupled, latent-heat control (L x 10) and equal-current, seven bursts each. Writes interface_check_<part>.json.
Usage: python interface_check.py <part 0|1|2>"""
import json, sys, numpy as np
import params, transition
from transition import case, metrics, pick_ref
dc = json.load(open("deng_check.json"))
A_deng = 2 * np.pi * 0.009 * 0.065
GAP = dc["Rc_fit_K_per_W"] * A_deng * 0.026          # equivalent air film thickness (m), same resistance per area
_j = params.jacket
transition.jacket = lambda **kw: _j(gap=GAP, **kw)

def summary():
    """Merge the three parts and compute the current-ratio shift as in sweep.py."""
    r = np.load("interface_check_0.npz"); c = np.load("interface_check_1.npz")
    J = [json.load(open(f"interface_check_{k}.json")) for k in range(3)]
    ts = np.array(J[0]["t_sat"]); s = int(np.argmin(ts)); fresh = [j for j in range(4) if j != 1 and j != s]
    ref, ref_unsat = pick_ref(ts, r["fl"][-1], fresh)
    t = r["t"]; dis = (r["Itot"] > 0) & (t >= ts[s]); pre = (r["Itot"] > 0) & (t < ts[s]) & (t >= ts[s] - 2400)
    d = r["I"][:, s] / r["I"][:, ref] - c["I"][:, s] / c["I"][:, ref]
    te = np.array(J[2]["t_sat"])
    out = dict(gap_m=J[0]["gap_m"], Rc_per_area_m2K_per_W=J[0]["Rc_per_area_m2K_per_W"],
               coupled=dict(t_sat=J[0]["t_sat"], first=s, ref=ref, ref_unsaturated=ref_unsat, peakT=J[0]["peakT"],
                            drho_after_mean=float(d[dis].mean()), drho_after_max=float(d[dis].max()), drho_before_mean=float(d[pre].mean())),
               control=dict(peakT=J[1]["peakT"], t_sat=J[1]["t_sat"]),
               equal_current=dict(t_sat=J[2]["t_sat"], first=int(np.argmin(te)), peakT=J[2]["peakT"]),
               checks=dict(Erel=[j["Erel"] for j in J], nonconv=[j["nonconv"] for j in J]))
    json.dump(out, open("interface_check.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(); sys.exit()
    part = int(sys.argv[1]); nb = 7
    kw = [dict(), dict(Lmul=10.0), dict(equal=True)][part]
    r = case(nb=nb, **kw)
    out = dict(gap_m=GAP, Rc_per_area_m2K_per_W=dc["Rc_fit_K_per_W"] * A_deng, peakT=float(r["Tc"].max()), Erel=float(r["energy_rel_err"]), nonconv=int(r["nonconv"]))
    m = metrics(r); out["t_sat"] = m["t_sat"]; out["maxmin"] = m["maxmin_dis_max"]
    np.savez_compressed(f"interface_check_{part}.npz", t=r["t"], I=r["I"], Itot=r["Itot"], Tc=r["Tc"], fl=r["fl"])
    json.dump(out, open(f"interface_check_{part}.json", "w"), indent=1, default=float)
    print(json.dumps(out, default=float))
