"""Worked example 2: mixed-age second-life 4P group of LG M50-class cells, one cell at 80 % capacity (labelled ageing scenario,
k_R = 1.6, range 1.3-2.0). Duty: 7 periods of 600 s at 3C discharge then 1800 s at 1C recharge (labelled duty, not telemetry).
Compares the aged cell at an interior vs an edge position, and a design intervention (conductive inter-cell spreader, G_nb 0.05 -> 0.2 W/K).
Relative stress indicator only: S_j = int |I_j| exp(-Ea/Rg (1/T_j - 1/298.15)) dt / 3600 (A h), Ea in {20, 35, 50} kJ/mol as a sweep.
This is NOT a lifetime model and no ageing law is fitted."""
import json, numpy as np
from transition import case, metrics
Rg = 8.314
def stress(r, Ea):
    T = r["Tc"] + 273.15; w = np.exp(-Ea/Rg*(1/T - 1/298.15)); dt = np.diff(np.r_[0, r["t"]])[:, None]
    return (np.abs(r["I"])*w*dt).sum(0)/3600
cfgs = {"aged_interior": dict(aged_idx=1), "aged_edge": dict(aged_idx=0), "aged_interior_spreader": dict(aged_idx=1, G_nb=0.2)}
out = {}
for kR in (1.6, 1.3, 2.0):
    for name, kw in cfgs.items():
        r = case(nb=7, kR=kR, **kw); m = metrics(r)
        dt = np.diff(np.r_[0, r["t"]])
        row = dict(kR=kR, t_sat=m["t_sat"], peakT=r["Tc"].max(0).tolist(), time_above_50C_min=((r["Tc"] > 50)*dt[:, None]).sum(0).tolist(),
                   maxmin_dis=m["maxmin_dis_max"], aged_fresh=m["aged_fresh_dis"], Ah=(np.abs(r["I"])*dt[:, None]).sum(0).tolist(),
                   stress={str(int(Ea/1e3)): stress(r, Ea).tolist() for Ea in (20e3, 35e3, 50e3)}, E_ic_J=float(r["E_ic"]),
                   Erel=float(r["energy_rel_err"]), Qerr=float(r["charge_err_As"]))
        S = np.array(row["stress"]["35"]); row["stress_spread_35"] = float(S.max()/S.min())
        if kR == 1.6 and name == "aged_interior":   # snapshot for hand substitution at the first-saturation instant
            k = int(np.argmin(abs(r["t"] - min(m["t_sat"]))))
            row["snapshot"] = dict(t=float(r["t"][k]), Itot=float(r["Itot"][k]), I=r["I"][k].tolist(), Tc=r["Tc"][k].tolist(), soc=r["soc"][k].tolist(),
                                   V=float(r["V"][k]), q=r["q"][k].tolist(), fl=r["fl"][k].tolist())
        out[f"{name}_kR{kR}"] = row
        print(name, kR, json.dumps({k: row[k] for k in ("t_sat", "peakT", "time_above_50C_min", "maxmin_dis", "stress_spread_35")}), flush=True)
json.dump(out, open("ex2.json", "w"), indent=1, default=float)
