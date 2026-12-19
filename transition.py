"""Controlled comparison and first-saturation transition test (bursts with recharge between them)."""
import json, sys, numpy as np
from dataclasses import replace
from params import m50_bank, jacket
from coupled import Pack, first_saturation

N = 4
def load(Cb=3.0, ton=600., Cch=1.0, rest=0.0):
    tch = ton*Cb/Cch; per = ton+tch+rest
    def It(t):
        s = t % per
        return N*5*Cb if s < ton else (-N*5*Cch if s < ton+tch else 0.0)
    return It, per

def case(aged_idx=1, kR=1.6, cap=0.8, latent=True, Lmul=1.0, equal=False, Ea_ohm=None, Ea_ct=None,
         phi=(0.75,.5,.5,.75), G_nb=0.05, h_out=20., Cb=3.0, nb=5, dt=2.0, T_amb=30., Ric=0.5e-3, Rmul=1.0, ids=None, rev=0.0, rev_const=None):
    b = m50_bank(N, aged_idx, kR=kR, cap=cap, Ea_ohm=Ea_ohm, Ea_ct=Ea_ct, Ric=Ric, Rmul=Rmul, ids=ids)
    p = jacket(h_out=h_out, T_amb=T_amb, dt=dt); p = replace(p, L=p.L*Lmul)
    pk = Pack(b, p, phi=phi, G_nb=G_nb, latent=latent, rev=rev, rev_const=rev_const)
    It, per = load(Cb)
    r = pk.run(It, nb*per, dt, np.full(N, 0.9), prescribed_equal=equal)
    r["per"] = per; r["aged_idx"] = aged_idx; r["Itot_fn"] = It
    return r

def pick_ref(ts, fl_end, cand):
    """Reference cell for the current ratio: the other fresh cell whose jacket saturates last (latest finite t_sat).
    If none of them saturates, the one with the highest liquid fraction at the end of the run (an unsaturated comparator)."""
    cand = list(cand)
    if not cand: return None, False
    fin = [j for j in cand if np.isfinite(ts[j])]
    if fin: return max(fin, key=lambda j: ts[j]), False
    return max(cand, key=lambda j: fl_end[j]), True

def metrics(r, W=120.):
    t, I, Tc = r["t"], r["I"], r["Tc"]
    ai = r["aged_idx"]; fresh = [j for j in range(N) if j != ai]
    ts = first_saturation(r); s = int(np.argmin(ts)); tsat = ts[s]
    out = dict(t_sat=ts.tolist(), first=s)
    dis = r["Itot"] > 0
    Iabs = np.abs(I)
    out["maxmin_dis_max"] = float((Iabs[dis].max(1)/Iabs[dis].min(1)).max())
    if ai is not None:
        ag = I[:, ai]/I[:, fresh].mean(1)
        out["aged_fresh_dis"] = [float(ag[dis].min()), float(ag[dis].max())]
    if not np.isfinite(tsat):
        out["kink"] = None; return out
    others = [j for j in fresh if j != s]; ref, ref_unsat = pick_ref(ts, r["fl"][-1], others)
    if ref is None:
        out["kink"] = None; return out
    rho = I[:, s]/I[:, ref]
    dT = Tc[:, s] - Tc[:, ref]
    seg = r["Itot"]
    k0 = np.argmin(abs(t - tsat))
    lo = k0; hi = k0
    while lo > 0 and seg[lo-1] == seg[k0] and t[k0]-t[lo-1] <= W: lo -= 1
    while hi < len(t)-1 and seg[hi+1] == seg[k0] and t[hi+1]-t[k0] <= W: hi += 1
    def slope(a, b_):
        if b_-a < 5: return np.nan
        return float(np.polyfit(t[a:b_+1], rho[a:b_+1], 1)[0]*3600)
    def slopeT(a, b_):
        if b_-a < 5: return np.nan
        return float(np.polyfit(t[a:b_+1], dT[a:b_+1], 1)[0]*60)
    out["kink"] = dict(sat_cell=s, ref_cell=ref, ref_unsaturated=ref_unsat, load_A=float(seg[k0]), window_s=[float(t[lo]-tsat), float(t[hi]-tsat)],
        rho_at_sat=float(rho[k0]), slope_before_per_h=slope(lo, k0), slope_after_per_h=slope(k0, hi),
        dT_slope_before_K_per_min=slopeT(lo, k0), dT_slope_after_K_per_min=slopeT(k0, hi),
        rho_before=float(rho[lo]), rho_after=float(rho[hi]))
    return out

def phases(r):
    """Aged/fresh and max/min ratio at the phases the brief asks for (discharge mid-burst values)."""
    t, I = r["t"], r["I"]; ai = r["aged_idx"]; fresh=[j for j in range(N) if j!=ai]
    ts = first_saturation(r); tsat = ts.min(); per = r["per"]
    fl = r["fl"]
    def at(tt):
        k = int(np.argmin(abs(t-tt))); Ik=I[k]
        d = dict(t=float(t[k]), Itot=float(r["Itot"][k]), I=Ik.round(3).tolist(), maxmin=float(np.abs(Ik).max()/np.abs(Ik).min()),
                 Tc=r["Tc"][k].round(2).tolist(), fl=fl[k].round(3).tolist())
        if ai is not None: d["aged_over_fresh"] = float(Ik[ai]/Ik[fresh].mean())
        return d
    first_melt = t[np.argmax(fl.max(1) > 0.001)]
    P = {"before_melt": at(min(60., first_melt-10)), "during_clamp": at(first_melt + 0.5*(tsat-first_melt) if np.isfinite(tsat) else first_melt+300),
         "just_before_first_full_melt": at(tsat-10) if np.isfinite(tsat) else None, "at_first_saturation": at(tsat) if np.isfinite(tsat) else None,
         "after_first_saturation_120s": at(tsat+120) if np.isfinite(tsat) else None}
    P["mid_burst_each"] = [at(k*per+300) for k in range(int(round(t[-1]/per)))]
    return P

if __name__ == "__main__":
    res = {}
    base = dict()
    runs = {
      "C1_fresh_noPCM": dict(aged_idx=None, latent=False),
      "C2_mixed_noPCM": dict(latent=False),
      "C3_mixed_PCM_equalI": dict(equal=True),
      "C4_mixed_PCM_coupled": dict(),
      "C4b_fresh_PCM_coupled": dict(aged_idx=None),
      "CTRL_noSat_Lx10": dict(Lmul=10.0),
      "CTRL_isothermalR_Ea0": dict(Ea_ohm=0.0, Ea_ct=0.0),
      "C4_aged_edge": dict(aged_idx=0),
    }
    store = {}
    for name, kw in runs.items():
        r = case(**kw); store[name] = r
        m = metrics(r); m["phases"] = phases(r)
        m["checks"] = dict(energy_rel_err=float(r["energy_rel_err"]), charge_err_As=r["charge_err_As"], nonconv=r["nonconv"], max_picard=r["max_picard"])
        m["peakT"] = float(r["Tc"].max())
        res[name] = m
        k = m.get("kink")
        print(name, "tsat", np.round(m["t_sat"]), "maxmin %.3f"%m["maxmin_dis_max"], "peakT %.1f"%m["peakT"],
              "aged/fresh", np.round(m.get("aged_fresh_dis", [np.nan]),3),
              ("kink cell%d ref%d slope %.3f -> %.3f /h, dTslope %.3f -> %.3f K/min, rho %.3f->%.3f"%(k["sat_cell"],k["ref_cell"],k["slope_before_per_h"],k["slope_after_per_h"],k["dT_slope_before_K_per_min"],k["dT_slope_after_K_per_min"],k["rho_before"],k["rho_after"]) if k else ""), m["checks"])
    np.savez_compressed("transition_runs.npz", **{f"{n}__{k}": v for n, r in store.items() for k, v in r.items() if isinstance(v, np.ndarray)})
    json.dump(res, open("transition.json","w"), indent=1, default=float)
