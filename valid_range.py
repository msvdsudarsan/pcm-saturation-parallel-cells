"""Validated operating range of the electrical model (from the Klein-Park transfer test) and where the robustness runs sit relative to it."""
import json, numpy as np
from transition import case, metrics
K = json.load(open('kp_transfer.json'))['bv']; R = np.array(K['rows'])          # T_amb, dT, C-rate, model/meas hot-cold ratios
err = np.maximum(abs(R[:, 3]-R[:, 4]), abs(R[:, 5]-R[:, 6]))
tab = []
for dT in (5, 10, 20):
    for c in (0.2, 0.5, 1.0):
        k = (R[:, 1] == dT) & (R[:, 2] == c)
        tab.append(dict(dT=dT, C=c, maxerr=float(err[k].max()), model_below_meas=int((R[k, 3] < R[k, 4]).sum()), n=int(k.sum())))
S = {r['name']: r for r in json.load(open('robustness.json'))}
out = dict(kp=tab, runs={})
for name in ('base', 'geo air 0.5mm + rev'):
    cfg = dict(S[name]['cfg']); cfg = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()}
    r = case(nb=7, **cfg); c = case(nb=7, Lmul=10.0, **cfg); m = metrics(r); ts = np.array(m['t_sat'])
    s, ref = S[name]['s'], S[name]['ref']; t = r['t']; dis = (r['Itot'] > 0) & (t >= ts[s])
    dT = r['Tc'].max(1) - r['Tc'].min(1); dTsr = r['Tc'][:, s] - r['Tc'][:, ref]
    d = r['I'][:, s]/r['I'][:, ref] - c['I'][:, s]/c['I'][:, ref]; inr = dis & (np.abs(dTsr) <= 10)
    out['runs'][name] = dict(dT_cells_max=float(dT.max()), frac_after_above10K=float((np.abs(dTsr[dis]) > 10).mean()),
                             drho_after_mean_all=float(d[dis].mean()), drho_after_mean_within10K=float(d[inr].mean()), drho_after_max_within10K=float(d[inr].max()))
    print(name, out['runs'][name], flush=True)
from ex1_wmtc import solve, wheel_power
Pw, Pb = wheel_power(); t_ch = 8*Pb.sum()/(14*3.6)/20.0
for name, a in (('day_aged_edge_40C', 0), ('day_aged_interior_40C', 1)):
    r = solve(aged_idx=a, T_amb=40., sched=(('wmtc', 8), ('cc', -20.0, t_ch), ('wmtc', 8)))
    out['runs'][name] = dict(dT_cells_max=float((r['Tc'].max(1) - r['Tc'].min(1)).max())); print(name, out['runs'][name], flush=True)
print(tab)
json.dump(out, open('valid_range.json', 'w'), indent=1)
