"""Example 1 follow-up: latent x10 control on the WMTC day scenarios (same group current), current-sharing shift after first saturation, and Figure."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from ex1_wmtc import solve, run, wheel_power, GEO, W
from transition import metrics, pick_ref
Pw, Pb = wheel_power(); t_ch = 8*Pb.sum()/(14*3.6)/20.0
day = (('wmtc', 8), ('cc', -20.0, t_ch), ('wmtc', 8)); G_fill = GEO['cases'][4]['G_total']
cases = (('day_aged_interior_40C', dict(aged_idx=1)), ('day_aged_edge_40C', dict(aged_idx=0)), ('day_aged_interior_40C_filler', dict(aged_idx=1, G_nb=G_fill)))
out = {}; keep = {}
for name, kw in cases:
    kw = dict(kw, T_amb=40., sched=day)
    r = solve(**kw); Vc = np.interp(np.arange(r['n']) + 0.5, r['t'], np.where(np.isfinite(r['V']), r['V'], 3.6))
    c = run(Vcell=Vc, Lmul=10.0, **kw)                      # same group current, only the latent capacity changed
    ts = np.array(metrics(r)['t_sat']); s = int(np.argmin(ts)); a = kw['aged_idx']
    fresh = [j for j in range(4) if j not in (s, a)]; ref, ref_unsat = pick_ref(ts, r['fl'][-1], fresh)
    rho = lambda q: q['I'][:, s]/q['I'][:, ref]
    dis = r['Itot'] > 20.0; d = rho(r) - rho(c); t = r['t']   # only samples above 1C per cell on average (small totals make branch ratios meaningless)
    bef = dis & (t > ts[s] - 2400) & (t <= ts[s]); aft = dis & (t > ts[s])
    afr = lambda q, m: float(q['I'][m, a].sum()/(q['I'][m][:, fresh].sum()/len(fresh))) if m.any() else float('nan')
    sh = lambda q, m: float(q['I'][m, s].sum()/q['I'][m, ref].sum()) if m.any() else float('nan')   # charge-weighted ratio
    out[name] = dict(first=s+1, ref=ref+1, ref_unsaturated=ref_unsat, aged=a+1, t_sat=[float(x) for x in ts], t_end=float(t[-1]),
                     n_after=int(aft.sum()), drho_before_mean=float(d[bef].mean()), drho_after_mean=float(d[aft].mean()) if aft.any() else float('nan'), drho_after_max=float(d[aft].max()) if aft.any() else float('nan'), n_before=int(bef.sum()), share_after=sh(r, aft), share_after_ctrl=sh(c, aft), share_before=sh(r, bef), share_before_ctrl=sh(c, bef),
                     aged_fresh_ratio_after=afr(r, aft), aged_fresh_ratio_after_ctrl=afr(c, aft),
                     ctrl_fl_max=c['fl'].max(0).tolist(), ctrl_peakT=c['Tc'].max(0).tolist(), Erel_ctrl=float(c['energy_rel_err']))
    print(name, json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v) for k, v in out[name].items()}), flush=True)
    keep[name] = (r, c, s, ref)
json.dump(out, open('ex1_ctrl.json', 'w'), indent=1)
r, c, s, ref = keep['day_aged_edge_40C']; t = r['t']/3600
fig, ax = plt.subplots(4, 1, figsize=(7, 8.5), sharex=True)
ax[0].plot(t, r['I_group'][np.minimum(r['t'].astype(int), r['n']-1)], 'k', lw=0.4); ax[0].set_ylabel('Group current (A)')
ls = ['-', '--', '-.', ':']
for j in range(4):
    ax[1].plot(t, r['Tc'][:, j], 'k', ls=ls[j], lw=0.8, label=f'cell {j+1}' + (' (aged)' if j == 0 else ''))
    ax[2].plot(t, r['fl'][:, j], 'k', ls=ls[j], lw=0.8)
ax[1].set_ylabel('Core T (°C)'); ax[1].legend(fontsize=7, ncol=4); ax[2].set_ylabel('Liquid fraction')
dis = r['Itot'] > 20.0
ax[3].plot(t[dis], (r['I'][:, s]/r['I'][:, ref])[dis] - (c['I'][:, s]/c['I'][:, ref])[dis], 'k.', ms=0.6)
ax[3].set_ylabel(f'Δρ (cell {s+1}/cell {ref+1})'); ax[3].set_xlabel('Time (h)')
for a_ in ax[1:]: a_.axvline(r['t'][np.argmax(r['fl'][:, s] >= 0.99)]/3600, color='0.5', lw=0.6)
fig.tight_layout(); fig.savefig('fig_ex1_wmtc.png', dpi=200)
