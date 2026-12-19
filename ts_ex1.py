"""Re-run of the Example 1 day scenario (aged cell at the edge, 40 C) and its latent x10 control, saving time series for the figure.
Uses the model files unchanged; writes ts_ex1.npz only."""
import numpy as np
from ex1_wmtc import solve, run, wheel_power
Pw, Pb = wheel_power(); t_ch = 8*Pb.sum()/(14*3.6)/20.0
day = (('wmtc', 8), ('cc', -20.0, t_ch), ('wmtc', 8))
kw = dict(aged_idx=0, T_amb=40., sched=day)
r = solve(**kw); Vc = np.interp(np.arange(r['n']) + 0.5, r['t'], np.where(np.isfinite(r['V']), r['V'], 3.6))
c = run(Vcell=Vc, Lmul=10.0, **kw)
np.savez_compressed('ts_ex1.npz', t=r['t'], I=r['I'], Tc=r['Tc'], fl=r['fl'], Itot=r['Itot'], V=r['V'], Ig=r['I_group'],
                    Ic=c['I'], Tcc=c['Tc'], flc=c['fl'], Erel=r['energy_rel_err'])
print('done', r['fl'].max(0), r['Tc'].max(0))
