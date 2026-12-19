"""Identification set: Al-Amin Table 1 4P at 50% SoC (4C, 10 s; C1 30 C, C2-C4 20 C) + 1C start-of-discharge ratio (Fig. 4).
Held-out validation: 2C start ratio (Fig. 4), Table 1 ratios at 80% and 20% SoC, 4C pulse branch currents (Fig. 5).
Ea_ohm fixed in a sweep; (R_ohm,ref, I0_ref, Ea_ct) identified."""
import json, numpy as np
from scipy.optimize import least_squares
from ecm import Bank
flat = lambda s: 3.7 + 0*np.asarray(s)
T1, T2 = 303.15, 293.15; Tk = np.array([T1, T2, T2, T2])
R_meas = np.array([37.5, 48.3, 47.8, 48.0])*1e-3
Ric = np.full(4, 0.6e-3)
r1C = 3.9/2.7          # plot-read; text value 1.458
def mk(x, Ea_o):
    return Bank(Q=np.full(4,3.), Rohm_ref=np.full(4,np.exp(x[0])), I0_ref=np.full(4,np.exp(x[1])), Ric=Ric, Ea_ohm=Ea_o, Ea_ct=x[2]*1e3, ocv=flat)
def run(b, It):
    I, V, _ = b.solve(It, np.full(4,.5), Tk, np.zeros(4)); return I, (3.7-V)/I
def fit(Ea_o, target1C):
    def res(x):
        b = mk(x, Ea_o); _, R = run(b, 48.); I1, _ = run(b, 12.)
        return np.r_[(R-R_meas)/R_meas, (I1[0]/I1[1:].mean()-target1C)/target1C]
    best=None
    for g in ([np.log(.02), np.log(1.), 40.], [np.log(.03), np.log(.3), 60.], [np.log(.01), np.log(.1), 30.]):
        s = least_squares(res, g, bounds=([np.log(1e-4), np.log(1e-3), 5.], [np.log(.1), np.log(100.), 150.]), xtol=1e-14, ftol=1e-14)
        if best is None or s.cost < best.cost: best = s
    return best, mk(best.x, Ea_o)
rows=[]
for target, lab in ((r1C, "plot 1.444"), (1.458, "text 1.458")):
  for Ea_o in (5e3, 10e3, 15e3, 20e3):
    s, b = fit(Ea_o, target)
    I2, _ = run(b, 24.); I4, _ = run(b, 48.); I1,_=run(b,12.)
    rows.append(dict(target1C=lab, Ea_ohm=Ea_o, Rohm_ref=float(np.exp(s.x[0])), I0_ref=float(np.exp(s.x[1])), Ea_ct=float(s.x[2]*1e3),
        fit_maxrel=float(np.max(np.abs(s.fun))), pred_2C=float(I2[0]/I2[1:].mean()), pred_4C=float(I4[0]/I4[1:].mean()),
        I4C=[float(v) for v in I4], fit_1C=float(I1[0]/I1[1:].mean())))
meas = dict(r2C_plot=7.5/5.5, r2C_text=1.375, r4C_plot=14.3/11.15, I4C_plot=[14.3,11.15,11.15,11.15],
            ratio80=float(np.mean([51.4,50.8,51.3])/39.6), ratio50=float(R_meas[1:].mean()/R_meas[0]), ratio20=float(np.mean([64.4,64.4,67.3])/47.9))
json.dump(dict(rows=rows, measured=meas), open("ident_sets.json","w"), indent=1)
print(meas)
for r in rows:
    e2 = (r["pred_2C"]-meas["r2C_plot"])
    print("%s Eaohm %4.1f -> R0 %.2f mOhm I0 %.3f A Eact %.1f kJ fit %.1e | 2C pred %.3f (err vs plot %+.3f, vs text %+.3f) 4C %.3f"%(
      r["target1C"], r["Ea_ohm"]/1e3, r["Rohm_ref"]*1e3, r["I0_ref"], r["Ea_ct"]/1e3, r["fit_maxrel"], r["pred_2C"], e2, r["pred_2C"]-1.375, r["pred_4C"]))
