"""Transfer test against Klein & Park (2017, J. Electrochem. Soc., doi:10.1149/2.0011709jes).
Identification data: single-cell NMC 18650 (2.2 Ah) OCV curve (Fig. 4a) and C/5-pulse DCR at 1 s and 10 s vs T (Fig. 4b inset).
Validation data (not used for any fit): measured start-of-discharge normalised currents of the hottest/coldest of five parallel
cells (Fig. 8), and the maximum SOC spread (Fig. 9, text). All inputs are plot readings (approximate)."""
import json, numpy as np
from scipy.optimize import brentq
Rg, F = 8.314, 96485.
Q = 2.2*3600
soc_t = np.linspace(0, 1, 11); ocv_t = np.array([2.80,3.40,3.51,3.59,3.63,3.66,3.71,3.77,3.84,3.96,4.20])
Td = np.array([5,10,20,30,50.]); R1s = np.array([170,140,100,65,40])*1e-3; R10 = np.array([245,190,130,90,60])*1e-3
def logi(T, R): return np.exp(np.interp(T, Td, np.log(R)))
U = lambda s: np.interp(s, soc_t, ocv_t)
MEAS = {(15,5):((1.10,.90),(1.08,.92),(1.05,.95)), (15,10):((1.30,.75),(1.25,.80),(1.15,.85)), (15,20):((1.75,.55),(1.65,.65),(1.55,.75)),
        (25,5):((1.08,.93),(1.05,.95),(1.03,.97)), (25,10):((1.25,.78),(1.18,.85),(1.12,.90)), (25,20):((1.65,.65),(1.55,.70),(1.45,.78)),
        (35,5):((1.05,.96),(1.03,.97),(1.02,.98)), (35,10):((1.15,.88),(1.12,.90),(1.08,.92)), (35,20):((1.35,.75),(1.30,.78),(1.25,.82))}
RATES = (0.2, 0.5, 1.0)
def branch(model, Tc, Ric):
    """returns f(I) = total overpotential of each branch (vector), monotone increasing."""
    if model == "linear10":
        R = logi(Tc, R10) + Ric; return lambda I: I*R, lambda I: R
    Tk = Tc + 273.15; R0 = logi(Tc, R1s); Rct = logi(Tc, R10) - R0
    I0 = Rg*Tk/(F*Rct)        # linearised BV resistance at small current equals Rct (C/5 pulse taken as near-linear)
    f = lambda I: I*(R0+Ric) + 2*Rg*Tk/F*np.arcsinh(I/(2*I0))
    d = lambda I: (R0+Ric) + 2*Rg*Tk/F/np.sqrt((2*I0)**2 + I**2)
    return f, d
def currents(soc, Itot, f, d, Ig):
    def Iv(V, I):
        for _ in range(50):
            g = U(soc) - f(I) - V; I = I + g/d(I)
            if np.max(abs(g)) < 1e-12: break
        return I
    lo, hi = U(soc).min() - 3, U(soc).max()
    V = brentq(lambda V: Iv(V, Ig.copy()).sum() - Itot, lo, hi, xtol=1e-12)
    return Iv(V, Ig.copy()), V
def run(model, Tavg, dT, C, Ric=1.5e-3+3.4e-3/5, dt=10.):
    Tc = Tavg + dT*np.linspace(-.5, .5, 5); f, d = branch(model, Tc, Ric)
    Itot = 5*C*2.2; soc = np.ones(5); I = np.full(5, Itot/5); hist = []
    t = 0.
    while True:
        I, V = currents(soc, Itot, f, d, I)
        if V < 2.75 or soc.min() <= 0.01: break
        hist.append((1-soc.mean(), I[-1]/I.mean(), I[0]/I.mean(), soc[0]-soc[-1]))   # DOD, hot, cold, cold-minus-hot SOC
        soc = soc - I*dt/Q; t += dt
    return np.array(hist)
out = {}
for model in ("linear10", "bv"):
    rows = []; err = []
    for (Ta, dT), meas in MEAS.items():
        for C, (mh, mc) in zip(RATES, meas):
            h = run(model, Ta, dT, C, dt=30./C)
            ph, pc = h[0, 1], h[0, 2]; rows.append((Ta, dT, C, ph, mh, pc, mc)); err += [ph-mh, pc-mc]
    err = np.array(err)
    spread = {}
    for Ta in (15, 35):
        h = run(model, Ta, 20, 1.0, dt=5.)
        k = np.where(h[:, 1] < 1)[0]
        spread[Ta] = dict(max_dSOC=float(h[:, 3].max()), first_hot_below_avg_DOD=float(h[k[0], 0]) if len(k) else None)
    out[model] = dict(rows=rows, MAE=float(np.abs(err).mean()), maxerr=float(np.abs(err).max()), spread=spread)
    print(model, "MAE %.3f max %.3f" % (out[model]["MAE"], out[model]["maxerr"]), spread)
    for r in rows: print("  Tavg %d dT %2d C %.1f  hot %.2f (meas %.2f)  cold %.2f (meas %.2f)" % r)
# sensitivity: DCR readings +/-15 %, interconnect 0 or 3.4 mOhm per branch, for the BV model at the 20 K cases
sens = {}
for tag, s1, s10, ric in (("DCR-15%", .85, .85, None), ("DCR+15%", 1.15, 1.15, None), ("Ric0", 1, 1, 1.5e-3), ("Ric3.4", 1, 1, 1.5e-3+3.4e-3)):
    R1b, R10b = R1s.copy(), R10.copy(); R1s *= s1; R10 *= s10
    e = []
    for (Ta, dT), meas in MEAS.items():
        for C, (mh, mc) in zip(RATES, meas):
            h = run("bv", Ta, dT, C, Ric=ric if ric else 1.5e-3+3.4e-3/5, dt=30./C); e += [h[0,1]-mh, h[0,2]-mc]
    R1s[:], R10[:] = R1b, R10b; sens[tag] = float(np.abs(e).mean()); print(tag, sens[tag])
out["sensitivity_MAE_bv"] = sens
json.dump(out, open("kp_transfer.json", "w"), indent=1)
