"""Identification on Al-Amin et al. (2021) Table 1 (4C, 10 s pulse, 50% SoC, 4P jig: C1 at 30 C, C2-C4 at 20 C);
validation on the same paper's 1C and 2C start-of-discharge branch currents (Fig. 4, plot-read) and the
Table 1 ratios at 80% and 20% SoC. Activation energy of charge transfer from Chen et al. (2020) Table VI."""
import json, numpy as np
from scipy.optimize import brentq, least_squares
from ecm import Bank, Rg

# --- Chen 2020 Table VI: electrode charge-transfer resistance vs T at 50% SOC
Tc = np.array([25, 30, 40, 50, 60.]) + 273.15
Rn = np.array([14.72, 12.51, 7.93, 5.66, 3.74]); Rp = np.array([1.80, 1.48, 1.17, 1.01, 0.94])
def ea(R):
    s, b = np.polyfit(1/Tc, np.log(R), 1); return s*Rg
Ea_n, Ea_p, Ea_sum = ea(Rn), ea(Rp), ea(Rn+Rp)
flat = lambda s: 3.7 + 0*np.asarray(s)          # equal SoC: OCV value irrelevant for pulse ratios
T1, T2 = 303.15, 293.15
R_meas = np.array([37.5, 48.3, 47.8, 48.0])*1e-3
Ric = np.full(4, 0.6e-3)                         # tab 0.5 mOhm + busbar ~0.1 mOhm (Al-Amin Sec. 2)

def bank(Rref, I0, Ea_o, Ea_c, fac=np.ones(4)):
    return Bank(Q=np.full(4, 3.0), Rohm_ref=Rref*fac, I0_ref=I0*np.ones(4), Ric=Ric, Ea_ohm=Ea_o, Ea_ct=Ea_c, ocv=flat)

Tk = np.array([T1, T2, T2, T2])
def branch(b, Itot):
    I, V, _ = b.solve(Itot, np.full(4, .5), Tk, np.zeros(4)); return I, (3.7 - V)/I

def fit(Ea_o, Ea_c, fac):
    def res(x):
        b = bank(np.exp(x[0]), np.exp(x[1]), Ea_o, Ea_c, fac)
        _, R = branch(b, 48.0)
        return (R - R_meas)/R_meas
    s = least_squares(res, [np.log(0.02), np.log(3.0)], xtol=1e-14, ftol=1e-14)
    return s, bank(np.exp(s.x[0]), np.exp(s.x[1]), Ea_o, Ea_c, fac)

meas_val = {"1C": 3.9/2.7, "1C_text": 1.458, "2C": 7.5/5.5, "2C_text": 1.375, "4C_pulse_plot": 14.3/11.15}
facB = np.array([45.6, 43.4, 43.4, 43.3]); facB = facB/facB[1:].mean()   # 4P-1 uniform-20 C cell factors
out = {"Ea_ct_chen": {"graphite": Ea_n, "NMC": Ea_p, "sum": Ea_sum}, "rows": []}
for variant, fac in (("A_equal_cells", np.ones(4)), ("B_4P1_factors", facB)):
    for Ea_c in (Ea_sum, Ea_n):
        for Ea_o in (5e3, 10e3, 15e3, 20e3):
            s, b = fit(Ea_o, Ea_c, fac)
            row = dict(variant=variant, Ea_ct=Ea_c, Ea_ohm=Ea_o, Rohm_ref=float(b.Rohm_ref[1]), I0_ref=float(b.I0_ref[0]),
                       fit_maxrel=float(np.max(np.abs(s.fun))))
            for name, It in (("1C", 12.0), ("2C", 24.0), ("4C", 48.0)):
                I, R = branch(b, It); row["ratio_"+name] = float(I[0]/I[1:].mean())
            row["share_ct_20C_1C"] = float((b.eta(np.array([2.7]), T2)/2.7/(b.Rohm(T2)[1]+0.6e-3+b.eta(np.array([2.7]),T2)/2.7))[0])
            out["rows"].append(row)
out["measured"] = meas_val
# constant-R control: ratio independent of current
out["constantR_ratio"] = float(R_meas[1:].mean()/R_meas[0])
json.dump(out, open("ident_alamin.json", "w"), indent=1)
print("Ea_ct Chen (kJ/mol): graphite %.1f NMC %.1f sum %.1f" % (Ea_n/1e3, Ea_p/1e3, Ea_sum/1e3))
print("measured", meas_val, "constR", out["constantR_ratio"])
for r in out["rows"]:
    print("%-14s Eact %5.1f Eaohm %4.1f  R0=%.2f mOhm I0=%.2f A fit %.1e  1C %.3f 2C %.3f 4C %.3f ct-share %.2f" % (
        r["variant"], r["Ea_ct"]/1e3, r["Ea_ohm"]/1e3, r["Rohm_ref"]*1e3, r["I0_ref"], r["fit_maxrel"], r["ratio_1C"], r["ratio_2C"], r["ratio_4C"], r["share_ct_20C_1C"]))
