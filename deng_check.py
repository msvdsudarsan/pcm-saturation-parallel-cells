"""Comparison of the jacket solver with the copper foam-paraffin experiment of Deng, Zhang and Xia (2016),
IOP Conf. Ser.: Earth Environ. Sci. 40, 012045 (open access).

Experiment (all inputs from that paper): an aluminium mock-up cell (diameter 18 mm, length 65 mm) with a
cartridge heater of 6.6, 8.8 or 13.2 W, surrounded by a copper foam (porosity 0.975, 20 PPI) filled with
25 g of paraffin (melting 47-53.8 C, latent heat 204.5 J/g, density 0.85 g/cm3, specific heat 2.1 J/gK,
measured composite conductivity 2.2 W/mK), inside an aluminium housing of inner and outer diameter 31 and
41 mm, in still air at 25 C. Measured: mock-up temperature Tb minus housing temperature Tw at fixed times
(their Table 2) and Tb when Tw reaches 53.8 C (their Table 1).

Model: the radial jacket discretisation of pcmcell.build (same enthalpy method, mushy zone, Newton solve),
with the aluminium housing added as one lumped node and an interface resistance R_c between mock-up and
composite. The housing loses heat to air with a natural-convection coefficient from the Churchill-Chu
correlation. R_c is the only fitted value: it is fitted on the 6.6 W data and kept fixed for 8.8 and 13.2 W.
Usage: python deng_check.py   (writes deng_check.json)
"""
import json, numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar
from dataclasses import replace
import pcmcell as pc

# --- measured values, Deng et al. (2016), Tables 1 and 2 (PCM-MF case) ---
TAB2 = {6.6: [(600, 11.5), (1100, 11.2), (1600, 11.5), (2500, 12.3)],
        8.8: [(600, 13.1), (1100, 13.2), (1600, 15.5), (1900, 15.4)],
        13.2: [(600, 18.6), (900, 19.8), (1100, 21.7)]}
TAB1 = {6.6: 65.9, 8.8: 68.7, 13.2: 74.0}          # Tb when Tw = 53.8 C

rc, ri_h, ro_h, H = 0.009, 0.0155, 0.0205, 0.065
eps = 0.975
p0 = pc.P(rc=rc, H=H, rho_cp_cell=2700 * 900.0, k_r=200.0, t=ri_h - rc, N=20, eps=eps,
          rho_p=850.0, cp_p=2100.0, k_p=0.2, L=204.5e3, Ts=47.0, Tl=53.8,
          rho_s=8920.0, cp_s=385.0, k_s=398.0, T_amb=25.0, dt=2.0)
# conductivity closure weight chosen so that k_eff equals the measured 2.2 W/mK
par = eps * 0.2 + (1 - eps) * 398.0
ser = 1.0 / (eps / 0.2 + (1 - eps) / 398.0)
p0 = replace(p0, A_blend=(2.2 - ser) / (par - ser))
# paraffin density scaled so that the paraffin mass in the annulus equals the stated 25 g; this keeps both
# the latent and the sensible heat of the paraffin consistent with that mass (latent heat stays 204.5 J/g)
V_ann = np.pi * (ri_h**2 - rc**2) * H
m_par = eps * 850.0 * V_ann
p0 = replace(p0, rho_p=850.0 * 25e-3 / m_par)

# housing: aluminium, lumped
H_h = 0.070
C_h = 2700 * 900.0 * np.pi * (ro_h**2 - ri_h**2) * H_h
A_h = 2 * np.pi * ro_h * H_h

def h_nat(dT):                       # Churchill-Chu, vertical surface of height H_h, air at about 40 C
    g, beta, nu, al, k, Pr = 9.81, 1 / 313.0, 1.70e-5, 2.40e-5, 0.0271, 0.71
    Ra = g * beta * max(dT, 0.5) * H_h**3 / (nu * al)
    Nu = (0.825 + 0.387 * Ra**(1 / 6) / (1 + (0.492 / Pr)**(9 / 16))**(8 / 27))**2
    return Nu * k / H_h

def run(Q, Rc, tend=3000.0, h_scale=1.0):
    p = p0
    m = pc.build(p)
    N = p.N; n = N + 2                         # mock-up, N jacket nodes, housing
    G = m["G"].copy()
    G[0] = 1.0 / (1.0 / G[0] + Rc)            # interface resistance mock-up / composite
    ro = m["rm"][-1]
    G_jh = 1.0 / (np.log(ri_h / ro) / (2 * np.pi * m["ke"] * H))
    Gall = np.concatenate([G, [G_jh]])
    C = np.concatenate([m["C"], [C_h]]); Lat = np.concatenate([m["Lat"], [0.0]])
    def E(T):
        f = np.zeros(n); f[1:-1] = pc.fl(T[1:-1], p); return C * T + Lat * f
    def dE(T):
        d = C.copy(); inm = (T[1:-1] > p.Ts) & (T[1:-1] < p.Tl)
        d[1:-1] += np.where(inm, Lat[1:-1] / (p.Tl - p.Ts), 0.0); return d
    T = np.full(n, p.T_amb); out = []
    Egen = Eloss = 0.0; E0 = E(T).sum()
    for k in range(int(tend / p.dt)):
        Eold = E(T); Tn = T.copy()
        ho = h_scale * h_nat(T[-1] - p.T_amb) * A_h
        def resid(Tv):
            q = Gall * (Tv[1:] - Tv[:-1]); fl = np.zeros(n); fl[:-1] += q; fl[1:] -= q
            fl[-1] += ho * (p.T_amb - Tv[-1]); src = np.zeros(n); src[0] = Q
            return (E(Tv) - Eold) / p.dt - fl - src
        for it in range(100):
            F = resid(Tn); diag = dE(Tn) / p.dt; diag[:-1] += Gall; diag[1:] += Gall; diag[-1] += ho
            ab = np.zeros((3, n)); ab[1] = diag; ab[0, 1:] = -Gall; ab[2, :-1] = -Gall
            dl = solve_banded((1, 1), ab, -F); a = 1.0; nF = np.max(np.abs(F))
            for _ in range(30):
                Tt = Tn + a * dl
                if np.max(np.abs(resid(Tt))) < (1 - 1e-4 * a) * nF or nF < 1e-9: break
                a *= 0.5
            Tn = Tt
            if np.max(np.abs(a * dl)) < 1e-8: break
        Egen += Q * p.dt; Eloss += ho * (Tn[-1] - p.T_amb) * p.dt; T = Tn
        out.append((p.dt * (k + 1), T[0], T[-1]))
    o = np.array(out)
    bal = abs((E(T).sum() - E0) - (Egen - Eloss)) / Egen
    return o, bal

def compare(Q, Rc, **kw):
    o, bal = run(Q, Rc, **kw)
    t, Tb, Tw = o.T
    d = [(ti, meas, float(np.interp(ti, t, Tb - Tw))) for ti, meas in TAB2[Q]]
    i = np.where(Tw >= 53.8)[0]
    tb_end = (float(Tb[i[0]]), float(t[i[0]])) if i.size else (None, None)
    return dict(dT=d, Tb_at_Tw538=tb_end[0], t_Tw538=tb_end[1], Tb_meas=TAB1[Q], energy_err=bal)

def err(Rc):
    return np.sqrt(np.mean([(m - s) ** 2 for _, m, s in compare(6.6, Rc)["dT"]]))

if __name__ == "__main__":
    res = {"k_eff": pc.build(p0)["ke"], "paraffin_mass_geom_g": m_par * 1e3, "paraffin_mass_model_g": eps * p0.rho_p * V_ann * 1e3}
    res["no_interface_resistance"] = {str(Q): compare(Q, 0.0) for Q in TAB2}
    fit = minimize_scalar(err, bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-4})
    Rc = float(fit.x); res["Rc_fit_K_per_W"] = Rc; res["Rc_fit_rms_6.6W"] = float(fit.fun)
    res["fitted"] = {str(Q): compare(Q, Rc) for Q in TAB2}
    res["h_sensitivity"] = {f"{s}": {str(Q): compare(Q, Rc, h_scale=s) for Q in (8.8, 13.2)} for s in (0.67, 1.5)}
    pred = [(m, s) for Q in (8.8, 13.2) for _, m, s in res["fitted"][str(Q)]["dT"]]
    res["held_out_dT_mae"] = float(np.mean([abs(m - s) for m, s in pred]))
    res["held_out_dT_max"] = float(np.max([abs(m - s) for m, s in pred]))
    res["held_out_Tb_end_err"] = {str(Q): res["fitted"][str(Q)]["Tb_at_Tw538"] - TAB1[Q] for Q in (8.8, 13.2)}
    json.dump(res, open("deng_check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("h_sensitivity",)}, indent=1))
