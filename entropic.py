"""Entropic coefficient dU/dT (V/K) of the LG M50 full cell.
Electrode fits: PyBaMM 26.12 parameter set ORegan2022 (graphite and NMC811 dU/dT in mV/K),
mapped to cell SOC with the Chen et al. (2020) stoichiometry window used in ecm.ocv_lgm50."""
import numpy as np

def dUn_dT(x):
    a0, a1, a2, b1, b2, c0, c1, c2, d1 = -0.1112, 0.0, 0.3561, 0.4955, 0.08309, 0.02914, 0.1122, 0.004616, 63.9
    return (a0*x + c0 + a2*np.exp(-(x-b2)**2/c2)
            + a1*(np.tanh(d1*(x-(b1-c1))) - np.tanh(d1*(x-(b1+c1))))) * 1e-3

def dUp_dT(x):
    a1, a2, b1, b2, c1, c2 = 0.04006, -0.06656, 0.2828, 0.8032, 0.0009855, 0.02179
    return (a1*np.exp(-(x-b1)**2/c1) + a2*np.exp(-(x-b2)**2/c2)) * 1e-3

def dUdT_cell(soc):
    soc = np.clip(soc, 0.0, 1.0)
    xp = 0.9084 + soc*(0.2661 - 0.9084)
    xn = 0.0279 + soc*(0.9014 - 0.0279)
    return dUp_dT(xp) - dUn_dT(xn)

if __name__ == "__main__":
    for s in np.linspace(0, 1, 11):
        print(f"{s:.1f} {dUdT_cell(s)*1e3:+.4f} mV/K")
