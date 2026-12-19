"""
General N-branch parallel equivalent-circuit model.

Branch j:  V = U_j(SOC_j) - V_rc,j - I_j (R_ohm,j(T_j) + R_ic,j) - eta_j(I_j, T_j)
    R_ohm(T) = R_ohm,ref * exp[(Ea_ohm/Rg)(1/T - 1/T_ref)]
    eta(I,T) = (2 Rg T / F) asinh( I / (2 I0(T)) ),  I0(T) = I0_ref exp[-(Ea_ct/Rg)(1/T - 1/T_ref)]
    dV_rc/dt = -V_rc/tau + I/C1   (optional diffusion branch, R1 = tau/C1)
    dSOC/dt  = -I / (3600 Q)
Constraint: sum_j I_j = I_total (positive = discharge), common terminal voltage V.
Sign convention: I > 0 discharge, I < 0 charge (regeneration).
"""
import numpy as np

Rg, F = 8.314462618, 96485.33212
T_REF = 298.15


def ocv_lgm50(soc):
    """Full-cell OCV of the LG M50 (Chen et al. 2020, Eqs. 8-9 and Table VII stoichiometry limits)."""
    soc = np.clip(soc, 0.0, 1.0)
    xp = 0.9084 + soc * (0.2661 - 0.9084)
    xn = 0.0279 + soc * (0.9014 - 0.0279)
    Up = (-0.8090 * xp + 4.4875 - 0.0428 * np.tanh(18.5138 * (xp - 0.5542))
          - 17.7326 * np.tanh(15.7890 * (xp - 0.3117)) + 17.5842 * np.tanh(15.9308 * (xp - 0.3120)))
    Un = (1.9793 * np.exp(-39.3631 * xn) + 0.2482 - 0.0909 * np.tanh(29.8538 * (xn - 0.1234))
          - 0.04478 * np.tanh(14.9159 * (xn - 0.2769)) - 0.0205 * np.tanh(30.4444 * (xn - 0.6103)))
    return Up - Un


def docv_lgm50(soc, h=1e-4):
    return (ocv_lgm50(soc + h) - ocv_lgm50(soc - h)) / (2 * h)


class Bank:
    """Parameters of N parallel branches (arrays of length N)."""

    def __init__(self, Q, Rohm_ref, I0_ref, Ric, Ea_ohm, Ea_ct, ocv=ocv_lgm50, R1=None, tau=None):
        self.N = len(Q)
        self.Q = np.asarray(Q, float)
        self.Rohm_ref = np.asarray(Rohm_ref, float)
        self.I0_ref = np.asarray(I0_ref, float)
        self.Ric = np.asarray(Ric, float)
        self.Ea_ohm = Ea_ohm
        self.Ea_ct = Ea_ct
        self.ocv = ocv
        self.R1 = np.zeros(self.N) if R1 is None else np.asarray(R1, float)
        self.tau = np.ones(self.N) if tau is None else np.asarray(tau, float)

    def Rohm(self, Tk):
        return self.Rohm_ref * np.exp(self.Ea_ohm / Rg * (1.0 / Tk - 1.0 / T_REF))

    def I0(self, Tk):
        return self.I0_ref * np.exp(-self.Ea_ct / Rg * (1.0 / Tk - 1.0 / T_REF))

    def eta(self, I, Tk):
        return 2 * Rg * Tk / F * np.arcsinh(I / (2 * self.I0(Tk)))

    def deta(self, I, Tk):
        i0 = self.I0(Tk)
        return 2 * Rg * Tk / F / (2 * i0) / np.sqrt(1 + (I / (2 * i0)) ** 2)

    def solve(self, Itot, soc, Tk, Vrc, I_guess=None, tol=1e-11, maxit=60):
        """Newton on (I_1..I_N, V). Returns branch currents, terminal voltage, iterations."""
        U = self.ocv(soc)
        Ro = self.Rohm(Tk) + self.Ric
        I = np.full(self.N, Itot / self.N) if I_guess is None else np.array(I_guess, float)
        for it in range(maxit):
            # for given I, residual r_j = U - Vrc - I Ro - eta - V ; choose V eliminating via Schur
            g = Ro + self.deta(I, Tk)               # -dr_j/dI_j
            e = U - Vrc - I * Ro - self.eta(I, Tk)  # r_j + V
            # Newton: g dI_j + dV = e - V - ... solved jointly with sum dI = Itot - sum I
            # dI_j = (e_j - V_new)/g_j - I_j*0 ... linearised: r_j(I+dI) = e_j - g_j dI_j - V_new = 0
            w = 1.0 / g
            V = (np.sum(w * e) - (Itot - np.sum(I))) / np.sum(w)
            dI = (e - V) / g
            I = I + dI
            if np.max(np.abs(dI)) < tol:
                break
        r = U - Vrc - I * Ro - self.eta(I, Tk) - V
        assert np.max(np.abs(r)) < 1e-8, ("branch voltage mismatch", r)
        assert abs(I.sum() - Itot) < 1e-8, "current conservation"
        return I, V, it

    def heat(self, I, Tk, Vrc):
        """Irreversible heat inside each cell (W); interconnect loss returned separately."""
        q_cell = I ** 2 * self.Rohm(Tk) + I * self.eta(I, Tk) + np.where(self.R1 > 0, Vrc ** 2 / np.where(self.R1 > 0, self.R1, 1), 0.0)
        q_ic = I ** 2 * self.Ric
        return q_cell, q_ic

    def step_rc(self, Vrc, I, dt):
        a = np.exp(-dt / self.tau)
        return Vrc * a + self.R1 * (1 - a) * I


def pulse_resistance(bank, Itot, soc, Tk):
    """Branch pulse resistance R_j = (U - V)/I_j at quasi-steady state (Vrc neglected)."""
    I, V, _ = bank.solve(Itot, np.full(bank.N, soc), Tk, np.zeros(bank.N))
    return (bank.ocv(soc) - V) / I, I
