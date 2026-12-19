"""
Coupled electro-thermal model of N parallel cylindrical cells, each wrapped in its own foam-PCM annular jacket.

Thermal part: per cell, the 1-D radial enthalpy finite-volume jacket of pcmcell.py (lumped cell node + Nr shell
nodes, linear mushy zone, backward Euler, Newton). Jackets are coupled to each other through a conductance G_nb
between the outer nodes of neighbouring jackets (a row of cells), and lose heat to ambient through
phi_j * G_out (phi_j = exposed fraction: larger for edge cells). Electrical part: ecm.Bank (N branches,
common terminal voltage, current conservation). Coupling: Picard iteration inside each time step until the
branch currents converge (the electrical and thermal states are then consistent at the new time level).
"""
import numpy as np
from dataclasses import replace
from pcmcell import P, build, fl


class Pack:
    def __init__(self, bank, p: P, phi, G_nb, T_amb=None, latent=True, rev=0.0, rev_const=None):
        self.b, self.p = bank, p
        self.rev, self.rev_const = rev, rev_const  # reversible-heat switch (scale) and optional constant dU/dT (V/K)
        self.N = bank.N
        self.m = build(p)
        if not latent:
            self.m["Lat"] = np.zeros_like(self.m["Lat"])
        self.n = p.N + 1
        self.phi = np.asarray(phi, float)
        self.G_nb = G_nb
        self.T_amb = p.T_amb if T_amb is None else T_amb
        # G_out of build() is for the full circumference; scale by exposed fraction
        self.Go = self.m["G_out"] * self.phi

    def energy(self, T):  # T shape (N, n)
        f = np.zeros_like(T)
        f[:, 1:] = fl(T[:, 1:], self.p)
        return self.m["C"][None, :] * T + self.m["Lat"][None, :] * f

    def dEdT(self, T):
        p = self.p
        d = np.tile(self.m["C"], (self.N, 1))
        inm = (T[:, 1:] > p.Ts) & (T[:, 1:] < p.Tl)
        d[:, 1:] += np.where(inm, self.m["Lat"][None, 1:] / (p.Tl - p.Ts), 0.0)
        return d

    def flux(self, T, Q):
        """Net heat inflow to every node (W)."""
        G = self.m["G"]
        fx = np.zeros_like(T)
        q = G[None, :] * (T[:, 1:] - T[:, :-1])
        fx[:, :-1] += q
        fx[:, 1:] -= q
        fx[:, -1] += self.Go * (self.T_amb - T[:, -1])
        if self.N > 1 and self.G_nb > 0:
            qn = self.G_nb * (T[1:, -1] - T[:-1, -1])
            fx[:-1, -1] += qn
            fx[1:, -1] -= qn
        fx[:, 0] += Q
        return fx

    def thermal_step(self, T, Q, dt):
        Eold = self.energy(T)
        Tn = T.copy()
        N, n, G = self.N, self.n, self.m["G"]
        for it in range(100):
            F = (self.energy(Tn) - Eold) / dt - self.flux(Tn, Q)
            # Jacobian (dense, size N*n)
            J = np.zeros((N * n, N * n))
            d = self.dEdT(Tn) / dt
            for c in range(N):
                o = c * n
                diag = d[c].copy()
                diag[:-1] += G
                diag[1:] += G
                diag[-1] += self.Go[c]
                J[o:o + n, o:o + n] += np.diag(diag) - np.diag(G, 1) - np.diag(G, -1)
            if self.G_nb > 0:
                for c in range(N - 1):
                    a, b2 = c * n + n - 1, (c + 1) * n + n - 1
                    J[a, a] += self.G_nb; J[b2, b2] += self.G_nb
                    J[a, b2] -= self.G_nb; J[b2, a] -= self.G_nb
            delta = np.linalg.solve(J, -F.ravel()).reshape(N, n)
            nF = np.max(np.abs(F))
            a = 1.0
            for _ in range(30):
                Tt = Tn + a * delta
                if np.max(np.abs((self.energy(Tt) - Eold) / dt - self.flux(Tt, Q))) < (1 - 1e-4 * a) * nF or nF < 1e-9:
                    break
                a *= 0.5
            Tn = Tt
            if np.max(np.abs(a * delta)) < 1e-9:
                return Tn, True
        return Tn, False

    def liquid_fraction(self, T):
        L = self.m["Lat"][1:]
        if L.sum() == 0:
            return np.zeros(self.N)
        return (fl(T[:, 1:], self.p) * L[None, :]).sum(1) / L.sum()

    def run(self, Ifun, tend, dt, soc0, T0=None, prescribed_equal=False, record=1, picard_tol=1e-7):
        """Ifun(t) -> total pack current (A, + discharge). prescribed_equal: each branch gets Itot/N (control case)."""
        b = self.b
        N = self.N
        T = np.full((N, self.n), self.T_amb if T0 is None else T0, float)
        soc = np.array(soc0, float)
        Vrc = np.zeros(N)
        I = np.zeros(N)
        E0 = self.energy(T).sum()
        Egen = Eloss = Eic = 0.0
        Qin = 0.0  # charge bookkeeping
        out = {k: [] for k in ("t", "I", "Tc", "Tout", "fl", "soc", "V", "Itot", "q")}
        nst = int(round(tend / dt))
        nonconv = 0
        max_picard = 0
        for k in range(nst):
            t1 = (k + 1) * dt
            It = Ifun(t1 - 0.5 * dt)
            Tg = T.copy()
            for pic in range(50):
                Tk = Tg[:, 0] + 273.15
                if prescribed_equal:
                    In = np.full(N, It / N); V = np.nan
                else:
                    In, V, _ = b.solve(It, soc, Tk, Vrc, I_guess=I if np.any(I) else None)
                q_cell, q_ic = b.heat(In, Tk, b.step_rc(Vrc, In, dt))
                if self.rev:
                    from entropic import dUdT_cell
                    dUdT = self.rev_const if self.rev_const is not None else dUdT_cell(soc)
                    q_cell = q_cell - self.rev * In * Tk * dUdT
                Tnew, ok = self.thermal_step(T, q_cell, dt)
                dI = np.max(np.abs(In - I)) if pic > 0 else np.inf
                I, Tg = In, Tnew
                if dI < picard_tol:
                    break
            max_picard = max(max_picard, pic)
            if not ok:
                nonconv += 1
            Egen += q_cell.sum() * dt
            Eloss += (self.Go * (Tg[:, -1] - self.T_amb)).sum() * dt
            Eic += q_ic.sum() * dt
            Qin += It * dt
            T = Tg
            Vrc = b.step_rc(Vrc, I, dt)
            soc = soc - I * dt / (3600.0 * b.Q)
            if k % record == 0:
                out["t"].append(t1); out["I"].append(I.copy()); out["Tc"].append(T[:, 0].copy())
                out["Tout"].append(T[:, -1].copy()); out["fl"].append(self.liquid_fraction(T)); out["soc"].append(soc.copy())
                out["V"].append(V); out["Itot"].append(It); out["q"].append(q_cell.copy())
        res = {k: np.array(v) for k, v in out.items()}
        E1 = self.energy(T).sum()
        res["energy_rel_err"] = ((E1 - E0) - (Egen - Eloss)) / max(Egen, 1e-12)
        res["charge_err_As"] = float(np.sum((np.array(soc0) - soc) * 3600.0 * b.Q) - Qin)
        res["nonconv"] = nonconv
        res["max_picard"] = max_picard
        res["E_ic"] = Eic
        res["T_final"] = T
        return res


def first_saturation(res, thr=0.99):
    """Time of first full melt per jacket (np.inf if never)."""
    fl_ = res["fl"]
    ts = np.full(fl_.shape[1], np.inf)
    for j in range(fl_.shape[1]):
        idx = np.where(fl_[:, j] >= thr)[0]
        if idx.size:
            ts[j] = res["t"][idx[0]]
    return ts
