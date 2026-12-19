"""
Reduced-order thermal model of a cylindrical Li-ion cell (21700 class) wrapped in a
foam-reinforced PCM annulus.  1-D radial finite-volume, implicit (backward Euler),
enthalpy formulation with a linear mushy zone, Newton iteration on a tridiagonal system.
"""
import numpy as np
from scipy.linalg import solve_banded
from dataclasses import dataclass, field, replace


@dataclass
class P:
    # cell
    rc: float = 0.0105        # m
    H: float = 0.070          # m
    rho_cp_cell: float = 2.34e6   # J/m3K  (lumped volume-average cell)
    k_r: float = 0.8          # W/mK effective radial conductivity of the cell
    # shell
    t: float = 0.005          # m  composite thickness
    N: int = 30
    eps: float = 1.0          # foam porosity (1 = pure PCM)
    # PCM (paraffin, RT42-type)
    rho_p: float = 820.0
    cp_p: float = 2000.0
    k_p: float = 0.2
    L: float = 2.0e5          # J/kg
    Ts: float = 40.0
    Tl: float = 44.0
    # foam skeleton (copper)
    rho_s: float = 8960.0
    cp_s: float = 385.0
    k_s: float = 398.0
    A_blend: float = 0.35     # parallel/series blend weight of the effective conductivity closure
    # interface gap
    gap: float = 0.0          # m of air film between cell can and composite
    k_air: float = 0.026
    # boundary / loading
    h_out: float = 20.0       # W/m2K equivalent pack-level film coefficient
    T_amb: float = 30.0
    Q_on: float = 5.6         # W per cell during a high-power burst
    t_on: float = 600.0       # s
    t_off: float = 1200.0     # s
    n_cycles: int = 8
    dt: float = 5.0
    T_limit: float = 50.0
    k_extra: float = 0.0      # optional additive conductivity (e.g. nanoparticle effect), W/mK


def k_eff(p: P):
    e = p.eps
    kf, ks = p.k_p + p.k_extra, p.k_s
    par = e * kf + (1 - e) * ks
    ser = 1.0 / (e / kf + (1 - e) / ks)
    return p.A_blend * par + (1 - p.A_blend) * ser


def build(p: P):
    N = p.N
    dr = p.t / N
    rf = p.rc + dr * np.arange(N + 1)
    rm = 0.5 * (rf[1:] + rf[:-1])
    V = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2) * p.H
    ke = k_eff(p) if p.eps < 1.0 else p.k_p + p.k_extra
    rcp = p.eps * p.rho_p * p.cp_p + (1 - p.eps) * p.rho_s * p.cp_s
    Cn = rcp * V
    Lat = p.eps * p.rho_p * p.L * V
    Cc = p.rho_cp_cell * np.pi * p.rc ** 2 * p.H
    R_cell = 1.0 / (8 * np.pi * p.k_r * p.H)
    R_gap = p.gap / (p.k_air * 2 * np.pi * p.rc * p.H) if p.gap > 0 else 0.0
    G = np.zeros(N)  # G[0]: cell-node1 ; G[j]: node j - node j+1 (shell indexing 1..N)
    G[0] = 1.0 / (R_cell + R_gap + np.log(rm[0] / p.rc) / (2 * np.pi * ke * p.H))
    for j in range(1, N):
        G[j] = 2 * np.pi * ke * p.H / np.log(rm[j] / rm[j - 1])
    ro = rf[-1]
    G_out = 1.0 / (np.log(ro / rm[-1]) / (2 * np.pi * ke * p.H) + 1.0 / (p.h_out * 2 * np.pi * ro * p.H))
    C = np.concatenate([[Cc], Cn])
    LatV = np.concatenate([[0.0], Lat])
    return dict(C=C, Lat=LatV, G=G, G_out=G_out, R_cell=R_cell, R_gap=R_gap, ke=ke, rcp=rcp, V=V, rm=rm)


def fl(T, p):
    return np.clip((T - p.Ts) / (p.Tl - p.Ts), 0.0, 1.0)


def energy(T, m, p):
    f = np.zeros_like(T)
    f[1:] = fl(T[1:], p)
    return m["C"] * T + m["Lat"] * f


def dEdT(T, m, p):
    d = m["C"].copy()
    inm = (T[1:] > p.Ts) & (T[1:] < p.Tl)
    d[1:] += np.where(inm, m["Lat"][1:] / (p.Tl - p.Ts), 0.0)
    return d


def Q_of_t(t, p):
    per = p.t_on + p.t_off
    return p.Q_on if (t % per) < p.t_on else 0.0


NONCONV = [0]


def simulate(p: P, T_init=None, Dirichlet_cell=None, Qfun=None, tend=None, record_every=1):
    m = build(p)
    N = p.N
    n = N + 1
    T = (np.array(T_init, dtype=float) if (T_init is not None and np.ndim(T_init)>0) else np.full(n, p.T_amb if T_init is None else T_init, dtype=float))
    per = p.t_on + p.t_off
    tend = p.n_cycles * per if tend is None else tend
    nsteps = int(round(tend / p.dt))
    G, Go = m["G"], m["G_out"]
    out_t, out_Tc, out_Tcore, out_fl, out_Tshell_out = [], [], [], [], []
    E_gen = 0.0
    E_loss = 0.0
    E0 = energy(T, m, p).sum()
    for k in range(nsteps):
        t_new = (k + 1) * p.dt
        Q = (Qfun(t_new) if Qfun else Q_of_t(t_new - 0.5 * p.dt, p))
        Eold = energy(T, m, p)
        Tn = T.copy()

        def resid(Tv):
            E = energy(Tv, m, p)
            flux = np.zeros(n)
            q = G * (Tv[1:] - Tv[:-1])
            flux[:-1] += q
            flux[1:] -= q
            flux[-1] += Go * (p.T_amb - Tv[-1])
            src = np.zeros(n)
            src[0] = Q
            return (E - Eold) / p.dt - flux - src

        converged = False
        for it in range(100):
            F = resid(Tn)
            d = dEdT(Tn, m, p) / p.dt
            diag = d.copy()
            diag[:-1] += G
            diag[1:] += G
            diag[-1] += Go
            ab = np.zeros((3, n))
            ab[1] = diag
            ab[0, 1:] = -G
            ab[2, :-1] = -G
            delta = solve_banded((1, 1), ab, -F)
            nF = np.max(np.abs(F))
            a = 1.0
            for _ in range(30):                      # backtracking line search on the residual
                Ttry = Tn + a * delta
                if np.max(np.abs(resid(Ttry))) < (1 - 1e-4 * a) * nF or nF < 1e-9:
                    break
                a *= 0.5
            Tn = Ttry
            if np.max(np.abs(a * delta)) < 1e-8:
                converged = True
                break
        if not converged:
            NONCONV[0] += 1
        # bookkeeping of energy: generated and lost to ambient (trapezoid not needed, implicit consistent)
        E_gen += Q * p.dt
        E_loss += Go * (Tn[-1] - p.T_amb) * p.dt
        T = Tn
        if k % record_every == 0:
            out_t.append(t_new)
            out_Tc.append(T[0])
            out_Tcore.append(T[0] + Q * m["R_cell"])
            out_fl.append(float((fl(T[1:], p) * m["Lat"][1:]).sum() / m["Lat"][1:].sum()) if m["Lat"][1:].sum() > 0 else 0.0)
            out_Tshell_out.append(T[-1])
    E1 = energy(T, m, p).sum()
    bal = (E1 - E0) - (E_gen - E_loss)
    res = dict(t=np.array(out_t), Tc=np.array(out_Tc), Tcore=np.array(out_Tcore), fl=np.array(out_fl),
               Tout=np.array(out_Tshell_out), balance_err=bal / max(E_gen, 1e-12), m=m, T_final=T, E_gen=E_gen)
    return res


def metrics(res, p: P):
    per = p.t_on + p.t_off
    t, Tcore, fl_ = res["t"], res["Tcore"], res["fl"]
    # peak core temperature in each cycle
    peaks, endfl = [], []
    for c in range(p.n_cycles):
        sel = (t > c * per) & (t <= (c + 1) * per)
        peaks.append(Tcore[sel].max())
        sel2 = (t > c * per + p.t_on - p.dt) & (t <= c * per + p.t_on + p.dt)
        endfl.append(fl_[sel2].max() if sel2.any() else np.nan)
    peaks = np.array(peaks)
    # first cycle whose peak exceeds the limit
    exceed = np.where(peaks > p.T_limit)[0]
    Nstar = int(exceed[0]) if exceed.size else p.n_cycles  # completed cycles within the limit
    # time to limit
    idx = np.where(Tcore > p.T_limit)[0]
    t_lim = t[idx[0]] if idx.size else np.inf
    # mass and volume penalty of shell per cell (kg)
    m_ = res["m"]
    mass = float((p.eps * p.rho_p + (1 - p.eps) * p.rho_s) * m_["V"].sum())
    return dict(peaks=peaks, endfl=np.array(endfl), Nstar=Nstar, t_lim=t_lim, mass=mass)
