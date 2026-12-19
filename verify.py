"""Verification of the coupled solver: Neumann Stefan benchmark (jacket solver), cross-check of Pack against the
independent pcmcell time integrator, refinement in dt and Nr, and failure controls for the conservation checks."""
import json, numpy as np, types
from scipy.optimize import brentq
from scipy.special import erf
from dataclasses import replace
import pcmcell
from pcmcell import P, simulate, fl
from params import m50_bank, jacket
from coupled import Pack, first_saturation
from transition import case, metrics, load
out = {}
# 1. Neumann planar melting with the jacket enthalpy solver (same benchmark as the single-cell solver)
Tm, Tw = 42.0, 62.0
p = P(rc=1.0, H=1.0, rho_cp_cell=1e9, k_r=1e6, t=0.02, N=200, eps=1.0, Ts=Tm-0.25, Tl=Tm+0.25, h_out=1e-9, T_amb=Tm, dt=1.0, n_cycles=1, t_on=1, t_off=1)
alpha = p.k_p/(p.rho_p*p.cp_p); Ste = p.cp_p*(Tw-Tm)/p.L
lam = brentq(lambda l: l*np.exp(l*l)*erf(l)-Ste/np.sqrt(np.pi), 1e-6, 3)
T0 = np.full(p.N+1, Tm-0.25); T0[0] = Tw
rows = []
for tt in (600, 1200, 2400):
    r = simulate(p, T_init=T0, Qfun=lambda t: 0.0, tend=float(tt))
    s = fl(r['T_final'][1:], p).sum()*p.t/p.N; sa = 2*lam*np.sqrt(alpha*tt)
    rows.append((tt, s*1e3, sa*1e3, 100*(s-sa)/sa))
out["neumann"] = dict(Ste=Ste, lam=lam, rows=rows); print("Neumann", rows, flush=True)
# 2. Cross-check: one-cell Pack at constant 3C vs pcmcell.simulate driven by the same heat history
b1 = m50_bank(1, None); pj = jacket()
pk = Pack(b1, pj, phi=[1.0], G_nb=0.0)
r1 = pk.run(lambda t: 15.0, 3000.0, pj.dt, [0.9])
qh = r1["q"][:, 0]; tq = r1["t"]
r2 = simulate(replace(pj, n_cycles=1, t_on=3000, t_off=1), Qfun=lambda t: float(np.interp(t, tq - pj.dt/2, qh)), tend=3000.0, record_every=1)
Tc2 = np.interp(tq, r2['t'], r2['Tc']) if 'Tc' in r2 else None
out["crosscheck_maxdiff_K"] = float(np.max(np.abs(Tc2 - r1["Tc"][:, 0]))) if Tc2 is not None else None
print("cross-check max |dT| K", out["crosscheck_maxdiff_K"], "keys", list(r2.keys()), flush=True)
# 3. Refinement of the coupled base case (3 bursts)
ref = []
for dt, Nr in ((4.0, 20), (2.0, 20), (1.0, 20), (2.0, 10), (2.0, 40)):
    import params; jk = params.jacket
    params_j = lambda **kw: replace(jk(**kw), N=Nr)
    import transition; transition.jacket = params_j
    r = case(nb=3, dt=dt); m = metrics(r); k = m["kink"]
    ref.append(dict(dt=dt, Nr=Nr, t_sat=min(m["t_sat"]), peakT=float(r["Tc"].max()), maxmin=m["maxmin_dis_max"],
                    slope_after=k["slope_after_per_h"] if k else None, Erel=float(r["energy_rel_err"])))
    transition.jacket = jk; print(ref[-1], flush=True)
out["refine"] = ref
# 4. Failure controls: each planted fault must make its check fail; the clean code must pass
def run_small(pk):
    It, per = load(3.0); return pk.run(It, per, 2.0, np.full(4, 0.9))
def mk(): return Pack(m50_bank(4, 1), jacket(), phi=(0.75,.5,.5,.75), G_nb=0.05)
fc = {}
r = run_small(mk()); fc["clean"] = dict(E=abs(float(r["energy_rel_err"])), Q=abs(r["charge_err_As"]))
pk = mk(); orig = Pack.flux
def bad_flux(self, T, Q):  # neighbour exchange counted on one side only
    fx = orig(self, T, Q); qn = self.G_nb*(T[1:, -1]-T[:-1, -1]); fx[1:, -1] += 0.5*qn; return fx
pk.flux = types.MethodType(bad_flux, pk); r = run_small(pk); fc["neighbour_one_sided"] = abs(float(r["energy_rel_err"]))
pk = mk(); hb = pk.b.heat
pk.b.heat = lambda I, Tk, V: (lambda a: (1.05*a[0], a[1]))(hb(I, Tk, V))  # heat in the thermal solve 5 % larger than booked
r = run_small(pk); fc["heat_5pct"] = abs(float(r["energy_rel_err"]))  # note: Egen books the same q -> must still pass (no fault in balance)
pk = mk(); sv = pk.b.solve
def bad_solve(It, soc, Tk, Vrc, I_guess=None):
    I, V, x = sv(It, soc, Tk, Vrc, I_guess); I = I.copy(); I[0] *= 1.01; return I, V, x
pk.b.solve = bad_solve; r = run_small(pk); fc["kcl_1pct"] = abs(r["charge_err_As"])
out["failure_controls"] = fc; print(fc, flush=True)
json.dump(out, open("verify.json", "w"), indent=1, default=float)
