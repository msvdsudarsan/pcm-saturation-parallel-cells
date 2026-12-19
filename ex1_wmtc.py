"""Worked example 1: illustrative 45 km/h delivery e-scooter, 14S4P pack of LG M50-class cells in foam-PCM jackets,
driven on the WMTC part 1, class 0-2 speed trace (RST45; ECE/TRANS/WP.29/2022/108, Annex 4, Appendix 12, Tables A4.App12/29-32),
repeated without interruption (cold and warm phases are identical speed traces; SOC and temperatures carry over).
The trace is a standardised two-wheeler reference duty profile, not delivery-fleet telemetry and not an EV certification cycle.
All vehicle values below are labelled assumptions. One 4P group (of the 14 in series) is simulated with the coupled model."""
import json, sys, numpy as np
from dataclasses import replace
from params import m50_bank, jacket
from coupled import Pack
from transition import metrics
W = json.load(open('wmtc/wmtc_part1_class02.json')); v = np.array(W['v_kmh'])/3.6           # m/s, t = 0..600 s
VEH = dict(m=200.0, f_rot=1.05, Crr=0.012, CdA=0.60, rho=1.20, g=9.81, grade=0.0, eta_mot=0.85, eta_regen=0.85, k_regen=0.5,
           P_aux=30.0, Ns=14, Np=4)   # assumptions: vehicle+rider+cargo mass, tyres, drag area, motor+controller efficiency, regen share, auxiliaries
GEO = json.load(open('geometry.json'))
def wheel_power(veh=VEH):
    a = np.diff(v); vm = 0.5*(v[1:] + v[:-1])                                      # 600 one-second intervals
    F = veh['f_rot']*veh['m']*a + veh['Crr']*veh['m']*veh['g']*(vm > 0) + 0.5*veh['rho']*veh['CdA']*vm**2 + veh['m']*veh['g']*np.sin(veh['grade'])
    Pw = F*vm
    Pb = np.where(Pw >= 0, Pw/veh['eta_mot'], veh['k_regen']*veh['eta_regen']*Pw) + veh['P_aux']
    return Pw, Pb
def group_current(Pb, Vcell):                         # current of one 4P group; series string of Ns groups, V per cell
    return Pb/(VEH['Ns']*Vcell)
def schedule_power(sched):
    """sched: list of ('wmtc', n_parts) or ('cc', I_group_A, seconds). Returns battery power per second (W, nan where current-controlled)
    and the prescribed group current (A, nan where power-controlled)."""
    _, Pb = wheel_power(); P, Ic = [], []
    for item in sched:
        if item[0] == 'wmtc':
            P.append(np.tile(Pb, item[1])); Ic.append(np.full(600*item[1], np.nan))
        else:
            n = int(item[2]); P.append(np.full(n, np.nan)); Ic.append(np.full(n, item[1]))
    return np.concatenate(P), np.concatenate(Ic)
def run(aged_idx=1, kR=1.6, T_amb=30., sched=(('wmtc', 9),), latent=True, Lmul=1.0, G_nb=None, phi=None, Vcell=None, dt=1.0, rev=1.0):
    G_nb = GEO['cases'][1]['G_total'] if G_nb is None else G_nb
    phi = (GEO['phi_edge'], GEO['phi_interior'], GEO['phi_interior'], GEO['phi_edge']) if phi is None else phi
    b = m50_bank(4, aged_idx, kR=kR); p = jacket(h_out=20., T_amb=T_amb, dt=dt); p = replace(p, L=p.L*Lmul)
    pk = Pack(b, p, phi=phi, G_nb=G_nb, latent=latent, rev=rev)
    P, Ic = schedule_power(sched); n = len(P)
    Vc = np.full(n, 3.6) if Vcell is None else Vcell
    I = np.where(np.isnan(P), Ic, group_current(np.nan_to_num(P), Vc))
    r = pk.run(lambda t: I[min(int(t), n-1)], n, dt, np.full(4, 0.95), T0=None)
    r['aged_idx'] = aged_idx; r['per'] = 600; r['I_group'] = I; r['n'] = n
    return r
def solve(npass=4, **kw):
    """Fixed-point passes: the group current is recomputed from the terminal voltage of the previous pass (constant power at the battery)."""
    r = run(**kw); ch = []
    for _ in range(npass - 1):
        Vc = np.interp(np.arange(r['n']) + 0.5, r['t'], np.where(np.isfinite(r['V']), r['V'], 3.6))
        r2 = run(Vcell=Vc, **kw); ch.append(float(np.nanmax(np.abs(np.interp(r2['t'], r['t'], r['V']) - r2['V'])))); r = r2
    r['V_pass_change'] = ch
    return r
Rg = 8.314
def stress(r, Ea=35e3):
    T = r["Tc"] + 273.15; w = np.exp(-Ea/Rg*(1/T - 1/298.15)); dt = np.diff(np.r_[0, r["t"]])[:, None]
    return (np.abs(r["I"])*w*dt).sum(0)/3600
if __name__ == '__main__':
    Pw, Pb = wheel_power()
    E_wh = Pb.sum()/3600; dist = (0.5*(v[1:]+v[:-1])).sum()/1000
    info = dict(distance_km=dist, E_batt_Wh_per_part=E_wh, Wh_per_km=E_wh/dist, P_batt_max_W=float(Pb.max()), P_batt_min_W=float(Pb.min()),
                I_group_max_A=float(Pb.max()/(14*3.6)), mean_I_group_A=float(Pb.mean()/(14*3.6)))
    print(json.dumps(info))
    out = dict(vehicle=VEH, cycle=info, source=W['source'], runs={})
    t_ch = 8*Pb.sum()/(14*3.6)/20.0                                    # s at 20 A to return the charge of 8 parts at nominal voltage
    day = (('wmtc', 8), ('cc', -20.0, t_ch), ('wmtc', 8))   # two delivery runs with a 1C (20 A per group) top-up between them (labelled scenario)
    G_fill = GEO['cases'][4]['G_total']
    cases = (('aged_interior', dict(aged_idx=1)), ('aged_edge', dict(aged_idx=0)), ('all_fresh', dict(aged_idx=None)),
             ('aged_interior_40C', dict(aged_idx=1, T_amb=40.)), ('aged_edge_40C', dict(aged_idx=0, T_amb=40.)),
             ('day_aged_interior_40C', dict(aged_idx=1, T_amb=40., sched=day)), ('day_aged_edge_40C', dict(aged_idx=0, T_amb=40., sched=day)),
             ('day_aged_interior_40C_filler', dict(aged_idx=1, T_amb=40., sched=day, G_nb=G_fill)))
    part = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for i, (name, kw) in enumerate(cases):
        if part is not None and i % 4 != part: continue
        r = solve(**kw); m = metrics(r); dt = np.diff(np.r_[0, r['t']])
        big = r['Itot'] > 20.0                        # discharge samples above 1C per cell on average
        rat = np.abs(r['I'][big]).max(1)/np.abs(r['I'][big]).min(1)
        row = dict(t_sat=m['t_sat'], peakT=r['Tc'].max(0).tolist(), fl_end=r['fl'][-1].tolist(), fl_max=r['fl'].max(0).tolist(),
                   soc_min=r['soc'].min(0).tolist(), soc_end=r['soc'][-1].tolist(), maxmin_above1C=float(rat.max()), maxmin_above1C_p95=float(np.percentile(rat, 95)),
                   aged_fresh=m.get('aged_fresh_dis'), time_above_50C_s=((r['Tc'] > 50)*dt[:, None]).sum(0).tolist(), stress35=stress(r).tolist(),
                   Erel=float(r['energy_rel_err']), Qerr=float(r['charge_err_As']), nonconv=int(r['nonconv']), V_pass_change=r['V_pass_change'],
                   Vmin=float(np.nanmin(r['V'])), Imax_cell=float(np.abs(r['I']).max()), duration_s=float(r['t'][-1]))
        S = np.array(row['stress35']); row['stress_spread'] = float(S.max()/S.min())
        out['runs'][name] = row
        print(name, json.dumps({k: (np.round(row[k], 3).tolist() if isinstance(row[k], list) else row[k]) for k in ('t_sat', 'peakT', 'fl_max', 'soc_min', 'maxmin_above1C', 'stress_spread', 'Erel', 'Vmin', 'V_pass_change')}), flush=True)
    json.dump(out, open(f'ex1_wmtc{"" if part is None else "_%d" % part}.json', 'w'), indent=1, default=float)
