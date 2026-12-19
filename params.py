"""Traceable parameter sets. ID-15: Al-Amin (2021) identification with Ea_ohm = 15 kJ/mol (ident_sets.json, plot-read 1C target).
LG M50-class cell: Al-Amin per-cell parameters scaled by capacity ratio 3/5 (labelled assumption, Chen 2020 gives no whole-cell R).
Aged cell (labelled scenario): capacity 0.8, resistance factor k_R applied to R_ohm and 1/I0. Al-Amin (2021) report +76% to +109%
resistance for 25-27% capacity loss; linear interpolation to 20% loss gives about +56% to +81%; centre 1.6, range 1.3-2.0."""
import json, numpy as np
from ecm import Bank, ocv_lgm50
from pcmcell import P
_id = [r for r in json.load(open("ident_sets.json"))["rows"] if r["target1C"].startswith("plot") and r["Ea_ohm"] == 15e3][0]
ID = dict(Rohm_ref=_id["Rohm_ref"], I0_ref=_id["I0_ref"], Ea_ohm=_id["Ea_ohm"], Ea_ct=_id["Ea_ct"])
SCALE = 3.0 / 5.0
_rows = {r["Ea_ohm"]: r for r in json.load(open("ident_sets.json"))["rows"] if r["target1C"].startswith("plot")}
def idset(Ea_ohm):
    r = _rows[Ea_ohm]; return dict(Rohm_ref=r["Rohm_ref"], I0_ref=r["I0_ref"], Ea_ohm=r["Ea_ohm"], Ea_ct=r["Ea_ct"])
def m50_bank(N, aged_idx=None, kR=1.6, cap=0.8, Ric=0.5e-3, Ea_ohm=None, Ea_ct=None, Rmul=1.0, ids=None):
    P0 = ID if ids is None else idset(ids)
    Q = np.full(N, 5.0); R = np.full(N, P0["Rohm_ref"] * SCALE * Rmul); I0 = np.full(N, P0["I0_ref"] / SCALE / Rmul)
    if aged_idx is not None:
        Q[aged_idx] *= cap; R[aged_idx] *= kR; I0[aged_idx] /= kR
    return Bank(Q=Q, Rohm_ref=R, I0_ref=I0, Ric=np.full(N, Ric) if np.ndim(Ric) == 0 else Ric,
                Ea_ohm=P0["Ea_ohm"] if Ea_ohm is None else Ea_ohm, Ea_ct=P0["Ea_ct"] if Ea_ct is None else Ea_ct, ocv=ocv_lgm50)
def jacket(**kw):
    base = dict(eps=0.9, N=20, dt=2.0, T_amb=30.0, h_out=20.0)
    base.update(kw); return P(**base)
