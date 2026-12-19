"""Geometry-based estimates of the jacket-to-jacket conductance G_nb and the exposed fractions phi for a single row
of 21700 cells (D = 21.1 mm, H = 70.15 mm) in 5 mm foam-PCM jackets (outer diameter 31.1 mm)."""
import numpy as np, json
D = 31.1e-3; r = D/2; L = 70.15e-3; sig = 5.670e-8; Tm = 320.0
k_air = 0.027
def S_cyl(c):            # shape factor of two parallel equal cylinders in an infinite medium, centre distance w = D + c (upper bound for a gap-only filler)
    w = D + c; return 2*np.pi*L/np.arccosh((4*w**2 - 2*D**2)/(2*D**2))
A = np.pi*D*L
F_touch = (np.pi/2 - 1)/np.pi                 # view factor between two touching equal cylinders
eps = 0.9; eps_eff = 1/(2/eps - 1)
G_rad = 4*sig*Tm**3*eps_eff*F_touch*A
out = dict(D_jacket_mm=D*1e3, L_mm=L*1e3, G_rad=G_rad, cases=[])
for c in (0.2e-3, 0.5e-3, 1.0e-3):
    S = S_cyl(c); out["cases"].append(dict(gap_mm=c*1e3, medium="air", S_m=S, G_cond=k_air*S, G_total=k_air*S + G_rad))
for k in (0.5, 1.0, 3.0):
    S = S_cyl(0.5e-3); out["cases"].append(dict(gap_mm=0.5, medium=f"filler k={k}", S_m=S, G_cond=k*S, G_total=k*S + G_rad))
# exposed fraction: facing arc where the gap between neighbours is thinner than the mean natural-convection boundary layer
g, beta, nu, Pr, dT = 9.81, 1/310., 1.7e-5, 0.71, 15.0
Gr = g*beta*dT*L**3/nu**2
dL = L*3.93*Pr**-0.5*(0.952 + Pr)**0.25*Gr**-0.25     # laminar vertical-plate boundary-layer thickness at x = L
dmean = 0.8*dL                                          # mean over the height (delta ~ x^1/4)
c0 = 0.5e-3
th = np.arccos(1 - (dmean - c0)/D)                      # gap c0 + D(1 - cos th) equals dmean
out.update(Gr=Gr, delta_L_mm=dL*1e3, delta_mean_mm=dmean*1e3, theta_block_deg=np.degrees(th),
           phi_edge=1 - th/np.pi, phi_interior=1 - 2*th/np.pi)
json.dump(out, open("geometry.json", "w"), indent=1)
print(json.dumps(out, indent=1))
