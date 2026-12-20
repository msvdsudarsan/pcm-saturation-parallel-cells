"""Figures of the paper (PDF) made only from the result files and ts_ex1.npz. Output folder given as argv[1]."""
import json, sys, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from transition import pick_ref
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
out = sys.argv[1] if len(sys.argv) > 1 else "."
def save(fig, name): fig.savefig(os.path.join(out, name), bbox_inches="tight"); plt.close(fig)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"   # categorical slots 1-4, fixed order
CC = (C1, C2, C3, C4)   # colour of cell 1..4
GR = "#9a9a9a"
lab = lambda ax, s: ax.text(0.01, 0.97, s, transform=ax.transAxes, va="top", fontweight="bold")

# Fig 1 schematic
fig, ax = plt.subplots(figsize=(6.6, 2.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
xs = [1.6, 3.8, 6.0, 8.2]
for j, x in enumerate(xs):
    ax.add_patch(Circle((x, 1.5), 0.95, fc="#f6dfa8", ec="#8a6d1f", lw=0.7)); ax.add_patch(Circle((x, 1.5), 0.62, fc=CC[j], ec="k", lw=0.7))
    ax.text(x, 1.5, f"cell {j+1}" + ("\n(aged)" if j == 1 else ""), ha="center", va="center", fontsize=7, color="w", fontweight="bold")
    ax.plot([x, x], [2.12, 3.0], "k", lw=0.7); ax.text(x + 0.08, 2.6, r"$I_%d$" % (j+1), fontsize=8)
    ax.text(x, 0.25, r"$h,\ \varphi_%d$" % (j+1), ha="center", fontsize=7)
ax.plot([xs[0], xs[-1]], [3.0, 3.0], "k", lw=1.2); ax.text(9.0, 3.05, r"$V$, $I_{tot}=\sum I_j$", fontsize=8)
for a, b in zip(xs[:-1], xs[1:]):
    ax.add_patch(FancyArrowPatch((a + 0.97, 1.5), (b - 0.97, 1.5), arrowstyle="<->", mutation_scale=7, lw=0.8, color="#c0392b"))
    ax.text(0.5*(a+b), 1.62, r"$G_{nb}$", ha="center", fontsize=7)
ax.text(0.15, 2.45, "foam–PCM jacket", fontsize=7); ax.annotate("", xy=(1.05, 2.25), xytext=(0.7, 2.4), arrowprops=dict(arrowstyle="-", lw=0.5))
ax.text(5.0, 0.0, r"air at $T_{amb}$, exposed fraction $\varphi_j$ of the jacket surface", ha="center", fontsize=7)
save(fig, "fig1_schematic.pdf")

# Fig 2 evidence
K = json.load(open("kp_transfer.json"))["bv"]["rows"]; N = json.load(open("verify.json"))["neumann"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8))
for r in K:
    f = "k" if r[1] == 20 else "w"
    ax[0].plot(r[4], r[3], "o", color=C2, ms=4, mfc=C2 if r[1] == 20 else "w", mew=0.8); ax[0].plot(r[6], r[5], "s", color=C1, ms=4, mfc=C1 if r[1] == 20 else "w", mew=0.8)
ax[0].plot([.5, 1.8], [.5, 1.8], "k:", lw=.8); ax[0].set_xlabel(r"measured $I/\bar I$ (Klein and Park, 2017)"); ax[0].set_ylabel(r"predicted $I/\bar I$")
ax[0].text(1.27, 0.62, "circles: hottest cell\nsquares: coldest cell\nfilled: $\\Delta T$ = 20 K", fontsize=7); lab(ax[0], "(a)")
tt = np.array([r[0] for r in N["rows"]]); lam = N["lam"]; tf = np.linspace(0, 2600, 200)
ax[1].plot(tf/60, 2e3*lam*np.sqrt(0.2/(820*2000)*tf), "-", color=C1, lw=1.2, label="similarity solution")
ax[1].plot(tt/60, [r[1] for r in N["rows"]], "o", color=C2, ms=5, mfc="w", mew=1.0, label="enthalpy solver")
for r in N["rows"]: ax[1].text(r[0]/60 + 0.8, r[1] - 0.7, "%.2f %%" % r[3], fontsize=7)
ax[1].set_xlabel("time (min)"); ax[1].set_ylabel("melt-front position (mm)"); ax[1].legend(fontsize=7, frameon=False, loc="lower right"); lab(ax[1], "(b)")
fig.tight_layout(); save(fig, "fig2_evidence.pdf")

# Fig 3 base case
d = np.load("transition_runs.npz", allow_pickle=True); g = lambda c, k: d[f"{c}__{k}"]
c, k, e = "C4_mixed_PCM_coupled", "CTRL_noSat_Lx10", "C3_mixed_PCM_equalI"; t = g(c, "t")/3600; s, ref = 2, 0
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True); ax = ax.ravel()
for case, ls, lb, col in ((c, "-", "coupled sharing", C1), (k, "--", "control, latent heat ×10", C2)):
    I = g(case, "I"); Tc = g(case, "Tc"); dis = g(case, "Itot") > 0
    ax[0].plot(t, np.where(dis, I[:, s]/I[:, ref], np.nan), ls, color=col, lw=1.0, label=lb); ax[1].plot(t, Tc[:, s]-Tc[:, ref], ls, color=col, lw=1.0)
sty = ("-", ":", "-.", "--")
for j in range(4):
    ax[2].plot(t, g(c, "fl")[:, j], color=CC[j], ls=sty[j], lw=1.1, label=f"cell {j+1}" + (" (aged)" if j == 1 else ""))
    ax[3].plot(t, g(e, "fl")[:, j], color=CC[j], ls=sty[j], lw=1.1)
for a in ax[:3]: a.axvline(5118/3600, color=GR, lw=0.6)
ax[3].axvline(2926/3600, color=GR, lw=0.6)
ax[0].set_ylabel(r"$I_3/I_1$ (discharge)"); ax[1].set_ylabel(r"$T_3-T_1$ (K)"); ax[2].set_ylabel("liquid fraction, coupled"); ax[3].set_ylabel("liquid fraction, equal current")
ax[2].set_xlabel("time (h)"); ax[3].set_xlabel("time (h)"); ax[0].legend(fontsize=7, frameon=False, loc="upper center"); ax[2].legend(fontsize=6.5, frameon=False, loc="lower right")
for a, s_ in zip(ax, "abcd"): lab(a, f"({s_})")
fig.tight_layout(); save(fig, "fig3_base.pdf")

# Fig 4 sweep and intercell coupling
S = [r for r in json.load(open("sweep.json")) if "s" in r and not r["name"].startswith("ids")]
names = {"base": "base", "G_nb=0.01": r"$G_{nb}$ 0.01 W/K", "phi=(1.0, 0.5, 0.5, 1.0)": r"$\varphi_{edge}$ 1.0", "Cb=2.0": "2C bursts",
         "Ea_ct=40000.0": r"$E_{ct}$ 40 kJ/mol", "Ea_ohm=25000.0": r"$E_{ohm}$ 25 kJ/mol", "Ric=0.002": r"$R_{ic}$ 2 mΩ", "T_amb=25.0": r"$T_{amb}$ 25 °C",
         "kR=1.3": r"$k_R$ 1.3", "G_nb=0.2": r"$G_{nb}$ 0.2 W/K", "h_out=10.0": r"$h$ 10 W/m²K", "aged_idx=None": "all fresh", "Ea_ct=70000.0": r"$E_{ct}$ 70 kJ/mol",
         "Rmul=0.7": r"$R$ ×0.7", "kR=2.0": r"$k_R$ 2.0", "phi=(0.6, 0.5, 0.5, 0.6)": r"$\varphi_{edge}$ 0.6", "aged_idx=0": "aged at edge",
         "Ea_ohm=5000.0": r"$E_{ohm}$ 5 kJ/mol", "Rmul=1.4": r"$R$ ×1.4"}
fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
y = np.arange(len(S))
ax[0].barh(y-0.2, [r["drho_before_mean"] for r in S], 0.4, color=C1, label="2400 s before first saturation")
ax[0].barh(y+0.2, [r["drho_after_mean"] for r in S], 0.4, color=C2, label="after first saturation")
ax[0].set_yticks(y); ax[0].set_yticklabels([names.get(r["name"], r["name"]) for r in S], fontsize=6.5); ax[0].invert_yaxis()
ax[0].set_xlabel(r"mean $\Delta\rho$"); ax[0].legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); lab(ax[0], "(a)")
G = json.load(open("geometry.json")); R = {r["name"]: r for r in json.load(open("robustness.json"))}
pts = [("geo air 0.2mm", "air 0.2 mm"), ("geo air 0.5mm", "air 0.5 mm"), ("geo air 1.0mm", "air 1.0 mm"),
       ("geo filler k=0.5", "filler 0.5 W/mK"), ("geo filler k=1", "filler 1 W/mK"), ("geo filler k=3", "filler 3 W/mK")]
Gv = [c["G_total"] for c in G["cases"]]
dm = [R[n]["drho_after_mean"] for n, _ in pts]; dx = [R[n]["drho_after_max"] for n, _ in pts]
ax[1].semilogx(Gv, dm, "o-", color=C1, ms=5, lw=1.0, label=r"mean $\Delta\rho$"); ax[1].semilogx(Gv, dx, "s--", color=C2, ms=4.5, mfc="w", lw=1.0, label=r"max $\Delta\rho$")
for gv, m, (_, l) in zip(Gv, dx, pts): ax[1].text(gv*1.08, m + 0.006, l, fontsize=6, rotation=0)
ax[1].set_xlabel(r"intercell conductance $G_{nb}$ (W/K)"); ax[1].set_ylabel(r"$\Delta\rho$ after first saturation"); ax[1].legend(fontsize=7, frameon=False, loc="upper right"); lab(ax[1], "(b)")
ax[1].set_ylim(-0.01, 0.23)
fig.tight_layout(); save(fig, "fig4_coupling.pdf")

# Fig 5 WMTC example
W = json.load(open("wmtc/wmtc_part1_class02.json")); X = np.load("ts_ex1.npz"); th = X["t"]/3600
fig = plt.figure(figsize=(6.8, 5.6)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
a0 = fig.add_subplot(gs[0, 0]); a0.plot(W["t_s"], W["v_kmh"], color=C1, lw=0.9); a0.set_xlabel("time in part 1 (s)"); a0.set_ylabel("speed (km/h)"); lab(a0, "(a)")
a1 = fig.add_subplot(gs[0, 1]); n = len(X["Ig"]); a1.plot(np.arange(n)/3600, X["Ig"], color=C1, lw=0.3); a1.set_ylabel("group current (A)"); a1.set_xlabel("time (h)"); lab(a1, "(b)")
a2 = fig.add_subplot(gs[1, :]); a3 = fig.add_subplot(gs[2, :], sharex=a2)
fl = X["fl"]; ts = np.array([th[np.argmax(fl[:, j] >= 0.99)] if (fl[:, j] >= 0.99).any() else np.nan for j in range(4)]); s = int(np.nanargmin(ts))
fresh = [j for j in range(4) if j not in (s, 0)]; ref, ref_unsat = pick_ref(np.where(np.isfinite(ts), ts, np.inf), fl[-1], fresh)
for j in range(4): a2.plot(th, fl[:, j], color=CC[j], ls=sty[j], lw=1.1, label=f"cell {j+1}" + (" (aged, edge)" if j == 0 else ""))
a2.set_ylabel("liquid fraction"); a2.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0.03, 1.0)); lab(a2, "(c)")
dis = X["Itot"] > 20.0; dr = X["I"][:, s]/X["I"][:, ref] - X["Ic"][:, s]/X["Ic"][:, ref]
a3.plot(th[dis], dr[dis], ".", color=C2, ms=1.2); a3.set_ylabel(r"$\Delta\rho$ (cell %d / cell %d)" % (s+1, ref+1)); a3.set_xlabel("time (h)"); lab(a3, "(d)")
for a in (a2, a3): a.axvline(ts[s], color=GR, lw=0.6)
fig.tight_layout(); save(fig, "fig5_wmtc.pdf")
print("first", s+1, "ref", ref+1, "t_sat_s", np.round(ts*3600))

# Fig 6 example 2
E = json.load(open("ex2.json")); cfg = (("aged_interior", "aged cell inside"), ("aged_edge", "aged cell at edge"), ("aged_interior_spreader", r"inside + spreader ($G_{nb}$ 0.2 W/K)"))
fig, ax = plt.subplots(figsize=(6.4, 2.8)); w = 0.26
for i, (nme, lb) in enumerate(cfg):
    m = np.array(E[f"{nme}_kR1.6"]["stress"]["35"]); lo = np.array(E[f"{nme}_kR1.3"]["stress"]["35"]); hi = np.array(E[f"{nme}_kR2.0"]["stress"]["35"])
    ax.bar(np.arange(4)+(i-1)*w, m, w, color=(C1, C2, C3)[i], edgecolor="white", lw=.8, label=lb,
           yerr=[np.maximum(m-np.minimum(lo, hi), 0), np.maximum(np.maximum(lo, hi)-m, 0)], capsize=2, error_kw=dict(lw=.6))
ax.set_xticks(range(4)); ax.set_xticklabels(["position 1 (edge)", "position 2", "position 3", "position 4 (edge)"])
ax.set_ylabel(r"stress index $S_j$ (A h)"); ax.legend(fontsize=7, frameon=False); fig.tight_layout(); save(fig, "fig6_example2.pdf")
print("figs ok")
