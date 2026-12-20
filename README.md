# PCM-jacket saturation order and current redistribution in parallel lithium-ion cells

This repository holds the Python code, input data, run logs and numerical results behind the paper

> S. V. D. S. Madhyannapu, K. Subbarao, G. Arunagiri, N. V. R. Krishna Devaganugula, M. Pushpalatha, K. Gouthami,
> *PCM-jacket saturation order and current redistribution in parallel lithium-ion cells: effects of aged-cell placement and intercell thermal coupling* (2026).

Repository: https://github.com/msvdsudarsan/pcm-saturation-parallel-cells

Archived version: v1.0.0 on Zenodo, DOI [10.5281/zenodo.25444036](https://doi.org/10.5281/zenodo.25444036). Citation details are in `CITATION.cff`.

Every table value and every figure in the paper can be regenerated from the scripts here.

## What the paper is about

A phase change material (PCM) jacket holds a lithium-ion cell near the melting range of the PCM only until its latent heat is used up. After that the jacket stores only sensible heat and the cell starts to warm again. Studies of PCM cooling usually treat one cell at a time. In a pack, cells are often connected in parallel, and parallel cells share current according to their resistances, which fall as the cells warm. So in a parallel group the jackets do not all run out of latent heat together, and once one jacket is fully molten the current shares can change.

The paper models a row of four parallel-connected LG M50-class cells, each in a 5 mm copper foam–paraffin jacket, with one aged cell (80 % capacity, 1.6 times the resistance). Each jacket is solved with a radial enthalpy method; the jackets exchange heat with the air through their exposed surface and with their neighbours. The cells are coupled through a temperature-dependent equivalent-circuit model (Arrhenius ohmic resistance, Butler–Volmer overpotential) solved for the common terminal voltage at every time step.

## Main results

1. **Saturation order reverses.** With coupled current sharing, the jacket of the fresh interior cell next to the aged cell saturates first. If every cell is forced to carry the same current, the aged cell saturates first. The aged cell sheds current to its neighbours, and the fresh interior cell, which also has the smallest exposed surface, uses up its latent heat first.
2. **Current redistribution after first saturation.** Relative to a control run with ten times the latent heat (no jacket saturates), the current ratio of the first-saturating cell to the last-saturating fresh cell rises gradually by 0.075 on average (maximum 0.16). The shift disappears when the resistances do not depend on temperature.
3. **Placement of the aged cell.** At the edge the aged cell stays cooler, but its fresh neighbours carry more current: the hottest cell spends 97 min instead of 87 min above 50 °C. Keeping the aged cell inside with a modest conductive spacer gives the lowest stress on the hottest cell.
4. **Space between jackets.** Air gaps of 0.2–1 mm leave the redistribution in place (mean shift 0.072–0.100). A conductive gap filler of 0.5–3 W m⁻¹ K⁻¹ lowers the mean shift step by step, from 0.0096 to 0.0008.
5. **Two worked examples.** On a WMTC-derived 45 km/h two-wheeler reference duty, a jacket saturates only on an extended 40 °C working day with an intermediate top-up, and the shift is then about 0.03. A second example compares three placements of an aged cell under burst duty.

What is checked against data and what is predicted is stated plainly in the paper (Table 2). The electrical current sharing is compared with published measurements (Al-Amin et al. 2021 hold-out; Klein and Park 2017 transfer test, mean absolute error 0.061). The PCM jacket solver is verified against the exact one-phase Stefan solution (0.37–0.45 % in melt-front position) and compared with the published copper foam–paraffin experiment of Deng, Zhang and Xia (2016), in which a mock-up cell is heated at known power: with one interface resistance fitted at 6.6 W, the 8.8 and 13.2 W measurements are predicted with a mean absolute error of 2.1 K. The 25 g paraffin charge of the experiment is used for both the latent and the sensible heat. When the same resistance per unit area is applied between each cell and its jacket, as a sensitivity assumption rather than a measured contact resistance, the base case keeps the same saturation order. The coupled PCM–electrical model has not been validated experimentally, and the results at the 3.5–4.4C branch currents of the burst and WMTC duties are extrapolations of the identified model.

## Requirements

Python 3.10 or newer with NumPy, SciPy and Matplotlib (tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11). See `requirements.txt`.

## Files

| File | Purpose |
|---|---|
| `ecm.py` | Parallel-branch equivalent-circuit model (Arrhenius resistance, Butler–Volmer overpotential, Newton solve for the common voltage) |
| `pcmcell.py` | Radial enthalpy solver for one cell and its foam–PCM jacket |
| `coupled.py` | Coupled group model: jackets, neighbour exchange, current–temperature iteration |
| `entropic.py` | Entropic coefficient from the O'Regan et al. (2022) electrode fits |
| `params.py` | Base parameters (Table 1 of the paper) |
| `ident_alamin.py`, `ident_sets.py` | Identification of the electrical parameters on Al-Amin et al. (2021) |
| `kp_transfer.py` | Transfer test against Klein and Park (2017) |
| `verify.py` | Stefan-problem check, cross-check, grid refinement and conservation checks with planted faults |
| `deng_check.py` | Jacket solver against the copper foam–paraffin experiment of Deng et al. (2016) |
| `interface_check.py` | Base burst case rerun with the interface resistance found in `deng_check.py` |
| `transition.py` | Controlled comparison (latent off, equal current, coupled, latent-heat control) |
| `sweep.py` | Parameter variations of the robustness study |
| `geometry.py` | Intercell conductance and exposed fractions for a single row of jackets |
| `robustness.py` | Reversible heat, geometric conductances, gap filler, parameter ensemble |
| `valid_range.py` | Where the runs sit relative to the tested range of the electrical model |
| `ex1_wmtc.py`, `ex1_ctrl.py`, `ts_ex1.py` | Example 1: WMTC-derived e-scooter duty |
| `ex2.py` | Example 2: placement of an aged cell |
| `make_figs.py` | Figures 1–6 of the paper in colour, as vector PDF (`python make_figs.py figures`) |
| `wmtc/` | WMTC part 1, class 0-2 speed trace (ECE/TRANS/WP.29/2022/108, Annex 4, Appendix 12) and its parser |

Each script writes a `.json` (or `.npz`) result file of the same name; these results and the run logs are included. Some long runs are split into parts (`_0` to `_3`) and merged.

## Which script gives which part of the paper

| Paper item | Result files | Script |
|---|---|---|
| Fig. 1 (schematic) | none | `make_figs.py` |
| Fig. 2, Tables 2 and 3 (evidence: Al-Amin hold-out, Klein–Park transfer test, Stefan check) | `ident_alamin.json`, `kp_transfer.json`, `verify.json` | `ident_alamin.py`, `kp_transfer.py`, `verify.py` |
| Section 3.3 (jacket against the Deng et al. experiment) | `deng_check.json`, `interface_check.json` | `deng_check.py`, `interface_check.py` |
| Fig. 3, Table 4 (base burst case, saturation order, controls) | `transition.json`, `transition_runs.npz` | `transition.py` |
| Fig. 4(a) (robustness variations) | `sweep.json` | `sweep.py` |
| Fig. 4(b) (air gaps and gap filler) | `geometry.json`, `robustness.json` | `geometry.py`, `robustness.py` |
| Fig. 5, Table 5 (Example 1, WMTC duty) | `wmtc/wmtc_part1_class02.json`, `ex1_wmtc.json`, `ex1_ctrl.json`, `ts_ex1.npz` | `ex1_wmtc.py`, `ex1_ctrl.py`, `ts_ex1.py` |
| Fig. 6 (Example 2, aged-cell placement) | `ex2.json` | `ex2.py` |
| Identified electrical parameters | `ident_alamin.json`, `ident_sets.json` | `ident_alamin.py`, `ident_sets.py` |
| Tested range of the electrical model | `valid_range.json` | `valid_range.py` |

## Reproduce

```
python verify.py                     # about 1 min
python transition.py
for p in 0 1 2; do python sweep.py $p; done          # writes sweep_0..2.json, merged in that order into sweep.json
for p in 0 1 2 3; do python robustness.py $p 4; done  # writes robustness_0..3.json, merged in run-list order into robustness.json
for p in 0 1 2 3; do python ex1_wmtc.py $p; done
python ex1_ctrl.py
python ts_ex1.py
python ex2.py
python deng_check.py
for p in 0 1 2; do python interface_check.py $p; done; python interface_check.py summary
python make_figs.py figures
```

The current-ratio shift compares the first-saturating cell with a reference fresh cell: the other fresh cell whose jacket saturates last (latest finite saturation time). If no other fresh jacket saturates within the run, the reference is the fresh cell with the highest liquid fraction at the end of the run, and the result files flag it with `ref_unsaturated: true`. The same reference is used in the coupled run and in its latent-heat control (`transition.pick_ref`).

`MANIFEST_sha256.txt` lists the SHA-256 checksum of every file.

## Authors

- Sri Venkata Durga Sudarsan Madhyannapu (corresponding author), Dr. RVR NRI Institute of Technology (Deemed to be University), Andhra Pradesh, India, ORCID 0009-0001-2126-6428
- Kankipati Subbarao, Dr. RVR NRI Institute of Technology (Deemed to be University), Andhra Pradesh, India, ORCID 0009-0000-3953-2950
- G. Arunagiri, Sri Indu Institute of Engineering and Technology, Hyderabad, Telangana, India, ORCID 0009-0002-3657-8819
- N. V. R. Krishna Devaganugula, Sri Vasavi Engineering College, Tadepalligudem, Andhra Pradesh, India, ORCID 0009-0000-2968-327X
- Munjam Pushpalatha, Malla Reddy Engineering College and Management Sciences, Medchal, Telangana, India, ORCID 0009-0008-3446-6497
- Kaleri Gouthami, Malla Reddy Engineering College and Management Sciences, Medchal, Telangana, India, ORCID 0009-0008-6110-5873

## Licence

MIT (see `LICENSE`).
