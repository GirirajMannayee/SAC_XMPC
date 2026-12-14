# SAC–X-MPC: explainable hybrid Soft Actor–Critic and constrained MPC with supervisory command validation

Code, trained models, data, figures and tables for the manuscript

> **Explainable hybrid Soft Actor–Critic and constrained model predictive control with supervisory command validation for industrial manipulator motion planning in dynamic workcells**
> Giriraj Mannayee, School of Mechanical Engineering, Vellore Institute of Technology (VIT), Vellore, India

**All results are numerical simulation results** from a reduced-order planar model of a FANUC LR Mate 200iD pick-and-place cell (TCP as an inflated point, double-integrator dynamics). They are not ROBOGUIDE or physical-robot measurements; see *Scope and limitations*.

---

## What the repository contains

| Folder | Contents |
|---|---|
| `src/` | Simulation and control source code: plant, scenarios S1–S8, controllers M1–M5, NumPy SAC, X-MPC (SciPy SLSQP), supervisor, SAC training, matched-trial evaluation, constraint-layer benchmark, 3-D workcell renderer |
| `models/sac/` | Trained SAC actor weights for five seeds (`*_best.npz`, `*_final.npz`) and training logs (`trainlog_seed*.json`) |
| `data/benchmark/` | Constraint-layer benchmark outputs (Section 5.1; Tables 12–13; Figs. 9–13) |
| `data/simstudy/` | Matched-trial study outputs (Sections 5.2–5.4; Tables 14–16; Figs. 14–18) |
| `data/intermediate/` | Per-solve timing, logged benchmark episode and latency arrays used by the figure scripts |
| `data/SAC_XMPC_DataPack.xlsx` | **Complete data workbook** (45 sheets): every manuscript table plus every trial-level and summary data set |
| `figures/` | Published figures Fig01–Fig18 and the graphical abstract (600 dpi JPEG) |
| `tables/` | All 16 tables and Algorithm 1 as Word (`docx/`), CSV (`csv/`) and Markdown (`markdown/`) |
| `scripts/` | Figure generation, Excel data-pack builder, plotting style, `run_all.sh` |
| `manuscript/` | Manuscript, highlights and graphical abstract |
| `docs/` | Data dictionary, figure/table-to-source map, reproduction notes |

## Quick start

```bash
git clone https://github.com/<your-account>/SAC-XMPC-Sim.git
cd SAC-XMPC-Sim
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# regenerate all figures from the shipped data (a few minutes)
python scripts/make_figs_schematic.py      # Figs. 1-8
python scripts/make_figs_benchmark.py      # Figs. 9-13 (+ Table 12/13 CSVs)
python scripts/make_figs_simstudy.py       # Tables 14-16 CSVs, Figs. 3, 14-18, graphical abstract
python scripts/build_datapack_xlsx.py      # data/SAC_XMPC_DataPack.xlsx
```

Regenerated figures are written to `figures_regenerated/` (set `FIGDIR` to change this); the published versions in `figures/` are never overwritten. Regenerated panels carry the same data; a few text labels may sit a few points differently because the plotting style module is a plain-matplotlib re-implementation.

## Full reproduction from scratch

```bash
bash scripts/run_all.sh          # benchmark -> SAC training (5 seeds) -> evaluation, written to results_rerun/
```

or step by step:

| Step | Command | Output | Indicative time (2 CPU cores) |
|---|---|---|---|
| 1. Constraint-layer benchmark | `python src/constraint_layer_benchmark.py data/benchmark` | `data/benchmark/*.csv`, `data/benchmark/intermediate/` | tens of minutes |
| 2. Train SAC, seeds 0–4 | `python src/train_sac.py <seed> 40000 models/sac` | actor weights + logs | ≈ 4 min per seed |
| 3. Matched-trial evaluation | `python src/eval_all.py data/simstudy models/sac 30` | `main_rows.json`, ablation, payload, seed and logged-S6 files | tens of minutes |
| 4. Tables 14–16 and figures | `python scripts/make_figs_simstudy.py` | summary CSVs, Figs. 14–18 | ≈ 1 min |

Step 1 writes its per-solve timing and logged episode to `data/benchmark/intermediate/`; copy them to `data/intermediate/` before running `make_figs_benchmark.py` on new results. Solve and inference times depend on hardware; all other quantities are deterministic for the fixed seeds in the code (checked: re-running S8 trial 0 and benchmark static scene 0 reproduces the stored outcomes exactly).

## Key settings

* Plant: Δt = 0.1 s, speed limit 0.6 m s⁻¹, acceleration limit 3.0 m s⁻², inflated body radius 60 mm, cell 1500 × 1200 mm.
* X-MPC: horizon N = 8, required clearance 30 mm, policy-deviation weight w_a = 0.08 (0 for MPC-only), SciPy SLSQP ≤ 60 iterations, warm start.
* Supervisor: solver status, recomputed residuals (2 mm), command bounds, state age, 80 ms deadline; shifted previous solution kept after a rejection.
* SAC: residual policy over a goal-directed prior, 2 × 128 ReLU, lr 1e-3, γ 0.98, τ 0.005, batch 256, buffer 2 × 10⁵, 4 × 10⁴ steps, five seeds; seed 2 (validation success 93.3 %) frozen for testing.
* Test design: 8 scenarios × 30 matched trials × 5 controllers = 1200 trials.

## Headline results (simulation)

| Controller | Success % | Collision % | Timeout % |
|---|---|---|---|
| M1 taught path | 76.7 | 23.3 | 0.0 |
| M2 RRT* + smoothing | 92.5 | 7.5 | 0.0 |
| M3 MPC-only | 88.3 | 0.0 | 11.7 |
| M4 SAC-only | 78.3 | 18.3 | 3.3 |
| M5 SAC–X-MPC + supervisor | 88.3 | 0.0 | 11.7 |

On the held-out arrangement S8, SAC-only collided in 30/30 trials and SAC–X-MPC succeeded in 29/30 (97 %). Median computation per update: M5 15.3 ms (P95 24.2 ms), M3 17.1 ms (P95 38.7 ms). Full statistics are in `data/simstudy/` and the workbook.

## Scope and limitations

* Planar, reduced-order surrogate of the workcell: no joint-space kinematics, link geometry, joint limits or vendor motion control.
* Computation times were measured with an interpreted SLSQP solver on a shared two-core cloud container and do not transfer to other hardware.
* ROBOGUIDE co-simulation and physical-robot validation are future work. The planning risk indicator and the supervisory gate are not certified safety functions.

## Citation

If you use this code or data, please cite the article (details in `CITATION.cff`, to be updated on publication).

## Licence

Source code: MIT (see `LICENSE`). Data, figures and tables: CC BY 4.0. The manuscript files in `manuscript/` are provided for reference only; copyright follows the publisher's agreement.

## Contact

Giriraj Mannayee — m.giriraj@vit.ac.in
