# Data dictionary

Units: distance m unless a column ends in `_mm`; time s; computation ms; acceleration m s⁻²; velocity m s⁻¹.
`status` ∈ {`success`, `collision`, `timeout`}. Controllers: M1 taught path, M2 RRT* + smoothing, M3 MPC-only, M4 SAC-only, M5 SAC–X-MPC + supervisor. Scenarios S1–S8 are defined in Table 8 and `src/xmpc_sim.py` (`make_scenario`).

## Constraint-layer benchmark (`data/benchmark/`)

| File | Columns |
|---|---|
| `benchmark_trials.csv` | `mode` (prop = surrogate proposal only, mpc = MPC-only, hybrid = proposal + MPC, hybrid_sup = proposal + MPC + supervisor), `kind` (static/moving/mixed), `trial`, `status`, `T` completion or end time, `dmin` minimum clearance (negative = penetration of the inflated body), `path` TCP path length, `rej` supervisor rejections, `err` final position error |
| `benchmark_table12.csv` | `config`, `scene`, `n`, `succ`, `coll`, `dmin_med_mm`, `T_med`, `path_med`, `st50`/`st95`/`stmax` solve-time percentiles (ms), `rej` |
| `benchmark_deadline_stress.csv` | `trial`, `deadline` (ms; 1e9 = none), `mode`, `status`, `T`, `dmin`, `rej`, `nsolve` |
| `benchmark_sensitivity.csv` | `N` horizon, `dreq` required clearance (m), `trial`, `status`, `T`, `dmin`, `rej`, `st95`/`stmed` per-episode solve-time P95/median (ms) |
| `benchmark_table13_sensitivity.csv` | per (`N`, `dreq`): `succ`, `n`, mean `T`, `dmin_mm`, `st50`, `st95`, total `rej` |
| `benchmark_attribution.csv` | `t`; normalised sensitivity of the first optimised command to ±20 mm (or mm s⁻¹) perturbations of four observation groups; objective terms `J_*`; `dpred` predicted minimum clearance; `*_share` attribution shares |
| `episode_{prop,mpc,hybrid_sup}.csv` | per 0.1 s update: `t`, position `x,y`, velocity `vx,vy`, applied command `ux,uy`, proposal `upx,upy`, clearance `dmin`; for optimising modes also active-constraint flags `act_clear/act_vel/act_u`, solve time `st` (ms), supervisor `reason`, `dpred`, objective terms `J_track, J_effort, J_smooth, J_risk, J_policy, J_terminal` |

`data/intermediate/solve_times.csv`: `mode`, `kind`, `ms` (every solve). `attr_rho.csv`: Spearman ρ between consecutive attribution rankings. `logged_episode.pkl`: obstacles and logs of the benchmark scene of Fig. 9. `lat.pkl`: per-update computation arrays (`mpc`, `sac`, `sup`, `tot`) for M3–M5.

## Matched-trial study (`data/simstudy/`)

| File | Columns |
|---|---|
| `main_rows.json` | `controller`, `scenario`, `trial`, `payload` (kg), `status`, `T`, `dmin`, `path`, `jerk` (integrated squared jerk, m² s⁻⁵), `effort` (kinematic effort proxy, m² s⁻³), `final_err`, `rej`, `mpc_med/mpc_p95/mpc_max` (ms), `n_upd`, `sac_med` (ms), `plan_med` (ms, RRT*), `n_plan` |
| `main_timing.pkl` | per trial lists `mpc_ms`, `sac_ms`, `sup_ms`, `plan_ms` |
| `table14_outcomes.csv` | per controller counts, percentages and Wilson 95 % limits of success/collision/timeout |
| `table14_paired.csv` | M5 versus each controller: success difference (pp) with bootstrap CI, discordant pairs `n10/n01`, exact McNemar p, collision discordance, Wilcoxon on paired cycle time, Benjamini–Hochberg `q_*` |
| `scenario_success.csv` | success % per controller × scenario |
| `table15_continuous.csv` | clearance (mm, non-collision trials of S2–S8), cycle time, path length, jerk, effort (successful trials), final error (mm, all trials) |
| `ablation_rows.json`, `ablation_summary.csv` | M5 without risk term / without supervisor on S4–S6, plus SAC-only and full M5 |
| `payload_rows.json`, `payload_summary.csv` | M3, M4, M5 at 0.5–3.0 kg, 20 scenes per level |
| `seed_rows.json`, `seed_summary.csv` | SAC-only result of each training seed on all 240 test scenes |
| `logged_S6.pkl` | scene, per-controller logs of S6 trial 0, selected seed |

## SAC models (`models/sac/`)

`actor_seed{s}_{best,final}.npz`: actor weights (load with `X.SAC(0).load_actor([w[k] for k in w.files])`). `trainlog_seed{s}.json`: every 2000 steps `ret` (mean return of last 20 episodes), `val_success`, `val_collision`, `val_timeout` on 30 fixed validation scenes, `qloss`, `alpha`, `entropy`, `wall_s`; plus `best_step`, `best_val_success`.
