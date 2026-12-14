"""Build data/SAC_XMPC_DataPack.xlsx: every number behind Tables 12-16 and Figs. 9-18 in one workbook.

Run from the repository root:  python scripts/build_datapack_xlsx.py
Inputs are the shipped files in data/ and models/sac/; nothing is recomputed except the
latency percentiles of Table 16, which are summarised from data/intermediate/lat.pkl.
"""
import os, json, pickle, glob, csv
import numpy as np, pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = lambda *p: os.path.join(ROOT, *p)
OUT = D("data", "SAC_XMPC_DataPack.xlsx")

sheets = {}   # name -> (DataFrame, description)

# ---------------- manuscript tables (as published) ----------------
for f in sorted(glob.glob(D("tables", "csv", "*.csv"))):
    rows = list(csv.reader(open(f, encoding="utf-8-sig")))
    title, header, body = rows[0][0], rows[1], rows[2:]
    name = os.path.basename(f)[:-4].replace("Table_", "T").replace("Algorithm_", "Alg")
    sheets[f"MS_{name}"] = (pd.DataFrame(body, columns=header), f"Manuscript {title}")

# ---------------- constraint-layer benchmark (Section 5.1) ----------------
B = D("data", "benchmark"); I = D("data", "intermediate")
sheets["B_T12_summary"] = (pd.read_csv(f"{B}/benchmark_table12.csv"), "Table 12 source: per configuration x scene type (dmin in mm, solve times in ms)")
sheets["B_trials"] = (pd.read_csv(f"{B}/benchmark_trials.csv"), "240 benchmark trials (4 configurations x 60 matched scenes); dmin in m, T in s, path in m")
st = pd.read_csv(f"{I}/solve_times.csv")
sheets["B_solve_times"] = (st, "Every measured SLSQP solve time in the 60-scene benchmark (ms); Fig. 12a")
sheets["B_deadline_stress"] = (pd.read_csv(f"{B}/benchmark_deadline_stress.csv"), "Deadline stress test, 15 mixed scenes (Table 13 upper block)")
sheets["B_sensitivity_trials"] = (pd.read_csv(f"{B}/benchmark_sensitivity.csv"), "Horizon N x required clearance sweep, 8 scenes per cell, 80 ms deadline (per trial)")
sheets["B_T13_sensitivity"] = (pd.read_csv(f"{B}/benchmark_table13_sensitivity.csv"), "Table 13 lower block / Fig. 13 summary")
sheets["B_attribution"] = (pd.read_csv(f"{B}/benchmark_attribution.csv"), "Perturbation attribution per update of the logged scene (Fig. 11)")
sheets["B_attr_rank_rho"] = (pd.read_csv(f"{I}/attr_rho.csv"), "Spearman rho of attribution ranks between consecutive updates (Fig. 11c)")
for m, lab in [("prop", "surrogate proposal only"), ("mpc", "MPC-only"), ("hybrid_sup", "proposal + MPC + supervisor")]:
    sheets[f"B_episode_{m}"] = (pd.read_csv(f"{B}/episode_{m}.csv"), f"Logged mixed scene, {lab}: state, command, objective terms per 0.1 s update (Figs. 9-10)")
E = pickle.load(open(f"{I}/logged_episode.pkl", "rb"))
sheets["B_episode_obstacles"] = (pd.DataFrame([dict(obstacle=i + 1, x0_m=o["p0"][0], y0_m=o["p0"][1], vx_mps=o["v"][0], vy_mps=o["v"][1], radius_m=o["r"])
                                               for i, o in enumerate(E["obs"])]), "Obstacles of the logged benchmark scene")

# ---------------- matched-trial simulation study (Sections 5.2-5.4) ----------------
S = D("data", "simstudy")
sheets["S_main_trials"] = (pd.DataFrame(json.load(open(f"{S}/main_rows.json"))), "1200 matched trials (M1-M5 x S1-S8 x 30); dmin/path in m, T in s, final_err in m, times in ms")
sheets["S_T14_outcomes"] = (pd.read_csv(f"{S}/table14_outcomes.csv"), "Table 14: success/collision/timeout counts, % and Wilson 95 % CI")
sheets["S_T14_paired"] = (pd.read_csv(f"{S}/table14_paired.csv"), "Table 14: paired M5 comparisons (bootstrap CI, McNemar exact p, Wilcoxon on cycle time, BH q)")
sheets["S_scenario_success"] = (pd.read_csv(f"{S}/scenario_success.csv"), "Fig. 16b: success % per controller x scenario")
sheets["S_T15_continuous"] = (pd.read_csv(f"{S}/table15_continuous.csv"), "Table 15: clearance (mm, S2-S8 non-collision), cycle time, path, jerk, effort, final error")
lat = pickle.load(open(f"{I}/lat.pkl", "rb"))
rows = []
for c, v in lat.items():
    for comp in ("mpc", "sac", "sup", "tot"):
        x = np.asarray(v[comp], float)
        if x.size:
            rows.append(dict(controller=c, component=comp, n=x.size, median_ms=np.median(x), p95_ms=np.percentile(x, 95),
                             p99_ms=np.percentile(x, 99), max_ms=x.max()))
T = pickle.load(open(f"{S}/main_timing.pkl", "rb"))
plan = np.concatenate([np.asarray(t["plan_ms"]) for t in T if t["controller"] == "M2"])
rows.append(dict(controller="M2", component="RRT* plan", n=plan.size, median_ms=np.median(plan), p95_ms=np.percentile(plan, 95),
                 p99_ms=np.percentile(plan, 99), max_ms=plan.max()))
sheets["S_T16_timing"] = (pd.DataFrame(rows), "Table 16 upper block / Fig. 18a-b: computation per update (per plan for RRT*), ms")
sheets["S_ablation_trials"] = (pd.DataFrame(json.load(open(f"{S}/ablation_rows.json"))), "Ablation on S4-S6 (no risk term, no supervisor), per trial")
sheets["S_ablation_summary"] = (pd.read_csv(f"{S}/ablation_summary.csv"), "Table 16 middle block / Fig. 18c")
sheets["S_payload_trials"] = (pd.DataFrame(json.load(open(f"{S}/payload_rows.json"))), "Payload sweep 0.5-3.0 kg on S7-type scenes, per trial")
sheets["S_payload_summary"] = (pd.read_csv(f"{S}/payload_summary.csv"), "Table 16 lower block")
sheets["S_seed_trials"] = (pd.DataFrame(json.load(open(f"{S}/seed_rows.json"))), "SAC-only outcome of each training seed on the 240 test trials")
sheets["S_seed_summary"] = (pd.read_csv(f"{S}/seed_summary.csv"), "Fig. 18d: SAC-only success/collision % per seed")
L = pickle.load(open(f"{S}/logged_S6.pkl", "rb"))
tr = []
for c, (r, rec) in L["logs"].items():
    for q in rec:
        tr.append(dict(controller=c, **{k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in q.items()}))
sheets["S_logged_S6_traces"] = (pd.DataFrame(tr), "Fig. 16a: TCP traces of the five controllers in S6 trial 0 (m, m/s, m/s^2)")
sheets["S_logged_S6_obstacles"] = (pd.DataFrame([dict(obstacle=i + 1, x0_m=o["p0"][0], y0_m=o["p0"][1], vx_mps=o["v"][0], vy_mps=o["v"][1], radius_m=o["r"])
                                                 for i, o in enumerate(L["scene"]["obs"])]), "Obstacles of the logged S6 scene")

# ---------------- SAC training ----------------
tl = []
for s in range(5):
    J = json.load(open(D("models", "sac", f"trainlog_seed{s}.json")))
    for row in J["log"]:
        tl.append(dict(row, best_step=J["best_step"], best_val_success=J["best_val_success"]))
sheets["SAC_training_logs"] = (pd.DataFrame(tl), "Fig. 14: training return, validation success/collision, alpha, entropy every 2000 steps, five seeds")

# ---------------- README sheet ----------------
readme = pd.DataFrame([dict(sheet=k, rows=len(v[0]), columns=len(v[0].columns), description=v[1]) for k, v in sheets.items()])
intro = pd.DataFrame({"sheet": ["", "", "", "", ""], "rows": ["", "", "", "", ""], "columns": ["", "", "", "", ""], "description": [
    "SAC-XMPC planar workcell simulation - complete data pack (all values are numerical simulation outputs, not ROBOGUIDE or robot measurements).",
    "Prefixes: MS_ = manuscript tables as published; B_ = constraint-layer benchmark (Section 5.1); S_ = matched-trial study (Sections 5.2-5.4); SAC_ = training logs.",
    "Controllers: M1 taught path, M2 RRT* + smoothing, M3 MPC-only, M4 SAC-only, M5 SAC-X-MPC + supervisor. Scenarios S1-S8 as in Table 8.",
    "Units unless stated: distance m (columns ending _mm are mm), time s, computation ms. status in {success, collision, timeout}.",
    "Source files: data/ and models/sac/ in the repository; regenerate with python scripts/build_datapack_xlsx.py"]})
sheets = {"README": (pd.concat([intro, readme], ignore_index=True), "")} | sheets

with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    for name, (df, desc) in sheets.items():
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].apply(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
        df.to_excel(xw, sheet_name=name[:31], index=False)
        ws = xw.sheets[name[:31]]
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="1F4E79")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "A2"
        for i, col in enumerate(df.columns, 1):
            w = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
            ws.column_dimensions[get_column_letter(i)].width = min(max(w, 8), 60 if name in ("README",) or name.startswith("MS_") else 28)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"
print("wrote", OUT, len(sheets), "sheets")
