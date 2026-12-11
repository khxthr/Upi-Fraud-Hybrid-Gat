"""E14 + E12 (+ part of E11): analyses from the stored per-transaction predictions of EXP-A1/A2/A3/A5.

Inputs (read-only): claude_evidence_package/01_csv_experimental_results/{EXP_A1,EXP_A2,EXP_A3_ablation,EXP_A5_independent_benchmark}
Outputs: OUT/*.csv
  e14_primary_per_model_seed.csv   confusion matrix / F1 / FPR per (model, seed) at the stored validation-optimal threshold,
                                   plus reproduction check against the stored per-seed F1
  e14_primary_item_bootstrap.csv   item-level bootstrap CI (B=2000, multinomial weights) of seed-mean F1 and paired differences
  e14_a3_topology.csv              A3 true/shuffled/random graph (primary data), seed-level + item-level
  e12_a5_per_model_seed.csv        A5 confusion at default and val-opt thresholds, all 5 seeds, + reproduction check
  e12_a5_calibration_size.csv      calibration-size curves (threshold-only, Platt) on disjoint pool/eval splits, all seeds
"""
import sys, itertools, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
R = "/home/claude/work/ev/claude_evidence_package/01_csv_experimental_results/"
OUT = sys.argv[1]; import os; os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 123, 456, 789, 2026]
rng = np.random.default_rng(20261212)

def cm(y, p, t):
    pr = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return tn, fp, fn, tp, f1_score(y, pr, zero_division=0)

# ---------- primary dataset (A1, A2, A3) ----------
models = {}   # name -> (y, {seed: proba}, {seed: threshold}, {seed: stored_f1_opt})
a1p = pd.read_csv(R + "EXP_A1/PREDICTIONS.csv"); a1p = a1p[a1p.split == "test"]
a1m = pd.read_csv(R + "EXP_A1/METRICS_PER_SEED.csv"); a1m = a1m[a1m.seed.isin(["42", "123", "456", "789", "2026"]) | a1m.seed.isin(SEEDS)]
a1m["seed"] = a1m.seed.astype(int)
y = a1p.ground_truth.values.astype(int)
models["A1 Hybrid GAT"] = (y, {s: a1p[f"proba_seed_{s}"].values for s in SEEDS},
                           {s: float(a1m[a1m.seed == s].val_optimal_threshold_raw.iloc[0]) for s in SEEDS},
                           {s: float(a1m[a1m.seed == s].test_f1_opt.iloc[0]) for s in SEEDS})
for name, f, res in [("Logistic Regression", "logistic_regression", "LOGISTIC_REGRESSION_RESULTS"), ("Random Forest", "random_forest", "RANDOM_FOREST_RESULTS"),
                     ("XGBoost", "xgboost", "XGBOOST_RESULTS"), ("LightGBM", "lightgbm", "LIGHTGBM_RESULTS"), ("MLP", "mlp", "MLP_RESULTS")]:
    d = pd.read_csv(R + f"EXP_A2/PREDICTIONS/{f}_test_predictions.csv"); r = pd.read_csv(R + f"EXP_A2/{res}.csv"); r = r[pd.to_numeric(r.seed, errors="coerce").notna()]; r["seed"] = r.seed.astype(int)
    assert (d.ground_truth.values.astype(int) == y).all()
    models[name] = (y, {s: d[f"proba_seed_{s}"].values for s in SEEDS}, {s: float(r[r.seed == s].val_optimal_threshold.iloc[0]) for s in SEEDS},
                    {s: float(r[r.seed == s].test_f1_opt.iloc[0]) for s in SEEDS})
a3 = pd.read_csv(R + "EXP_A3_ablation/ABLATION_RESULTS_PER_SEED.csv")
a3map = {"A1": "a1_tabular_only", "A2": "a2_tabular_plus_dynamic", "A3": "a3_tabular_plus_static_graph", "A4": "a4_tabular_static_plus_dynamic",
         "A5": "a5_full_hybrid_gat", "A6": "a6_graph_only", "A7": "a7_degree_preserving_shuffled_graph", "A8": "a8_randomized_edge_control"}
for cid, f in a3map.items():
    d = pd.read_csv(R + f"EXP_A3_ablation/PREDICTIONS/{f}_test_predictions.csv"); r = a3[a3.config_id == cid]
    assert (d.ground_truth.values.astype(int) == y).all()
    models["A3:" + f] = (y, {s: d[f"proba_seed_{s}"].values for s in SEEDS}, {s: float(r[r.seed == s].val_optimal_threshold.iloc[0]) for s in SEEDS},
                         {s: float(r[r.seed == s].test_f1_opt.iloc[0]) for s in SEEDS})

rows = []
for name, (yy, P, T, F) in models.items():
    for s in SEEDS:
        tn, fp, fn, tp, f1 = cm(yy, P[s], T[s])
        rows.append(dict(model=name, seed=s, threshold=T[s], tn=tn, fp=fp, fn=fn, tp=tp, f1=f1, recall=tp / (tp + fn), precision=tp / max(tp + fp, 1),
                         fpr=fp / (fp + tn), roc_auc=roc_auc_score(yy, P[s]), pr_auc=average_precision_score(yy, P[s]), stored_f1_opt=F[s], abs_diff_vs_stored=abs(f1 - F[s])))
per = pd.DataFrame(rows); per.to_csv(f"{OUT}/e14_primary_per_model_seed.csv", index=False)
print("primary reproduction: max |F1 - stored| =", per.abs_diff_vs_stored.max(), " rows>1e-3:", (per.abs_diff_vs_stored > 1e-3).sum())

# item-level bootstrap on shared test rows: statistic = seed-mean F1
B = 2000; n = len(y)
W = rng.multinomial(n, np.ones(n) / n, size=B).astype(np.float64)   # B x n weights
def wf1(yv, pred, w):
    tp = (w * (yv == 1) * pred).sum(1); fp = (w * (yv == 0) * pred).sum(1); fn = (w * (yv == 1) * (1 - pred)).sum(1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
BF = {}
for name, (yy, P, T, F) in models.items():
    BF[name] = np.mean([wf1(yy, (P[s] >= T[s]).astype(int), W) for s in SEEDS], axis=0)
point = {name: per[per.model == name].f1.mean() for name in models}
out = []
for name in models:
    lo, hi = np.percentile(BF[name], [2.5, 97.5]); out.append(dict(kind="seed-mean F1", a=name, b="", point=point[name], lo=lo, hi=hi))
base = "A1 Hybrid GAT"
for name in models:
    if name == base: continue
    d = BF[base] - BF[name]; lo, hi = np.percentile(d, [2.5, 97.5]); out.append(dict(kind="paired diff (hybrid - other)", a=base, b=name, point=point[base] - point[name], lo=lo, hi=hi))
# McNemar exact on seed-42 predictions (hybrid vs others)
def mcnemar_exact(c1, c2):
    b = int(((c1 == 1) & (c2 == 0)).sum()); c = int(((c1 == 0) & (c2 == 1)).sum())
    return b, c, (1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue)
mrows = []
for name in models:
    if name == base: continue
    for s in SEEDS:
        c1 = ((models[base][1][s] >= models[base][2][s]) == (y == 1)).astype(int); c2 = ((models[name][1][s] >= models[name][2][s]) == (y == 1)).astype(int)
        b, c, p = mcnemar_exact(c1, c2); mrows.append(dict(a=base, b=name, seed=s, hybrid_only_correct=b, other_only_correct=c, p_exact=p))
pd.DataFrame(out).to_csv(f"{OUT}/e14_primary_item_bootstrap.csv", index=False)
mc = pd.DataFrame(mrows); mc.to_csv(f"{OUT}/e14_primary_mcnemar.csv", index=False)

# A3 topology: true (a5) vs shuffled (a7) vs random (a8); seed-level Wilcoxon exact + item bootstrap
trows = []
for ctrl in ["A3:a7_degree_preserving_shuffled_graph", "A3:a8_randomized_edge_control", "A3:a1_tabular_only"]:
    f_true = per[per.model == "A3:a5_full_hybrid_gat"].set_index("seed").f1; f_c = per[per.model == ctrl].set_index("seed").f1
    diff = (f_true - f_c).values
    w = stats.wilcoxon(diff, method="exact").pvalue if np.any(diff != 0) else 1.0
    d = BF["A3:a5_full_hybrid_gat"] - BF[ctrl]; lo, hi = np.percentile(d, [2.5, 97.5])
    tt = stats.ttest_1samp(diff, 0.0)
    ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff)) if diff.std(ddof=1) > 0 else (np.nan, np.nan)
    trows.append(dict(comparison=f"full hybrid vs {ctrl}", mean_diff=diff.mean(), seed_t_lo=ci[0], seed_t_hi=ci[1], seed_wilcoxon_exact_p=w,
                      item_boot_lo=lo, item_boot_hi=hi, per_seed_diff=";".join(f"{x:.4f}" for x in diff)))
pd.DataFrame(trows).to_csv(f"{OUT}/e14_a3_topology.csv", index=False)
print(pd.DataFrame(trows).to_string())

TH = np.linspace(0.01, 0.99, 99)
def best_thr(yv, pv):
    pr = pv[:, None] >= TH[None, :]; yb = yv[:, None] == 1
    tp = (pr & yb).sum(0); fp = (pr & ~yb).sum(0); fn = (~pr & yb).sum(0)
    f = 2 * tp / np.maximum(2 * tp + fp + fn, 1); return float(TH[int(np.argmax(f))])
def f1_fast(yv, pr):
    tp = ((pr == 1) & (yv == 1)).sum(); fp = ((pr == 1) & (yv == 0)).sum(); fn = ((pr == 0) & (yv == 1)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)
# ---------- A5 (independent stress benchmark): all 5 seeds ----------
mr = pd.read_csv(R + "EXP_A5_independent_benchmark/MODEL_RESULTS_PER_SEED.csv")
ids = ["A1_LogisticRegression", "A2_RandomForest", "A3_XGBoost", "A4_LightGBM", "A5_TabularMLP", "A6_TabularDynamicMLP", "A7_FeedforwardFusion", "A8_FullHybridGAT"]
a5 = {}; arows = []
for m in ids:
    for s in SEEDS:
        d = pd.read_csv(R + f"EXP_A5_independent_benchmark/PREDICTIONS/{m}_seed_{s}_predictions.csv"); a5[(m, s)] = d
        yy = d.true_label.values.astype(int); p = d.uncalibrated_prob.values
        st = mr[(mr.model_name == m) & (mr.seed == s)].iloc[0]
        tn, fp, fn, tp, f1d = cm(yy, p, 0.5); tno, fpo, fno, tpo, f1o = cm(yy, p, st.opt_val_threshold)
        arows.append(dict(model=m, seed=s, def_f1=f1d, def_tp=tp, def_fp=fp, def_fn=fn, def_tn=tn, def_recall=tp / (tp + fn), def_fpr=fp / (fp + tn),
                          opt_threshold=st.opt_val_threshold, opt_f1=f1o, opt_tp=tpo, opt_fp=fpo, opt_fn=fno, opt_tn=tno, roc_auc=roc_auc_score(yy, p), pr_auc=average_precision_score(yy, p),
                          stored_def_f1=st.def_f1, stored_opt_f1=st.opt_f1, stored_roc=st.def_roc_auc, d_def=abs(f1d - st.def_f1), d_opt=abs(f1o - st.opt_f1)))
A5 = pd.DataFrame(arows); A5.to_csv(f"{OUT}/e12_a5_per_model_seed.csv", index=False)
print("A5 reproduction max diff default F1:", A5.d_def.max(), " opt F1:", A5.d_opt.max())
ys = {m: a5[(m, 42)].true_label.values.astype(int) for m in ids}
print("A5 labels identical across models/seeds:", all((a5[(m, s)].true_label.values == ys[ids[0]]).all() for m in ids for s in SEEDS))

# calibration-size experiment: pool of n labelled target rows drawn from a random half (pool half), evaluation on the disjoint other half
sizes = [0, 25, 50, 100, 250, 500, 1000]; R_REP = 20
crow = []
for m in ids:
    for s in SEEDS:
        d = a5[(m, s)]; yy = d.true_label.values.astype(int); p = d.uncalibrated_prob.values
        thr0 = float(mr[(mr.model_name == m) & (mr.seed == s)].iloc[0].opt_val_threshold)
        for rep in range(R_REP):
            r_ = np.random.default_rng(1000 * rep + s); perm = r_.permutation(len(yy)); pool_all, ev = perm[:1500], perm[1500:]
            ye, pe = yy[ev], p[ev]
            for n_ in sizes:
                if n_ == 0:
                    t = thr0; q = pe; f_thr = f1_fast(ye, (pe >= t).astype(int))
                    crow.append(dict(model=m, seed=s, rep=rep, n=0, method="zero-shot (source val threshold)", f1=f_thr, recall=(((pe >= t) & (ye == 1)).sum() / (ye == 1).sum())))
                    continue
                pi = pool_all[:n_]; yp, pp = yy[pi], p[pi]
                if yp.sum() >= 2 and (yp == 0).sum() >= 2:
                    bt = best_thr(yp, pp)
                    crow.append(dict(model=m, seed=s, rep=rep, n=n_, method="threshold only", f1=f1_fast(ye, (pe >= bt).astype(int)),
                                     recall=(((pe >= bt) & (ye == 1)).sum() / (ye == 1).sum())))
                    lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
                    pl = LogisticRegression(C=1e6).fit(lg(pp).reshape(-1, 1), yp); qe = pl.predict_proba(lg(pe).reshape(-1, 1))[:, 1]
                    qp = pl.predict_proba(lg(pp).reshape(-1, 1))[:, 1]
                    bt = best_thr(yp, qp)
                    ece = lambda q_, y_: sum(abs(y_[(q_ >= lo) & (q_ < hi)].mean() - q_[(q_ >= lo) & (q_ < hi)].mean()) * ((q_ >= lo) & (q_ < hi)).sum() for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]) if ((q_ >= lo) & (q_ < hi)).sum() > 0) / len(y_)
                    crow.append(dict(model=m, seed=s, rep=rep, n=n_, method="Platt + threshold", f1=f1_fast(ye, (qe >= bt).astype(int)),
                                     recall=(((qe >= bt) & (ye == 1)).sum() / (ye == 1).sum()), ece=ece(qe, ye)))
                    if n_ == sizes[1]: pass
        # raw-score ECE for the zero-shot row
cs = pd.DataFrame(crow); cs.to_csv(f"{OUT}/e12_a5_calibration_size.csv", index=False)
g = cs.groupby(["model", "method", "n"]).agg(f1_mean=("f1", "mean")).reset_index()
print(g[g.model == "A8_FullHybridGAT"].to_string())
