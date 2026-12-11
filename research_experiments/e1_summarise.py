"""Summarise E1 (hybrid GAT shortcut retraining). Usage: python e1_summarise.py E1_DIR OUT_DIR"""
import sys, numpy as np, pandas as pd
from scipy import stats
d = pd.read_csv(f"{sys.argv[1]}/e1_results.csv"); out = sys.argv[2]
import os; os.makedirs(out, exist_ok=True)
cols = ["test_f1", "test_pr_auc", "test_roc_auc", "test_recall", "test_fpr", "def_f1", "best_epoch", "cf_resample_fraud_recall", "cf_resample_f1", "cf_resample_auc",
        "cf_zero_genuine_fpr", "cf_zero_f1", "cf_zero_auc"]
rows = []
for cfg, g in d.groupby("config", sort=False):
    r = dict(config=cfg, n_seeds=len(g))
    for c in cols:
        if c in g and g[c].notna().any():
            v = g[c].dropna().values; r[c + "_mean"] = v.mean(); r[c + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            if len(v) > 1 and v.std(ddof=1) > 0:
                lo, hi = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v)); r[c + "_ci_lo"], r[c + "_ci_hi"] = lo, hi
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{out}/e1_summary.csv", index=False)
# paired comparisons with the full model (same seeds)
pr = []
base = d[d.config == "full"].set_index("seed")
for cfg in d.config.unique():
    if cfg == "full": continue
    o = d[d.config == cfg].set_index("seed")
    for m in ["test_f1", "test_pr_auc", "test_roc_auc", "test_recall", "test_fpr"]:
        diff = (o[m] - base[m]).loc[sorted(set(o.index) & set(base.index))].values
        p = stats.wilcoxon(diff, method="exact").pvalue if np.any(diff != 0) else 1.0
        ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff)) if diff.std(ddof=1) > 0 else (np.nan, np.nan)
        pr.append(dict(config=cfg, metric=m, mean_diff_vs_full=diff.mean(), t_ci_lo=ci[0], t_ci_hi=ci[1], wilcoxon_exact_p=p, n_pairs=len(diff), per_seed=";".join(f"{x:.4f}" for x in diff)))
pd.DataFrame(pr).to_csv(f"{out}/e1_paired_vs_full.csv", index=False)
# counterfactual paired: factual vs counterfactual within a model
cf = []
for cfg, g in d.groupby("config", sort=False):
    if "cf_resample_fraud_recall" in g and g.cf_resample_fraud_recall.notna().any():
        for fact, cfv, name in [("test_recall", "cf_resample_fraud_recall", "fraud recall: factual vs shortcut resampled from genuine"),
                                ("test_fpr", "cf_zero_genuine_fpr", "genuine FPR: factual vs shortcut set to 0")]:
            diff = (g[cfv] - g[fact]).values
            cf.append(dict(config=cfg, comparison=name, factual_mean=g[fact].mean(), counterfactual_mean=g[cfv].mean(), mean_diff=diff.mean(), per_seed=";".join(f"{x:.4f}" for x in diff)))
pd.DataFrame(cf).to_csv(f"{out}/e1_counterfactual.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(pd.DataFrame(rows)[["config", "n_seeds", "test_f1_mean", "test_f1_sd", "test_pr_auc_mean", "test_roc_auc_mean", "test_recall_mean", "test_fpr_mean", "cf_resample_fraud_recall_mean", "cf_zero_genuine_fpr_mean"]].round(4).to_string())
print(pd.DataFrame(pr).round(4).to_string()); print(pd.DataFrame(cf).round(4).to_string())
