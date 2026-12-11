"""E9 (inference-time part): strictly causal graph evaluation of the ARCHIVED EXP-A8 MPS checkpoints.

For each archived HeteroGAT_{TrueGraph,ShuffledGraph} checkpoint (5 seeds) the test transactions (rows 40,000-59,999) are scored with
  transductive : all 60,000 edges (as in the archived campaign)
  causal-day   : for each test day the graph contains only edges of rows strictly before that day's first row
  val-graph    : only edges of rows < 40,000 (no test-period edges at all)
The weights are not retrained: this isolates the effect of the evaluation graph on fixed models.  The threshold is the archived
validation-optimal threshold stored in each checkpoint.
Usage: python e9_causal_graph_replay.py OUT_CSV
"""
import sys, os, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/claude/work/proj/results")
import a8_harness as H
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
from scipy import stats
CK = "/home/claude/work/p3/RESEARCH_EVIDENCE_SUPPLEMENT_FINAL/EXP_A8/models/checkpoints/"
D = H.load(); vc, N = D["vc"], D["N"]; yte = D["y"][vc:]; day = D["day"][vc:]; mule = D["scen"][vc:] == "coordinated_mule_ring"
X = torch.tensor(D["X"]); ent = D["ent"]
rows = []
for gname, ck in (("true", "HeteroGAT_TrueGraph"), ("shuffled", "HeteroGAT_ShuffledGraph")):
    ed = D["edges"][gname]
    for s in [42, 123, 456, 789, 999]:
        c = torch.load(f"{CK}{ck}_seed{s}_best.pt", map_location="cpu", weights_only=False)
        m = H.Net(X.shape[1], D["nn"]); m.load_state_dict(c["model_state_dict"]); m.eval(); tau = float(c["optimal_tau"])
        def score(E, lo, hi):
            with torch.no_grad(): return torch.sigmoid(m(X[lo:hi], ent[lo:hi], E)).numpy()
        p_trans = score({k: v[:, :N] for k, v in ed.items()}, vc, N)
        p_val = score({k: v[:, :vc] for k, v in ed.items()}, vc, N)
        p_day = np.zeros(N - vc)
        for d in np.unique(day):
            idx = np.where(day == d)[0] + vc; st = int(idx[0])
            p_day[idx - vc] = score({k: v[:, :st] for k, v in ed.items()}, int(idx[0]), int(idx[-1]) + 1)[idx - idx[0]] if False else \
                              torch.sigmoid(m(X[idx], ent[idx], {k: v[:, :st] for k, v in ed.items()})).detach().numpy()
        for tag, p in (("transductive", p_trans), ("causal_day", p_day), ("val_graph_only", p_val)):
            pr = (p >= tau).astype(int)
            rows.append(dict(graph=gname, seed=s, evaluation_graph=tag, tau=tau, f1=f1_score(yte, pr, zero_division=0), pr_auc=average_precision_score(yte, p),
                             roc_auc=roc_auc_score(yte, p), recall=(pr[yte == 1].sum() / (yte == 1).sum()), mule_recall=pr[mule].sum() / mule.sum(),
                             max_abs_dp_vs_transductive=float(np.abs(p - p_trans).max()), n_decision_changes=int(((p >= tau) != (p_trans >= tau)).sum())))
        print(gname, s, [round(r["f1"], 4) for r in rows[-3:]], flush=True)
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
# seed-level summary: causal - transductive
out = []
for g in ("true", "shuffled"):
    for tag in ("causal_day", "val_graph_only"):
        for met in ("f1", "pr_auc", "roc_auc"):
            a = df[(df.graph == g) & (df.evaluation_graph == "transductive")].sort_values("seed")[met].values
            b = df[(df.graph == g) & (df.evaluation_graph == tag)].sort_values("seed")[met].values
            d = b - a; ci = stats.t.interval(0.95, 4, loc=d.mean(), scale=stats.sem(d)) if d.std(ddof=1) > 0 else (np.nan, np.nan)
            out.append(dict(graph=g, evaluation_graph=tag, metric=met, transductive_mean=a.mean(), eval_mean=b.mean(), mean_diff=d.mean(), t_ci_lo=ci[0], t_ci_hi=ci[1],
                            wilcoxon_exact_p=(stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else 1.0)))
pd.DataFrame(out).to_csv(sys.argv[1].replace(".csv", "_summary.csv"), index=False)
print(pd.DataFrame(out).round(4).to_string())
