"""E8: tabular baselines on independent EXP-A8-style scenarios + rolling-origin retraining.
Usage: python e8_tabular.py OUT_CSV NAME=GRAPH_PT:RAW_CSV [NAME=...]
Models and hyperparameters are those of the archived A8 tree script (LR balanced, max_iter 500; LightGBM 100 trees, depth 6,
lr 0.08, scale_pos_weight = neg/pos); threshold = argmax validation F1 on linspace(0.10, 0.90, 81); five seeds (42,123,456,789,999)
for LightGBM (LR is deterministic).
Fixed split: train rows 0-29,999 (days 1-15), validation 30,000-39,999, test 40,000-59,999 (days 21-30).
Rolling origin: for k in (10,15,20,25): train on days <= k-3, validation days k-2..k, test days k+1..k+5."""
import sys, numpy as np, pandas as pd, torch, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
out = sys.argv[1]; rows = []
def tau_of(y, p):
    best, bt = -1, .5
    for t in np.linspace(.1, .9, 81):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best: best, bt = f, t
    return bt
def fit_pred(name, Xtr, ytr, Xva, yva, Xte, seed):
    pw = (len(ytr) - ytr.sum()) / max(1, ytr.sum())
    if name == "LR": m = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
    else: m = lgb.LGBMClassifier(n_estimators=100, max_depth=6, scale_pos_weight=pw, learning_rate=0.08, verbose=-1, random_state=seed, n_jobs=2)
    m.fit(Xtr, ytr); return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
for arg in sys.argv[2:]:
    name, paths = arg.split("="); gp, rp = paths.split(":")
    p = torch.load(gp, map_location="cpu", weights_only=False); raw = pd.read_csv(rp)
    X, y, day = p["X_tabular"].numpy(), p["y_labels"].numpy().astype(int), raw["day_index"].values
    for kind, splits in [("fixed", [(np.arange(0, 30000), np.arange(30000, 40000), np.arange(40000, 60000), 15)])] + \
            [("rolling", [(np.where(day <= k - 3)[0], np.where((day >= k - 2) & (day <= k))[0], np.where((day > k) & (day <= k + 5))[0], k)]) for k in (10, 15, 20, 25)]:
        for tr, va, te, k in splits:
            sc = StandardScaler().fit(X[tr]); Xtr, Xva, Xte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
            if y[te].sum() == 0 or y[tr].sum() < 5: continue
            for m in ("LR", "LightGBM"):
                for seed in ([42] if m == "LR" else [42, 123, 456, 789, 999]):
                    pv, pt = fit_pred(m, Xtr, y[tr], Xva, y[va], Xte, seed); t = tau_of(y[va], pv)
                    rows.append(dict(scenario=name, protocol=kind, origin_day=k, model=m, seed=seed, n_train=len(tr), n_test=len(te), test_frauds=int(y[te].sum()), tau=t,
                                     f1=f1_score(y[te], (pt >= t).astype(int), zero_division=0), pr_auc=average_precision_score(y[te], pt), roc_auc=roc_auc_score(y[te], pt)))
    print(name, "done", flush=True); pd.DataFrame(rows).to_csv(out, index=False)
