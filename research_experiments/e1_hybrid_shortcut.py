"""E1: hybrid GAT retraining with the receiver_account_age shortcut removed / decoupled.

Faithful re-use of the A1 recipe (run_exp_a1_master.py): lr 1e-3, wd 1e-5, <=15 epochs, patience 5 on
validation PR-AUC, BCE with training pos_weight, 5 causal training chunks, validation-optimal raw
threshold in [0.05, 0.95]. Only the tabular feature configuration changes.

Configs: full | no_raa | no_raa_rth | shuffled_raa_train
Counterfactual test sets (applied to the 'full' and 'shuffled' models; no-ops for models without the feature):
  cf_resample_fraud : receiver_account_age of test FRAUD rows redrawn from genuine TRAIN rows
  cf_zero_genuine   : receiver_account_age of test GENUINE rows set to 0 (fraud signature)
Usage: python e1_hybrid_shortcut.py OUTDIR [device] [seeds comma list] [configs comma list]
"""
import sys, json, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, roc_auc_score, average_precision_score, confusion_matrix,
                             recall_score, precision_score)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.gat_model import HybridGATModel
from src.models.model_utils import set_seed, compute_class_weights, get_chronological_splits
from src.models.train import get_causal_edge_index_dict

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
device = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cpu")
SEEDS = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "42,123,456,789,2026").split(",")]
CONFIGS = (sys.argv[4] if len(sys.argv) > 4 else "full,no_raa,no_raa_rth,shuffled_raa_train").split(",")

frozen = json.load(open(ROOT / "results/frozen_feature_set_43.json"))["features"]
payload = torch.load(ROOT / "results/leakage_corrected_pipeline/data/graph_data_corrected.pt",
                     weights_only=False, map_location="cpu")
names = payload["feature_names"]
idx43 = [names.index(f) for f in frozen]
N = payload["transaction_features"].shape[0]
tr, va, te = get_chronological_splits(N, 0.70, 0.15)
y = payload["transaction_labels"].float().numpy()
X43 = payload["transaction_features"][:, idx43].numpy().astype(np.float64)
dyn_keys = ["user_graph_degree", "merchant_graph_in_degree", "device_graph_degree", "location_graph_degree",
            "shared_device_user_count", "merchant_connected_users_count", "location_connected_users_count",
            "user_connected_merchants_count", "user_connected_devices_count", "user_connected_locations_count",
            "user_merchant_past_transacted_count", "user_device_past_used_count", "user_location_past_visited_count",
            "user_recent_graph_activity_30m", "merchant_recent_graph_activity_30m",
            "device_recent_graph_activity_30m", "location_recent_graph_activity_30m"]
dyn = np.array([[float(r.get(k, 0.0)) for k in dyn_keys] for r in payload["dynamic_graph_features"]], dtype=np.float32)
sd = StandardScaler().fit(dyn[tr]); dyn_s = torch.tensor(sd.transform(dyn), dtype=torch.float32, device=device)
labels_t = torch.tensor(y, dtype=torch.float32, device=device)
E = {k: v.to(device) for k, v in payload["edge_index_dict"].items()}
u, d_, l_ = (E[("USER", "TRANSACTED_WITH", "MERCHANT")], E[("USER", "USED_DEVICE", "DEVICE")], E[("USER", "LOCATED_AT", "LOCATION")])
ent = torch.stack([u[0], u[1], d_[1], l_[1]], dim=1).to(device)
val_x = {k: v.to(device) for k, v in payload["val_x_dict"].items()}
test_x = {k: v.to(device) for k, v in payload["test_x_dict"].items()}
chunk_x = [{k: v.to(device) for k, v in c.items()} for c in payload["train_chunk_x_dicts"]]
val_e = get_causal_edge_index_dict(E, va[0]); test_e = get_causal_edge_index_dict(E, te[0])
n_chunks = 5; cs = len(tr) // n_chunks
chunks = []
for c in range(n_chunks):
    s, e = c * cs, ((c + 1) * cs if c < n_chunks - 1 else len(tr))
    chunks.append((tr[s:e], tr[s:e][0], chunk_x[c]))
node_dims = {nt: x.shape[1] for nt, x in val_x.items()}
RAA, RTH = frozen.index("receiver_account_age"), frozen.index("receiver_transaction_history")
pos_w = compute_class_weights(torch.tensor(y[tr])).to(device)


def metrics(yt, p, th):
    pr = (p >= th).astype(int); cm = confusion_matrix(yt, pr, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
    return dict(threshold=float(th), f1=float(f1_score(yt, pr, zero_division=0)), precision=float(precision_score(yt, pr, zero_division=0)),
                recall=float(recall_score(yt, pr, zero_division=0)), fpr=float(fp / max(fp + tn, 1)),
                roc_auc=float(roc_auc_score(yt, p)), pr_auc=float(average_precision_score(yt, p)),
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def best_th(yt, p):
    best, bt = -1, .5
    for th in np.arange(0.05, 0.96, 0.01):
        f = f1_score(yt, (p >= th).astype(int), zero_division=0)
        if f > best: best, bt = f, float(th)
    return round(bt, 2)


def make_features(cfg, seed):
    keep = list(range(43))
    Xc = X43.copy()
    if cfg == "no_raa": keep = [i for i in keep if i != RAA]
    if cfg == "no_raa_rth": keep = [i for i in keep if i not in (RAA, RTH)]
    if cfg == "shuffled_raa_train":
        rng = np.random.default_rng(seed + 7)
        Xc[tr, RAA] = Xc[tr, RAA][rng.permutation(len(tr))]
    return Xc, keep


rows = []; allp = {}
for cfg in CONFIGS:
    for seed in SEEDS:
        t0 = time.time()
        Xc, keep = make_features(cfg, seed)
        sc = StandardScaler().fit(Xc[tr][:, keep])
        def prep(Xm): return torch.tensor(sc.transform(Xm[:, keep]), dtype=torch.float32, device=device)
        tab = prep(Xc)
        set_seed(seed)
        model = HybridGATModel(node_input_dims=node_dims, txn_tabular_dim=len(keep), txn_dyn_graph_dim=17,
                               gat_hidden_dim=64, gat_heads=4, gat_layers=2, entity_agg_dim=64,
                               mlp_hidden_dims=[128, 64], dropout=0.25, leaky_relu_slope=0.2).to(device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        best, best_ep, pat, state = -1, 0, 0, None
        for ep in range(1, 16):
            model.train()
            for ci, cut, cx in chunks:
                opt.zero_grad()
                lo = model(x_dict=cx, edge_index_dict=get_causal_edge_index_dict(E, cut), txn_tabular_features=tab[ci],
                           txn_dynamic_graph_features=dyn_s[ci], entity_indices=ent[ci])
                crit(lo, labels_t[ci]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(x_dict=val_x, edge_index_dict=val_e, txn_tabular_features=tab[va],
                                         txn_dynamic_graph_features=dyn_s[va], entity_indices=ent[va])).cpu().numpy()
            vpr = average_precision_score(y[va], vp)
            if vpr > best: best, best_ep, pat = vpr, ep, 0; state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                pat += 1
                if pat >= 5: break
        model.load_state_dict(state); model.eval()
        def predict(tabm):
            with torch.no_grad():
                return torch.sigmoid(model(x_dict=test_x, edge_index_dict=test_e, txn_tabular_features=tabm[te],
                                           txn_dynamic_graph_features=dyn_s[te], entity_indices=ent[te])).cpu().numpy()
        with torch.no_grad():
            vp = torch.sigmoid(model(x_dict=val_x, edge_index_dict=val_e, txn_tabular_features=tab[va],
                                     txn_dynamic_graph_features=dyn_s[va], entity_indices=ent[va])).cpu().numpy()
        th = best_th(y[va], vp)
        p = predict(tab); yt = y[te]
        r = dict(config=cfg, seed=seed, best_epoch=best_ep, val_pr_auc=float(best), train_sec=time.time() - t0, device=str(device))
        for k, v in metrics(yt, p, th).items(): r["test_" + k] = v
        for k, v in metrics(yt, p, 0.5).items(): r["def_" + k] = v
        allp[f"{cfg}_{seed}"] = p
        # counterfactuals (only meaningful when the model has the feature)
        if RAA in keep:
            rng = np.random.default_rng(seed + 11)
            gen_train = X43[tr][y[tr] == 0, RAA]
            Xcf = Xc.copy(); fr = te[y[te] == 1]
            Xcf[fr, RAA] = rng.choice(gen_train, size=len(fr))
            p_cf = predict(prep(Xcf)); allp[f"{cfg}_{seed}_cf_resample"] = p_cf
            r["cf_resample_fraud_recall"] = float(((p_cf >= th) & (yt == 1)).sum() / (yt == 1).sum())
            r["cf_resample_auc"] = float(roc_auc_score(yt, p_cf)); r["cf_resample_f1"] = float(f1_score(yt, (p_cf >= th).astype(int)))
            Xz = Xc.copy(); gen = te[y[te] == 0]; Xz[gen, RAA] = 0.0
            p_z = predict(prep(Xz)); allp[f"{cfg}_{seed}_cf_zero"] = p_z
            r["cf_zero_genuine_fpr"] = float(((p_z >= th) & (yt == 0)).sum() / (yt == 0).sum())
            r["cf_zero_auc"] = float(roc_auc_score(yt, p_z)); r["cf_zero_f1"] = float(f1_score(yt, (p_z >= th).astype(int)))
        rows.append(r)
        print(cfg, seed, f"ep{best_ep} f1={r['test_f1']:.4f} auc={r['test_roc_auc']:.4f} ap={r['test_pr_auc']:.4f}",
              f"cfrec={r.get('cf_resample_fraud_recall', float('nan')):.3f} cffpr={r.get('cf_zero_genuine_fpr', float('nan')):.3f}",
              f"{r['train_sec']:.0f}s", flush=True)
        import pandas as pd
        pd.DataFrame(rows).to_csv(OUT / "e1_results.csv", index=False)
        np.savez_compressed(OUT / "e1_test_probs.npz", y=y[te], **allp)
