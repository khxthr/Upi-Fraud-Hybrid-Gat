"""E7 comparison: same-device repeat variability and cross-device (CPU vs MPS) differences from stored test probabilities.
Usage: python e7_compare.py CPU_PROBS_DIR MPS_PROBS_DIR OUT_CSV   (dirs contain <id>.npz written by a8_harness.py)
Pairs: cpu 'e7_ref' vs cpu 'e7_repeat' (same-device nondeterminism); cpu 'e7_ref' vs cpu 'e7_thr1' (thread count); cpu 'e7_ref' vs cpu 'e7_fp64' (precision);
       cpu 'e7_ref' vs mps 'e7_mps_ref' (cross-device); mps ref vs mps repeat (same-device MPS)."""
import sys, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score
cpu, mps, out = sys.argv[1:4]; rows = []
def load(d, i):
    p = os.path.join(d, i + ".npz"); return np.load(p) if os.path.exists(p) else None
for s in [42, 123, 456, 789, 999]:
    for tag, (da, ia), (db, ib) in [("cpu repeat", (cpu, f"e7_ref_s{s}"), (cpu, f"e7_repeat_s{s}")), ("cpu threads 2 vs 1", (cpu, f"e7_ref_s{s}"), (cpu, f"e7_thr1_s{s}")),
                                    ("cpu fp32 vs fp64", (cpu, f"e7_ref_s{s}"), (cpu, f"e7_fp64_s{s}")), ("mps repeat", (mps, f"e7_mps_ref_s{s}"), (mps, f"e7_mps_repeat_s{s}")),
                                    ("cpu vs mps", (cpu, f"e7_ref_s{s}"), (mps, f"e7_mps_ref_s{s}"))]:
        a, b = load(da, ia), load(db, ib)
        if a is None or b is None: continue
        pa, pb, y = a["test_probs"], b["test_probs"], a["y"]; ta, tb = float(a["tau"]), float(b["tau"])
        fa, fb = f1_score(y, (pa >= ta).astype(int)), f1_score(y, (pb >= tb).astype(int))
        rows.append(dict(comparison=tag, seed=s, max_abs_dp=float(np.abs(pa - pb).max()), mean_abs_dp=float(np.abs(pa - pb).mean()), tau_a=ta, tau_b=tb,
                         decision_flips_at_own_tau=int(((pa >= ta) != (pb >= tb)).sum()), f1_a=fa, f1_b=fb, f1_diff=fb - fa,
                         loss_curve_len_a=len(a["loss"]), loss_curve_len_b=len(b["loss"]), val_prob_max_abs_dp=float(np.abs(a["val_probs"] - b["val_probs"]).max())))
df = pd.DataFrame(rows); df.to_csv(out, index=False); pd.set_option("display.width", 250); print(df.round(5).to_string())
