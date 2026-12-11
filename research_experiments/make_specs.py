"""Generate run-spec JSON files for results/a8_harness.py (E3, E4, E5, E6 pilot, E7)."""
import json, sys, os
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
S5 = [42, 123, 456, 789, 999]
def dump(name, specs): json.dump(specs, open(f"{OUT}/{name}.json", "w"), indent=1); print(name, len(specs))
dump("timing", [dict(id="timing_true_s0", seed=0, graph="true", device="cpu")])
# E6 pilot: seeds 0..9 (disjoint from the archived seeds), true vs shuffled, same per-model seeding for both graphs
dump("e6_pilot", [dict(id=f"e6_{g}_s{s}", seed=s, graph=g, device="cpu", causal_eval=(g == "true")) for s in range(10) for g in ("true", "shuffled")])
# E3: one-factor-at-a-time around the archived default (L=1,H=4,D=32), true graph, archived seeds
e3 = []
for (L, H, D) in [(1, 4, 32), (2, 4, 32), (3, 4, 32), (1, 1, 32), (1, 2, 32), (1, 8, 32), (1, 4, 16), (1, 4, 64)]:
    for s in S5: e3.append(dict(id=f"e3_L{L}_H{H}_D{D}_s{s}", seed=s, graph="true", L=L, H=H, D=D, device="cpu"))
dump("e3_sweep", e3)
# E5: ablations (true graph)
abl = {"full": {}, "no_m2u": dict(drop_rel=["m2u"]), "no_d2u": dict(drop_rel=["d2u"]), "no_l2u": dict(drop_rel=["l2u"]),
       "no_u2m": dict(drop_rel=["u2m"]), "no_u2d": dict(drop_rel=["u2d"]), "no_u2l": dict(drop_rel=["u2l"]),
       "no_device": dict(drop_rel=["d2u", "u2d"]), "no_merchant": dict(drop_rel=["m2u", "u2m"]), "no_location": dict(drop_rel=["l2u", "u2l"]),
       "no_residual": dict(residual=False), "mean_pool": dict(agg="mean"), "no_edges": dict(drop_rel=["m2u", "d2u", "l2u", "u2m", "u2d", "u2l"])}
e5 = [dict(id=f"e5_{k}_s{s}", seed=s, graph="true", device="cpu", **v) for k, v in abl.items() for s in S5]
dump("e5_ablation", e5)
# E4: standard heterogeneous GNN baselines (PyG), true and shuffled
e4 = [dict(id=f"e4_{a}_{g}_s{s}", seed=s, graph=g, arch=a, device="cpu") for a in ("rgcn", "hgt") for g in ("true", "shuffled") for s in S5]
dump("e4_pyg", e4)
# E7: controlled CPU repeat / threads / precision (true graph, archived seeds)
e7 = []
for s in S5:
    e7 += [dict(id=f"e7_ref_s{s}", seed=s, graph="true", device="cpu", threads=2),
           dict(id=f"e7_repeat_s{s}", seed=s, graph="true", device="cpu", threads=2),
           dict(id=f"e7_thr1_s{s}", seed=s, graph="true", device="cpu", threads=1),
           dict(id=f"e7_fp64_s{s}", seed=s, graph="true", device="cpu", threads=2, dtype="float64")]
dump("e7_cpu_controlled", e7)
