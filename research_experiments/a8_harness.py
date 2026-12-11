"""EXP-A8 configurable harness for E3 (depth/heads/dim), E5 (ablations), E6 (many-seed topology),
E7 (controlled repeat / determinism), E9 (causal-graph evaluation).

The training recipe replicates train_gpu_neural_models.py (AdamW lr 3e-3 wd 1e-4, batch 1024, <=25 epochs,
patience 8 on validation F1@0.5, BCE pos_weight = neg/pos of train, threshold = argmax val F1 on
linspace(0.10,0.90,81)).  Differences from the archived campaigns (all deliberate and logged):
  * device-agnostic (no torch.mps.synchronize);
  * per-model seeding: torch.manual_seed(seed) / np.random.seed(seed) immediately before each model is
    built (the archived scripts seed once per seed and then train five models in sequence);
  * architecture generalised by n_layers / heads / embed_dim / agg / drop_rel / residual.  With the defaults
    (L=1,H=4,D=32,attn,no drop,residual) the parameter names and forward pass are identical to
    neural_architectures.HeteroGATModel (verified by `selftest`).
Usage:  python a8_harness.py selftest
        python a8_harness.py run SPEC.json OUT.csv   (SPEC.json = list of run specs)
"""
import os, sys, json, time, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, confusion_matrix

A8 = os.environ.get("A8_DIR", "/home/claude/work/p2/RESEARCH_EVIDENCE_SUPPLEMENT_FINAL/EXP_A8")
RAW = os.environ.get("A8_RAW", os.path.join(A8, "data/multiday_transactions_raw.csv"))
GRAPH = os.environ.get("A8_GRAPH", os.path.join(A8, "graph/graph_data.pt"))
REL = {"m2u": ("merchant", "transacted_by", "user"), "d2u": ("device", "used_by", "user"),
       "l2u": ("location", "visited_by", "user"), "u2m": ("user", "transacts", "merchant"),
       "u2d": ("user", "uses", "device"), "u2l": ("user", "locates", "location")}


class Layer(nn.Module):
    def __init__(self, in_dim, out_dim, heads, agg="attn"):
        super().__init__()
        self.h, self.out_dim, self.hd, self.agg = heads, out_dim, out_dim // heads, agg
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.randn(heads, 2 * self.hd))
        nn.init.xavier_uniform_(self.attn_vec.unsqueeze(0))

    def forward(self, src, dst, ei):
        s, d = ei[0], ei[1]
        hs = self.lin_src(src).view(-1, self.h, self.hd)
        if self.agg == "mean":
            es = hs[s]
            out = torch.zeros(dst.size(0), self.h, self.hd, device=dst.device, dtype=hs.dtype)
            out.scatter_add_(0, d.view(-1, 1, 1).expand(-1, self.h, self.hd), es)
            cnt = torch.zeros(dst.size(0), device=dst.device, dtype=hs.dtype).scatter_add_(0, d, torch.ones_like(d, dtype=hs.dtype))
            return (out / cnt.clamp(min=1).view(-1, 1, 1)).view(-1, self.out_dim)
        hd_ = self.lin_dst(dst).view(-1, self.h, self.hd)
        es, ed = hs[s], hd_[d]
        alpha = F.leaky_relu((torch.cat([es, ed], -1) * self.attn_vec).sum(-1), 0.2)
        ex = torch.exp(alpha - alpha.max(0, keepdim=True)[0])
        den = torch.zeros(dst.size(0), self.h, device=dst.device, dtype=hs.dtype)
        den.scatter_add_(0, d.unsqueeze(-1).expand(-1, self.h), ex)
        den = den + 1e-8
        w = es * (ex / den[d]).unsqueeze(-1)
        out = torch.zeros(dst.size(0), self.h, self.hd, device=dst.device, dtype=hs.dtype)
        out.scatter_add_(0, d.view(-1, 1, 1).expand(-1, self.h, self.hd), w)
        return out.view(-1, self.out_dim)


class Net(nn.Module):
    def __init__(self, in_features, nn_dict, D=32, H=4, L=1, agg="attn", drop_rel=(), residual=True, hidden=64):
        super().__init__()
        self.L, self.drop, self.res = L, set(drop_rel), residual
        self.user_emb = nn.Embedding(nn_dict["user"], D); self.merch_emb = nn.Embedding(nn_dict["merchant"], D)
        self.dev_emb = nn.Embedding(nn_dict["device"], D); self.loc_emb = nn.Embedding(nn_dict["location"], D)
        for n in ["m_to_u", "d_to_u", "l_to_u", "u_to_m", "u_to_d", "u_to_l"]:
            setattr(self, "gat_" + n, Layer(D, D, H, agg))
        td = in_features + 4 * D
        self.classifier = nn.Sequential(nn.Linear(td, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(hidden // 2, 1))
        self.extra = nn.ModuleList([nn.ModuleDict({n: Layer(D, D, H, agg) for n in
                                                   ["m_to_u", "d_to_u", "l_to_u", "u_to_m", "u_to_d", "u_to_l"]})
                                    for _ in range(L - 1)])

    def _step(self, layers, u, m, d, l, E):
        def msg(name, s, t):
            return None if name in self.drop else layers[name](s, t, E[REL[name]])
        mu = [x for x in (msg("m2u", m, u), msg("d2u", d, u), msg("l2u", l, u)) if x is not None]
        su = sum(mu) / 3.0 if mu else 0.0
        un = F.elu((u if self.res else 0.0) + su) if (mu or self.res) else F.elu(torch.zeros_like(u))
        def one(name, s, t):
            x = msg(name, s, t)
            base = t if self.res else 0.0
            return F.elu(base + x) if x is not None else (F.elu(base) if self.res else F.elu(torch.zeros_like(t)))
        return un, one("u2m", u, m), one("u2d", u, d), one("u2l", u, l)

    def forward(self, x, ent, E):
        u, m, d, l = self.user_emb.weight, self.merch_emb.weight, self.dev_emb.weight, self.loc_emb.weight
        first = {"m2u": self.gat_m_to_u, "d2u": self.gat_d_to_u, "l2u": self.gat_l_to_u,
                 "u2m": self.gat_u_to_m, "u2d": self.gat_u_to_d, "u2l": self.gat_u_to_l}
        u, m, d, l = self._step(first, u, m, d, l, E)
        for ml in self.extra:
            lay = {"m2u": ml["m_to_u"], "d2u": ml["d_to_u"], "l2u": ml["l_to_u"],
                   "u2m": ml["u_to_m"], "u2d": ml["u_to_d"], "u2l": ml["u_to_l"]}
            u, m, d, l = self._step(lay, u, m, d, l, E)
        z = torch.cat([x, u[ent[:, 0]], m[ent[:, 1]], d[ent[:, 2]], l[ent[:, 3]]], -1)
        return self.classifier(z).squeeze(-1)


class PygNet(nn.Module):
    """E4 baselines: standard heterogeneous GNN layers (PyG) in the same embedding-based framework as Net:
    ID embeddings (D) -> L message-passing layers -> classifier on [tabular, user, merchant, device, location] with the
    same classifier as Net.  kind='rgcn' : RGCNConv (6 relation types, mean aggregation, root weight) on the
    homogeneous union of the four node sets; kind='hgt' : HGTConv (heads H) on the heterogeneous dict."""
    def __init__(self, in_features, nn_dict, kind="rgcn", D=32, H=4, L=1, hidden=64):
        super().__init__()
        from torch_geometric.nn import RGCNConv, HGTConv
        self.kind, self.L = kind, L
        self.user_emb = nn.Embedding(nn_dict["user"], D); self.merch_emb = nn.Embedding(nn_dict["merchant"], D)
        self.dev_emb = nn.Embedding(nn_dict["device"], D); self.loc_emb = nn.Embedding(nn_dict["location"], D)
        self.sizes = [nn_dict["user"], nn_dict["merchant"], nn_dict["device"], nn_dict["location"]]
        self.off = np.cumsum([0] + self.sizes)
        types = ["user", "merchant", "device", "location"]; self.types = types
        self.rels = [REL[k] for k in ["m2u", "d2u", "l2u", "u2m", "u2d", "u2l"]]
        if kind == "rgcn":
            self.convs = nn.ModuleList([RGCNConv(D, D, num_relations=6) for _ in range(L)])
        else:
            meta = (types, self.rels)
            self.convs = nn.ModuleList([HGTConv(D, D, meta, heads=H) for _ in range(L)])
        td = in_features + 4 * D
        self.classifier = nn.Sequential(nn.Linear(td, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(hidden // 2, 1))
        self._cache = {}

    def _homog(self, E):
        key = id(next(iter(E.values())))
        if key in self._cache: return self._cache[key]
        eis, ets = [], []
        o = {"user": self.off[0], "merchant": self.off[1], "device": self.off[2], "location": self.off[3]}
        for i, r in enumerate(self.rels):
            e = E[r]; eis.append(torch.stack([e[0] + o[r[0]], e[1] + o[r[2]]])); ets.append(torch.full((e.shape[1],), i, dtype=torch.long, device=e.device))
        out = (torch.cat(eis, 1), torch.cat(ets)); self._cache = {key: out}; return out

    def forward(self, x, ent, E):
        hs = {"user": self.user_emb.weight, "merchant": self.merch_emb.weight, "device": self.dev_emb.weight, "location": self.loc_emb.weight}
        if self.kind == "rgcn":
            h = torch.cat([hs[t] for t in self.types]); ei, et = self._homog(E)
            for c in self.convs: h = F.elu(c(h, ei, et))
            hs = {t: h[self.off[i]:self.off[i + 1]] for i, t in enumerate(self.types)}
        else:
            for c in self.convs:
                out = c(hs, E); hs = {t: F.elu(out[t] + hs[t]) if out.get(t) is not None else hs[t] for t in self.types}
        z = torch.cat([x, hs["user"][ent[:, 0]], hs["merchant"][ent[:, 1]], hs["device"][ent[:, 2]], hs["location"][ent[:, 3]]], -1)
        return self.classifier(z).squeeze(-1)


import importlib.util as _iu
_sp = _iu.spec_from_file_location("na", "/home/claude/work/p3/RESEARCH_EVIDENCE_SUPPLEMENT_FINAL/EXP_A8/models/neural_architectures.py")
_na = _iu.module_from_spec(_sp); _sp.loader.exec_module(_na)


class _Wrap(nn.Module):
    """Give archived TabularMLP / FeedforwardFusion the (x, ent, E) forward signature."""
    def __init__(self, kind, in_features, nn_dict):
        super().__init__(); self.kind = kind
        self.m = _na.TabularMLP(in_features, 64) if kind == "mlp" else _na.FeedforwardFusion(in_features, nn_dict, 32, 64)
    def forward(self, x, ent, E):
        return self.m(x) if self.kind == "mlp" else self.m(x, ent)


_DATA = {}
def load():
    if _DATA: return _DATA
    p = torch.load(GRAPH, map_location="cpu", weights_only=False)
    df = pd.read_csv(RAW)
    X, y, ent = p["X_tabular"].numpy(), p["y_labels"].numpy().astype(int), p["entity_indices"]
    tc, vc, N = p["train_cutoff"], p["val_cutoff"], p["total_records"]
    sc = StandardScaler().fit(X[:tc])
    _DATA.update(X=sc.transform(X).astype(np.float32), y=y, ent=ent, nn=p["num_nodes_dict"], tc=tc, vc=vc, N=N,
                 edges={"true": p["true_edges"], "shuffled": p["shuffled_edges"], "random": p["random_edges"]},
                 day=p["day_indices"].numpy(), scen=df["fraud_scenario"].values)
    return _DATA


def best_tau(yv, pv):
    best, bt = -1, .5
    for t in np.linspace(0.10, 0.90, 81):
        f = f1_score(yv, (pv >= t).astype(int), zero_division=0)
        if f > best: best, bt = f, float(t)
    return bt


def run_one(spec, save_dir=None):
    dev = torch.device(spec.get("device", "cpu"))
    if "threads" in spec: torch.set_num_threads(spec["threads"])
    D = load(); seed = spec["seed"]
    dt = torch.float64 if spec.get("dtype") == "float64" else torch.float32
    tc, vc, N = D["tc"], D["vc"], D["N"]
    X = torch.tensor(D["X"], dtype=dt, device=dev); y = torch.tensor(D["y"], dtype=dt, device=dev)
    ent = D["ent"].to(dev)
    ed = D["edges"][spec.get("graph", "true")]
    def sl(n): return {k: v[:, :n].to(dev) for k, v in ed.items()}
    Etr, Eva, Ete = sl(tc), sl(vc), sl(N)
    ytr, yva, yte = D["y"][:tc], D["y"][tc:vc], D["y"][vc:]
    posw = (len(ytr) - ytr.sum()) / max(1, ytr.sum())
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    if spec.get("arch") in ("mlp", "ff"):
        model = _Wrap(spec["arch"], X.shape[1], D["nn"]).to(dev).to(dt)
    elif spec.get("arch") in ("rgcn", "hgt"):
        model = PygNet(X.shape[1], D["nn"], spec["arch"], spec.get("D", 32), spec.get("H", 4), spec.get("L", 1)).to(dev).to(dt)
    else:
        model = Net(X.shape[1], D["nn"], spec.get("D", 32), spec.get("H", 4), spec.get("L", 1), spec.get("agg", "attn"),
                    spec.get("drop_rel", ()), spec.get("residual", True)).to(dev).to(dt)
    init_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()[:16]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([posw], device=dev, dtype=dt))
    best, bstate, pat = -1, None, 0
    BS = 512 if spec.get('arch') in ('mlp', 'ff') else 1024; MAXEP = 30 if spec.get('arch') in ('mlp', 'ff') else 25
    ntr = tc; nb = int(np.ceil(ntr / BS)); hist = []
    for ep in range(MAXEP):
        model.train(); perm = torch.randperm(ntr, device=dev); el = 0.0
        for b in range(nb):
            idx = perm[b * BS:(b + 1) * BS]
            opt.zero_grad(); loss = crit(model(X[idx], ent[idx], Etr), y[idx]); loss.backward(); opt.step(); el += loss.item()
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(X[tc:vc], ent[tc:vc], Eva)).cpu().numpy()
        vf = f1_score(yva, (vp >= .5).astype(int), zero_division=0); hist.append((el / nb, vf))
        if vf > best: best, bstate, pat, bep = vf, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0, ep + 1
        else:
            pat += 1
            if pat >= 8: break
    train_sec = time.time() - t0
    model.load_state_dict(bstate); model.eval()
    def pred(Eg, lo=vc, hi=N):
        with torch.no_grad():
            return torch.sigmoid(model(X[lo:hi], ent[lo:hi], Eg)).cpu().numpy()
    vp = pred(Eva, tc, vc); tau = best_tau(yva, vp)
    tp_ = pred(Ete)
    def met(p, t=tau):
        pr = (p >= t).astype(int); tn, fp, fn, tpp = confusion_matrix(yte, pr, labels=[0, 1]).ravel()
        return dict(f1=f1_score(yte, pr, zero_division=0), pr_auc=average_precision_score(yte, p), roc_auc=roc_auc_score(yte, p),
                    precision=tpp / max(tpp + fp, 1), recall=tpp / max(tpp + fn, 1), tp=int(tpp), fp=int(fp), fn=int(fn), tn=int(tn))
    r = dict(spec_id=spec.get("id", ""), **{k: (str(v) if isinstance(v, (list, tuple, set)) else v) for k, v in spec.items() if k != "id"})
    r.update(best_epoch=bep, tau=tau, train_sec=train_sec, init_hash=init_hash, nparams=sum(p.numel() for p in model.parameters()),
             threads=torch.get_num_threads(), torch=torch.__version__)
    for k, v in met(tp_).items(): r["test_" + k] = v
    mule = (D["scen"][vc:] == "coordinated_mule_ring"); r["mule_recall"] = float(((tp_ >= tau) & mule).sum() / max(mule.sum(), 1))
    extra = {}
    if spec.get("causal_eval"):
        day = D["day"][vc:]; start = {d_: vc + int(np.argmax(day == d_)) for d_ in np.unique(day)}
        pc = np.zeros(N - vc)
        for d_, s_ in start.items():
            m_ = (day == d_); idxs = np.where(m_)[0] + vc
            Eg = {k: v[:, :s_].to(dev) for k, v in ed.items()}
            with torch.no_grad():
                pc[m_] = torch.sigmoid(model(X[idxs], ent[idxs], Eg)).cpu().numpy()
        pv = pred(Eva)  # graph truncated at validation cutoff (no test-period edges at all)
        for tag, p in (("causalday", pc), ("valgraph", pv)):
            for k, v in met(p).items(): r[f"{tag}_{k}"] = v
        extra.update(p_causalday=pc, p_valgraph=pv)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, f"{spec.get('id','run')}.npz"), val_probs=vp, test_probs=tp_, y=yte, tau=tau,
                            loss=np.array(hist), **extra)
    return r


def selftest():
    """Check Net(default) reproduces original HeteroGATModel parameter names, count and forward pass,
    and loads an archived checkpoint to give the archived predictions (on CPU)."""
    sys.path.insert(0, os.path.join(os.path.dirname(A8), "EXP_A8"))
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("na", "/home/claude/work/p3/RESEARCH_EVIDENCE_SUPPLEMENT_FINAL/EXP_A8/models/neural_architectures.py")
    na = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(na)
    D = load(); torch.manual_seed(1)
    a = na.HeteroGATModel(D["X"].shape[1], D["nn"]); torch.manual_seed(1)
    b = Net(D["X"].shape[1], D["nn"])
    assert list(a.state_dict().keys()) == list(b.state_dict().keys()), "param names differ"
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict()), "init differs"
    a.eval(); b.eval(); X = torch.tensor(D["X"][40000:41000]); e = D["ent"][40000:41000]
    Ee = {k: v[:, :60000] for k, v in D["edges"]["true"].items()}
    with torch.no_grad(): d = (a(X, e, Ee) - b(X, e, Ee)).abs().max().item()
    print("init identical; forward max|diff| =", d); assert d == 0.0
    ck = "/home/claude/work/p3/RESEARCH_EVIDENCE_SUPPLEMENT_FINAL/EXP_A8/models/checkpoints/HeteroGAT_TrueGraph_seed42_best.pt"
    sd = torch.load(ck, map_location="cpu", weights_only=False); sd = sd.get("model_state_dict", sd)
    b.load_state_dict(sd); b.eval(); Xt = torch.tensor(D["X"][40000:]); et = D["ent"][40000:]
    with torch.no_grad(): p = torch.sigmoid(b(Xt, et, Ee)).numpy()
    st = np.load("/home/claude/work/p3/RESEARCH_EVIDENCE_SUPPLEMENT_FINAL/EXP_A8/predictions/HeteroGAT_TrueGraph_seed42_preds.npz")
    print("archived keys", list(st.keys())); tp = st["test_probs"]
    print("checkpoint replay vs archived MPS test probs: max|diff| =", np.abs(p - tp).max())
    # option checks
    for kw in [dict(L=2), dict(H=1), dict(D=16, H=8), dict(agg="mean"), dict(drop_rel=("d2u", "u2d")), dict(residual=False)]:
        m = Net(D["X"].shape[1], D["nn"], **kw).eval()
        with torch.no_grad(): o = m(Xt[:500], et[:500], Ee)
        assert torch.isfinite(o).all(); print("ok", kw, o.shape)


if __name__ == "__main__":
    if sys.argv[1] == "selftest": selftest()
    elif sys.argv[1] == "run":
        specs = json.load(open(sys.argv[2])); out = sys.argv[3]
        done = set(pd.read_csv(out)["spec_id"]) if os.path.exists(out) else set()
        for s in specs:
            if s["id"] in done: continue
            r = run_one(s, save_dir=os.path.splitext(out)[0] + "_probs")
            pd.DataFrame([r]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(s["id"], f"f1={r['test_f1']:.4f} ap={r['test_pr_auc']:.4f} ep={r['best_epoch']} {r['train_sec']:.0f}s", flush=True)
