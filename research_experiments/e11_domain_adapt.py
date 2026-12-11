"""E11: domain-adaptation / robust-scaling study, primary (source) -> A5 stress (target).
Source: proj/data/processed/transaction_features.csv, chronological 70/15/15 (train 0..18474).
Target: UROP results/unseen_merchant_improvement/data/unseen_merchant_stress_transactions.csv (SHA a22118ba..., 20,000 rows),
        sorted by timestamp; first 70% = target-train (labels used only where stated), next 15% = target-val, last 15% = UNTOUCHED test.
Conditions (all evaluated on the same untouched target test):
 zero_shot            source model, source-val threshold
 thr_only_k           source model, threshold tuned on k labelled target-val rows
 target_standardise   label-free: features standardised with target-train statistics (no labels), source-val threshold
 coral                label-free CORAL alignment of source features to target-train covariance, source-val threshold
 coral_thr_k          CORAL + threshold on k target-val labels
 target_trained       model trained on target-train labels (reference upper bound)
 source_plus_target   source train + target-train labels
"""
import sys, json, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
import lightgbm as lgb
warnings.filterwarnings("ignore")
SRC="/home/claude/work/proj/data/processed/transaction_features.csv"
TGT="/mnt/user-data/uploads/UROP/upi-fraud-detection/results/unseen_merchant_improvement/data/unseen_merchant_stress_transactions.csv"
FEATS=json.load(open("/home/claude/work/proj/results/frozen_feature_set_43.json"))
FEATS=FEATS["features"] if isinstance(FEATS,dict) else FEATS
out=sys.argv[1]
s=pd.read_csv(SRC); t=pd.read_csv(TGT).sort_values("timestamp_seconds").reset_index(drop=True)
missing=[f for f in FEATS if f not in s.columns or f not in t.columns]; print("missing",missing)
FEATS=[f for f in FEATS if f in s.columns and f in t.columns]
ys=s["is_fraud"].values if "is_fraud" in s else s["label"].values
n=len(s); a,b=int(.7*n),int(.85*n)
Xs=s[FEATS].values.astype(float); Xs_tr,Xs_va=Xs[:a],Xs[a:b]; ys_tr,ys_va=ys[:a],ys[a:b]
Xt=t[FEATS].values.astype(float); yt=t["is_fraud"].values; m=len(t); c,d=int(.7*m),int(.85*m)
Xt_tr,Xt_va,Xt_te=Xt[:c],Xt[c:d],Xt[d:]; yt_tr,yt_va,yt_te=yt[:c],yt[c:d],yt[d:]
def bt(y,p):
    ths=np.linspace(.05,.95,91); f=[f1_score(y,p>=h) for h in ths]; return ths[int(np.argmax(f))]
def coral(Xsrc,Xtgt,eps=1.0):
    def msqrt(C,inv):
        w,v=np.linalg.eigh(C); w=np.clip(w,1e-8,None); return (v*(w**(-.5 if inv else .5)))@v.T
    Cs=np.cov(Xsrc,rowvar=False)+eps*np.eye(Xsrc.shape[1]); Ct=np.cov(Xtgt,rowvar=False)+eps*np.eye(Xsrc.shape[1])
    return (Xsrc-Xsrc.mean(0))@msqrt(Cs,True)@msqrt(Ct,False)+Xtgt.mean(0)
def fit(kind,X,y,seed):
    if kind=="lr":
        sc=StandardScaler().fit(X); mdl=LogisticRegression(C=1.0,class_weight="balanced",max_iter=2000,random_state=seed).fit(sc.transform(X),y); return lambda Z:mdl.predict_proba(sc.transform(Z))[:,1]
    mdl=lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=31,scale_pos_weight=(y==0).sum()/max(1,y.sum()),random_state=seed,verbose=-1,n_jobs=1).fit(X,y)
    return lambda Z:mdl.predict_proba(Z)[:,1]
import time; T0=time.time(); rows=[]
def rec(kind,seed,cond,k,p,th):
    print(round(time.time()-T0),kind,seed,cond,k,flush=True)
    rows.append(dict(model=kind,seed=seed,condition=cond,k=k,threshold=float(th),f1=f1_score(yt_te,p>=th),roc_auc=roc_auc_score(yt_te,p),pr_auc=average_precision_score(yt_te,p)))
rng0=np.random.RandomState(0)
for kind in ["lr","lgbm"]:
    for seed in [42,123,456,789,2026]:
        if kind=="lr" and seed!=42: seeds_ok=False
        f=fit(kind,Xs_tr,ys_tr,seed); th_s=bt(ys_va,f(Xs_va))
        rec(kind,seed,"zero_shot",0,f(Xt_te),th_s)
        for k in [100,300,1000,3000]:
            idx=np.random.RandomState(seed).permutation(len(Xt_va))[:k]
            rec(kind,seed,"thr_only",k,f(Xt_te),bt(yt_va[idx],f(Xt_va[idx])))
        # label-free: target standardisation (re-scale source & target features by their own stats)
        ms,ss=Xs_tr.mean(0),Xs_tr.std(0)+1e-9; mt,st=Xt_tr.mean(0),Xt_tr.std(0)+1e-9
        Zs=(Xs_tr-ms)/ss; f2=fit(kind,Zs,ys_tr,seed); T=lambda X:(X-mt)/st
        th2=bt(ys_va,f2((Xs_va-ms)/ss)); rec(kind,seed,"target_standardise",0,f2(T(Xt_te)),th2)
        # CORAL
        Xc=coral(Xs_tr,Xt_tr); f3=fit(kind,Xc,ys_tr,seed); th3=bt(ys_va,f3(coral(Xs_va,Xt_tr)) if False else f3(coral(Xs_va,Xt_tr)))
        rec(kind,seed,"coral",0,f3(Xt_te),th3)
        for k in [300,1000]:
            idx=np.random.RandomState(seed).permutation(len(Xt_va))[:k]
            rec(kind,seed,"coral_thr",k,f3(Xt_te),bt(yt_va[idx],f3(Xt_va[idx])))
        ft=fit(kind,Xt_tr,yt_tr,seed); rec(kind,seed,"target_trained",len(Xt_tr),ft(Xt_te),bt(yt_va,ft(Xt_va)))
        f4=fit(kind,np.vstack([Xs_tr,Xt_tr]),np.r_[ys_tr,yt_tr],seed); rec(kind,seed,"source_plus_target",len(Xt_tr),f4(Xt_te),bt(yt_va,f4(Xt_va)))
        print(kind,seed,"done",flush=True)
df=pd.DataFrame(rows); df.to_csv(out+"/e11_runs.csv",index=False)
g=df.groupby(["model","condition","k"]).agg(f1_mean=("f1","mean"),f1_sd=("f1","std"),roc=("roc_auc","mean"),pr=("pr_auc","mean"),n=("seed","count")).reset_index()
g.to_csv(out+"/e11_summary.csv",index=False); print(g.to_string())
print("target test n",len(yt_te),"frauds",int(yt_te.sum()),"| target-val n",len(yt_va))
