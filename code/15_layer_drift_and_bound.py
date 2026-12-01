import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

OUT = "/workspace/vuldiag"; A = f"{OUT}/results/analysis"; H = f"{OUT}/results/hidden"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]; ATTACKS = ["rn", "dwb", "tf", "rn_rand"]
pd.set_option("display.width", 220)
LIP = pd.read_csv(f"{OUT}/results/lipschitz.csv").set_index(["model", "task"])

def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))
def cosd(X, Y):
    return 1 - (X * Y).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(Y, axis=1) + 1e-12)

drift, bound = [], []
for task in TASKS:
    for m in MODELS:
        o = np.load(f"{H}/{m}_{task}_orig.npz")
        pos = {r: i for i, r in enumerate(o["row_id"])}
        Om, Oc = o["mean"].astype(np.float64), o["cls"].astype(np.float64)
        clean = pd.read_csv(f"{OUT}/results/clean/{m}_{task}.csv").set_index("row_id")
        Lp = LIP.loc[(m, task), "L_pairwise"]
        for a in ATTACKS:
            d = np.load(f"{H}/{m}_{task}_{a}.npz")
            idx = np.array([pos[r] for r in d["row_id"]]); succ = d["success"].astype(bool)
            Am, Ac = d["mean"].astype(np.float64), d["cls"].astype(np.float64)
            for l in range(Om.shape[1]):
                X, Y = Om[idx, l], Am[:, l]
                cd = cosd(X, Y)
                p = mannwhitneyu(cd[succ], cd[~succ], alternative="greater").pvalue if succ.sum() > 5 and (~succ).sum() > 5 else np.nan
                drift.append(dict(model=m, task=task, attack=a, layer=l, cka_drift=1 - cka(X, Y),
                                  cka_drift_cls=1 - cka(Oc[idx, l], Ac[:, l]),
                                  cos_succ=cd[succ].mean() if succ.any() else np.nan,
                                  cos_fail=cd[~succ].mean() if (~succ).any() else np.nan, mw_p=p))
            dh = np.linalg.norm(Oc[idx, -1] - Ac[:, -1], axis=1)
            mg = clean.loc[d["row_id"], "margin_true"].values
            for r, s, g, h in zip(d["row_id"], succ, mg, dh):
                bound.append(dict(model=m, task=task, attack=a, row_id=int(r), success=int(s),
                                  margin=g, dh=h, L=Lp, bound=Lp * h))
D = pd.DataFrame(drift); D.to_csv(f"{A}/layer_drift.csv", index=False)
B = pd.DataFrame(bound); B["ratio"] = B.margin / (B.bound + 1e-12); B.to_csv(f"{A}/margin_bound.csv", index=False)

print("=== PART A: representation drift (1 - linear CKA, mean-pooled), averaged over tasks; attacks rn/dwb/tf ===")
T = D[D.attack.isin(["rn", "dwb", "tf"])].groupby(["model", "layer"]).cka_drift.mean().unstack()
print(T[[0, 1, 2, 3, 4, 6, 8, 10, 12]].round(4).to_string())
print("\nSame for random noise (rn_rand):")
T2 = D[D.attack == "rn_rand"].groupby(["model", "layer"]).cka_drift.mean().unstack()
print(T2[[0, 1, 2, 3, 4, 6, 8, 10, 12]].round(4).to_string())

print("\nPer-example cosine drift, SUCCESS vs FAILED (mean over tasks, rn/dwb/tf), layers 0/3/6/9/12:")
for m in MODELS:
    s = D[(D.model == m) & D.attack.isin(["rn", "dwb", "tf"])].groupby("layer")[["cos_succ", "cos_fail"]].mean()
    print(f"  {m:5s} " + " | ".join(f"L{l}: {s.loc[l,'cos_succ']:.4f} vs {s.loc[l,'cos_fail']:.4f}" for l in [0, 3, 6, 9, 12]))

print("\nOnset layer = first layer where successful attacks drift more than failed (Mann-Whitney p<0.01):")
on = []
for (m, t, a), g in D.groupby(["model", "task", "attack"]):
    sig = g[(g.mw_p < 0.01)].layer
    on.append(dict(model=m, task=t, attack=a, onset=int(sig.min()) if len(sig) else np.nan))
ON = pd.DataFrame(on); ON.to_csv(f"{A}/onset_layer.csv", index=False)
print(ON.pivot_table(index=["model", "attack"], columns="task", values="onset").to_string())

print("\n=== PART B: margin-sensitivity bound  (flip possible only if margin <= L_pairwise * ||dh_CLS_last||) ===")
S = B[B.success == 1]
viol = S.margin > S.bound * 1.01
print(f"successful attacks checked: {len(S)} | violations (margin > 1.01*bound): {viol.sum()} ({viol.mean()*100:.2f}%)")
print("\nmedian tightness ratio margin/bound (successful flips; 1.0 = tight, small = loose):")
print(S.groupby("model").ratio.median().round(4).to_string())
print("\nAUC for predicting success (rn/dwb/tf) from bound/margin (higher = better):")
for m in MODELS:
    g = B[(B.model == m) & B.attack.isin(["rn", "dwb", "tf"])]
    print(f"  {m:5s}  bound/margin AUC={roc_auc_score(g.success, g.bound/np.maximum(g.margin,1e-6)):.3f}  "
          f"||dh|| AUC={roc_auc_score(g.success, g.dh):.3f}  -margin AUC={roc_auc_score(g.success, -g.margin):.3f}")
