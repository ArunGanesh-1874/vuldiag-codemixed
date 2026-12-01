import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
OUT = "/workspace/vuldiag"; A = f"{OUT}/results/analysis"
pd.set_option("display.width", 220)
F = pd.read_csv(f"{A}/vrs_features.csv")
FEATS = ["margin", "entropy", "fert", "whole", "log_len", "cmi", "eng_share"]
TOKF = ["fert", "whole", "log_len", "cmi", "eng_share"]

print("=== 1. Logistic with cluster-robust SE (clusters = model x task); standardized ORs ===")
print("corr(margin, entropy) =", round(F.margin.corr(F.entropy), 3))
Z = F.copy()
for c in FEATS: Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
grp = pd.factorize(Z.model + "|" + Z.task)[0]
for yv in ["y_rn", "y_any"]:
    for name, feats in [("full", FEATS), ("no_entropy", [f for f in FEATS if f != "entropy"])]:
        f = smf.logit(f"{yv} ~ " + " + ".join(feats) + " + C(model) + C(lang_pair)", data=Z).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": grp})
        t = f.summary2().tables[1].loc[feats]
        print(f"\n[{yv} | {name}] pseudo R2={f.prsquared:.3f}")
        print(pd.DataFrame({"OR": np.exp(t["Coef."]), "low": np.exp(t["[0.025"]), "high": np.exp(t["0.975]"]),
                            "p": t["P>|z|"]}).round(4).to_string())

def clf(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
def tr_auc(tr, te, feats, y): return roc_auc_score(te[y], clf().fit(tr[feats], tr[y]).predict_proba(te[feats])[:, 1])

print("\n=== 2. Language-normalized VRS (tokenization/code-mixing features z-scored within language pair) ===")
N = F.copy()
for c in TOKF: N[c] = N.groupby("lang_pair")[c].transform(lambda s: (s - s.mean()) / s.std())
for y in ["y_rn", "y_any"]:
    h, t = (F[F.lang_pair == "hinglish"], F[F.lang_pair == "tamil"]); hn, tn = (N[N.lang_pair == "hinglish"], N[N.lang_pair == "tamil"])
    print(f"  [{y}] H->T: VRS={tr_auc(h,t,FEATS,y):.3f} VRS_norm={tr_auc(hn,tn,FEATS,y):.3f} margin={tr_auc(h,t,['margin'],y):.3f} | "
          f"T->H: VRS={tr_auc(t,h,FEATS,y):.3f} VRS_norm={tr_auc(tn,hn,FEATS,y):.3f} margin={tr_auc(t,h,['margin'],y):.3f}")
for y in ["y_rn", "y_any"]:
    print(f"  [{y}] leave-one-model-out VRS_norm: " + " | ".join(
        f"{m}={tr_auc(N[N.model!=m], N[N.model==m], FEATS, y):.3f}" for m in ["mbert", "muril", "xlmr"]))

print("\n=== 3. Practical value, VRS vs margin-only (5-fold CV, pooled; top/bottom 20%) ===")
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for y in ["y_rn", "y_any"]:
    for name, feats, D in [("VRS", FEATS, F), ("VRS_norm", FEATS, N), ("margin_only", ["margin"], F)]:
        p = cross_val_predict(clf(), D[feats], D[y], cv=cv, method="predict_proba")[:, 1]
        top, bot = p >= np.quantile(p, .8), p <= np.quantile(p, .2)
        print(f"  [{y}] {name:11s} AUC={roc_auc_score(D[y], p):.3f} top20 rate={D[y][top].mean():.3f} "
              f"lift x{D[y][top].mean()/D[y].mean():.2f} bottom20 rate={D[y][bot].mean():.3f} captured={D[y][top].sum()/D[y].sum()*100:.1f}%")

print("\n=== 4. Clean H3 test on rn_rand (number of edits fixed in advance) ===")
AS = pd.read_csv(f"{A}/attribution_shift.csv")
R = AS[(AS.method == "occ") & (AS.attack == "rn_rand")].dropna(subset=["spill", "rank_shift"]).copy()
R["log_n"] = np.log(R.n); R["excess"] = R.spill - R.unch_share
for c in ["spill", "excess", "rank_shift", "log_n"]: R[c + "_z"] = (R[c] - R[c].mean()) / R[c].std()
print(f"n={len(R)}, success rate={R.success.mean():.3f}")
for form in ["success ~ spill_z + rank_shift_z + log_n_z", "success ~ excess_z + rank_shift_z + log_n_z"]:
    f = smf.logit(form + " + C(model) + C(task)", data=R).fit(disp=0)
    k = [v for v in f.params.index if v.endswith("_z")]
    t = f.summary2().tables[1].loc[k]
    print(f"\n{form}")
    print(pd.DataFrame({"OR": np.exp(t["Coef."]), "low": np.exp(t["[0.025"]), "high": np.exp(t["0.975]"]), "p": t["P>|z|"]}).round(4).to_string())
