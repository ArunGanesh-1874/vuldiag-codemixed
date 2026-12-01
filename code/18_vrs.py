import os, re, json, pickle, warnings
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"; A = f"{OUT}/results/analysis"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
pd.set_option("display.width", 220)
ENG = set(pickle.load(open(f"{OUT}/embeddings/wordlist.pickle", "rb")))
INDIC_COMMON = set("""hai hain main mai me mein to na ho se ye yeh wo woh bhi aur nahi nhi ki ka ke ko ek koi kya kuch sab
hum tum aap ab jab tab par pe yaar bhai log din raat ji haan han bas abhi kab kaun kyu kyun accha acha bahut bohot
da di la va po ku dhan than illa enna nalla romba semma iruku irukku thala anna pola ah eh oh than than vera ellam""".split())
CORE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
def tok_for(m, task):
    new = f"{OUT}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}")

# ---------- build feature table ----------
rows = []
for task in TASKS:
    S = pd.read_csv(f"{OUT}/data/samples/{task}.csv").set_index("row_id")
    for m in MODELS:
        tk = tok_for(m, task)
        CL = pd.read_csv(f"{OUT}/results/clean/{m}_{task}.csv").set_index("row_id")
        st = {a: pd.read_csv(f"{OUT}/results/attacks/{a}/{m}_{task}.csv").set_index("row_id").status for a in ["rn", "dwb", "tf"]}
        for rid in CL.index[CL.correct == 1]:
            if st["rn"].get(rid) not in ("success", "failed"): continue
            words = str(S.loc[rid, "text"]).split()
            cores = [CORE.match(w).group(2) for w in words if CORE.match(w)]
            if not cores: continue
            tags = ["eng" if (c.lower() in ENG and c.lower() not in INDIC_COMMON) else "indic" for c in cores]
            ne, ni = tags.count("eng"), tags.count("indic")
            pcs = np.array([len(tk.tokenize(c)) for c in cores])
            rows.append(dict(model=m, task=task, lang_pair=task.split("_")[0], row_id=int(rid),
                             margin=CL.loc[rid, "margin_pred"], entropy=CL.loc[rid, "entropy"],
                             fert=pcs.mean(), whole=(pcs == 1).mean(), log_len=np.log(len(words)),
                             cmi=100 * (1 - max(ne, ni) / len(cores)), eng_share=ne / len(cores),
                             y_rn=int(st["rn"][rid] == "success"),
                             y_any=int(any(st[a].get(rid) == "success" for a in st))))
F = pd.DataFrame(rows); F.to_csv(f"{A}/vrs_features.csv", index=False)
FEATS = ["margin", "entropy", "fert", "whole", "log_len", "cmi", "eng_share"]
print(f"examples={len(F)} | rn success rate={F.y_rn.mean():.3f} | any-attack success rate={F.y_any.mean():.3f}")

# ---------- 1. GEE logistic (grouped by model x task) ----------
Z = F.copy()
for c in FEATS: Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
Z["grp"] = Z.model + "|" + Z.task
print("\n=== 1. GEE logistic, standardized odds ratios (groups = model x task, exchangeable) ===")
for yv in ["y_rn", "y_any"]:
    g = smf.gee(f"{yv} ~ " + " + ".join(FEATS) + " + C(model) + C(lang_pair)", groups="grp", data=Z,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    t = pd.DataFrame({"OR": np.exp(g.params), "low": np.exp(g.conf_int()[0]), "high": np.exp(g.conf_int()[1]), "p": g.pvalues})
    print(f"\n[{yv}]"); print(t.loc[FEATS].round(4).to_string())

# ---------- 2. predictive AUC ----------
def clf(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
def auc_cv(d, feats, y):
    if d[y].nunique() < 2 or d[y].sum() < 10: return np.nan
    p = cross_val_predict(clf(), d[feats], d[y], cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    return roc_auc_score(d[y], p)
def auc_transfer(tr, te, feats, y):
    return roc_auc_score(te[y], clf().fit(tr[feats], tr[y]).predict_proba(te[feats])[:, 1])

print("\n=== 2a. Within model x task, 5-fold CV AUC (mean over 12) ===")
res = []
for (m, t), d in F.groupby(["model", "task"]):
    for y in ["y_rn", "y_any"]:
        res.append(dict(model=m, task=t, y=y, VRS=auc_cv(d, FEATS, y), margin_only=auc_cv(d, ["margin"], y),
                        entropy_only=auc_cv(d, ["entropy"], y), no_margin=auc_cv(d, [f for f in FEATS if f not in ("margin", "entropy")], y)))
RES = pd.DataFrame(res); RES.to_csv(f"{A}/vrs_auc_within.csv", index=False)
print(RES.groupby("y")[["VRS", "margin_only", "entropy_only", "no_margin"]].mean().round(3).to_string())
print("\nper model (y_rn):"); print(RES[RES.y == "y_rn"].groupby("model")[["VRS", "margin_only", "no_margin"]].mean().round(3).to_string())

print("\n=== 2b. Cross-language transfer (all models pooled) ===")
for y in ["y_rn", "y_any"]:
    h, t = F[F.lang_pair == "hinglish"], F[F.lang_pair == "tamil"]
    print(f"  [{y}] Hinglish->Tamil VRS={auc_transfer(h, t, FEATS, y):.3f} margin={auc_transfer(h, t, ['margin'], y):.3f} | "
          f"Tamil->Hinglish VRS={auc_transfer(t, h, FEATS, y):.3f} margin={auc_transfer(t, h, ['margin'], y):.3f}")

print("\n=== 2c. Cross-model transfer (leave one model out) ===")
for y in ["y_rn", "y_any"]:
    print(f"  [{y}] " + " | ".join(f"test={m}: VRS={auc_transfer(F[F.model != m], F[F.model == m], FEATS, y):.3f} "
                                    f"margin={auc_transfer(F[F.model != m], F[F.model == m], ['margin'], y):.3f}" for m in MODELS))

print("\n=== 3. Practical value: success rate among top-20% highest VRS (5-fold CV scores, pooled) ===")
for y in ["y_rn", "y_any"]:
    p = cross_val_predict(clf(), F[FEATS], F[y], cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    top = p >= np.quantile(p, 0.8); bot = p <= np.quantile(p, 0.2)
    print(f"  [{y}] base rate={F[y].mean():.3f} | top-20% VRS rate={F[y][top].mean():.3f} (lift x{F[y][top].mean()/F[y].mean():.2f}) | "
          f"bottom-20% rate={F[y][bot].mean():.3f} | captures {F[y][top].sum()/F[y].sum()*100:.1f}% of all successes")

print("\n=== 4. H3 control: success ~ spill + rank_shift + n_changed + log n (occlusion, rn/dwb/tf, model FE) ===")
AS = pd.read_csv(f"{A}/attribution_shift.csv")
AS = AS[(AS.method == "occ") & AS.attack.isin(["rn", "dwb", "tf"])].dropna(subset=["spill", "rank_shift"])
AS["log_n"] = np.log(AS.n)
for c in ["spill", "rank_shift", "n_changed", "log_n"]: AS[c + "_z"] = (AS[c] - AS[c].mean()) / AS[c].std()
lg = smf.logit("success ~ spill_z + rank_shift_z + n_changed_z + log_n_z + C(model) + C(task) + C(attack)", data=AS).fit(disp=0)
t = lg.summary2().tables[1].loc[["spill_z", "rank_shift_z", "n_changed_z", "log_n_z"]]
print(pd.DataFrame({"OR": np.exp(t["Coef."]), "low": np.exp(t["[0.025"]), "high": np.exp(t["0.975]"]), "p": t["P>|z|"]}).round(4).to_string())
