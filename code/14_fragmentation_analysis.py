import os, json, re, warnings
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from transformers import AutoTokenizer

SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"
A = f"{OUT}/results/analysis"; os.makedirs(A, exist_ok=True)
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
ATTACKS = ["rn", "dwb", "tf", "rn_rand"]
pd.set_option("display.width", 200)

def tok_for(m, task):
    new = f"{OUT}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}")
def jloss(a, b):
    a, b = set(a), set(b); u = a | b
    return 1 - (len(a & b) / len(u) if u else 1.0)
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]
CORE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
def core(t):
    mt = CORE.match(t); return mt.group(2) if mt else t
z = lambda s: (s - s.mean()) / (s.std() + 1e-12)

TOK = {(m, t): tok_for(m, t) for m in MODELS for t in TASKS}

# ---------------- PART 1: fertility ----------------
print("\n=== PART 1: tokenizer fertility (mean subword pieces per word, sample sentences) ===")
fert = []
for task in TASKS:
    S = pd.read_csv(f"{OUT}/data/samples/{task}.csv")
    words = [w for t in S.text.astype(str) for w in t.split()]
    for m in MODELS:
        n = [len(TOK[(m, task)].tokenize(w)) for w in words]
        fert.append(dict(model=m, task=task, fertility=np.mean(n), single_piece_share=np.mean(np.array(n) == 1)))
F = pd.DataFrame(fert); F.to_csv(f"{A}/fertility.csv", index=False)
print(F.pivot(index="model", columns="task", values="fertility").round(3).to_string())
print("\nshare of words kept as ONE piece:")
print(F.pivot(index="model", columns="task", values="single_piece_share").round(3).to_string())

# ---------------- PART 2: controlled pairs ----------------
print("\n=== PART 2: controlled pairs (same word, FRAG+ vs FRAG0) ===")
cp = []
for task in TASKS:
    for m in MODELS:
        d = pd.read_csv(f"{OUT}/results/controlled_frag/{m}_{task}.csv", keep_default_na=False, na_values=[""]); tk = TOK[(m, task)]
        for r in d.itertuples(index=False):
            p0, pp, pz = tk.tokenize(str(r.word)), tk.tokenize(str(r.var_plus)), tk.tokenize(str(r.var_zero))
            cp.append(dict(model=m, task=task, cluster=f"{m}|{task}|{r.row_id}",
                           jl_plus=jloss(p0, pp), jl_zero=jloss(p0, pz),
                           d_drop=r.drop_plus - r.drop_zero, d_flip=r.flip_plus - r.flip_zero,
                           d_count=r.nsub_plus - r.nsub_zero, d_ed=r.ed_plus - r.ed_zero))
CP = pd.DataFrame(cp); CP["d_jl"] = CP.jl_plus - CP.jl_zero
CP.to_csv(f"{A}/controlled_pairs_features.csv", index=False)
print(f"pairs={len(CP)} | mean identity loss: FRAG+={CP.jl_plus.mean():.3f} FRAG0={CP.jl_zero.mean():.3f} | "
      f"corr(d_count, d_jl)={CP.d_count.corr(CP.d_jl):.3f}")
fit = smf.ols("d_drop ~ d_count + d_jl + d_ed + C(model):C(task)", data=CP).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(CP.cluster)[0]})
print("\nOLS: d_drop ~ d_count + d_jl + d_ed (+ model x task effects), cluster-robust SE")
print(fit.summary2().tables[1].loc[["d_count", "d_jl", "d_ed"], ["Coef.", "Std.Err.", "P>|z|", "[0.025", "0.975]"]].round(4).to_string())
print("\nSame model, separately per model:")
for m in MODELS:
    s = CP[CP.model == m]
    f2 = smf.ols("d_drop ~ d_count + d_jl + d_ed + C(task)", data=s).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(s.cluster)[0]})
    t = f2.summary2().tables[1]
    print(f"  {m:5s} n={len(s):5d} | count b={t.loc['d_count','Coef.']:+.4f} p={t.loc['d_count','P>|z|']:.3g} | "
          f"identity b={t.loc['d_jl','Coef.']:+.4f} p={t.loc['d_jl','P>|z|']:.3g} | "
          f"edit b={t.loc['d_ed','Coef.']:+.4f} p={t.loc['d_ed','P>|z|']:.3g}")

# ---------------- PART 3: per-example features + natural-noise logistic ----------------
print("\n=== PART 3: example features (all attacks) + logistic on random romanization noise ===")
ex = []
for task in TASKS:
    for m in MODELS:
        tk = TOK[(m, task)]
        CLEAN = pd.read_csv(f"{OUT}/results/clean/{m}_{task}.csv").set_index("row_id")
        for a in ATTACKS:
            f = pd.read_csv(f"{OUT}/results/attacks/{a}/{m}_{task}.csv")
            f = f[f.status.isin(["success", "failed"])]
            for r in f.itertuples(index=False):
                ow = str(r.orig_text).split(); aw = str(r.adv_text).split()
                ch = json.loads(r.changes) if isinstance(r.changes, str) else []
                jl = [jloss(tk.tokenize(core(o)), tk.tokenize(core(n))) for _, o, n in ch]
                dc = [len(tk.tokenize(core(n))) - len(tk.tokenize(core(o))) for _, o, n in ch]
                ed = [lev(core(o).lower(), core(n).lower()) for _, o, n in ch]
                po, pa = tk.tokenize(" ".join(ow)), tk.tokenize(" ".join(aw))
                ex.append(dict(model=m, task=task, attack=a, row_id=int(r.row_id), success=int(r.status == "success"),
                               n_words=len(ow), n_changed=len(ch), labse=r.labse,
                               fert_orig=len(po) / max(len(ow), 1), sent_drift=jloss(po, pa),
                               sum_jl=float(np.sum(jl)), mean_jl=float(np.mean(jl)) if jl else 0.0,
                               sum_dcount=float(np.sum(dc)), sum_ed=float(np.sum(ed)),
                               margin_true=CLEAN.loc[r.row_id, "margin_true"], entropy=CLEAN.loc[r.row_id, "entropy"]))
EX = pd.DataFrame(ex); EX.to_csv(f"{A}/example_features.csv", index=False)
print(f"example rows saved: {len(EX)}")

R = EX[(EX.attack == "rn_rand") & (EX.n_changed > 0)].copy()
for c in ["sum_jl", "sum_dcount", "sum_ed", "margin_true", "n_changed"]: R[c + "_z"] = z(R[c])
lg = smf.logit("success ~ sum_jl_z + sum_dcount_z + sum_ed_z + margin_true_z + C(model) + C(task)", data=R).fit(disp=0)
t = lg.summary2().tables[1].loc[["sum_jl_z", "sum_dcount_z", "sum_ed_z", "margin_true_z"]]
out = pd.DataFrame({"odds_ratio": np.exp(t["Coef."]), "OR_low": np.exp(t["[0.025"]), "OR_high": np.exp(t["0.975]"]),
                    "p": t["P>|z|"]}).round(4)
print(f"\nLogistic (rn_rand, n={len(R)}, success rate={R.success.mean():.3f}); predictors standardized (per 1 SD):")
print(out.to_string())
print(f"pseudo R2 = {lg.prsquared:.3f}")
