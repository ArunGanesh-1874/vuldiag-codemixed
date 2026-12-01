import os, re, json, pickle, warnings
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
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
def lang(w):
    mt = CORE.match(str(w))
    if not mt: return None
    c = mt.group(2).lower()
    return "eng" if (c in ENG and c not in INDIC_COMMON) else "indic"
def tok_for(m, task):
    new = f"{OUT}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}")
TOK = {(m, t): tok_for(m, t) for m in MODELS for t in TASKS}

print("=== PART 1: fertility by language (pieces per word | share kept whole) ===")
fr = []
for task in TASKS:
    words = [w for t in pd.read_csv(f"{OUT}/data/samples/{task}.csv").text.astype(str) for w in t.split()]
    tagged = [(w, lang(w)) for w in words]; tagged = [(CORE.match(w).group(2), l) for w, l in tagged if l]
    for m in MODELS:
        for L in ["indic", "eng"]:
            n = np.array([len(TOK[(m, task)].tokenize(w)) for w, l in tagged if l == L])
            fr.append(dict(model=m, task=task, lang=L, fert=n.mean(), whole=(n == 1).mean(), share=len(n) / len(tagged)))
FR = pd.DataFrame(fr); FR.to_csv(f"{A}/fertility_by_language.csv", index=False)
print(FR.pivot_table(index=["model", "lang"], columns="task", values="fert").round(3).to_string())
print("\nshare of words tagged Indic per task:", FR[(FR.model == "mbert") & (FR.lang == "indic")].set_index("task").share.round(3).to_dict())

print("\n=== PART 2: controlled-pair sensitivity by language (avg of FRAG+ and FRAG0 variants) ===")
cp = []
for task in TASKS:
    for m in MODELS:
        d = pd.read_csv(f"{OUT}/results/controlled_frag/{m}_{task}.csv", keep_default_na=False, na_values=[""])
        tk = TOK[(m, task)]
        for r in d.itertuples(index=False):
            L = lang(r.word); p0 = set(tk.tokenize(str(r.word)))
            for v, drop, flip in [(r.var_plus, r.drop_plus, r.flip_plus), (r.var_zero, r.drop_zero, r.flip_zero)]:
                pv = set(tk.tokenize(str(v)))
                cp.append(dict(model=m, task=task, lang=L, cluster=f"{m}|{task}|{r.row_id}", dprob=drop, flip=flip,
                               jl=1 - len(p0 & pv) / len(p0 | pv)))
CP = pd.DataFrame(cp)
rows = []
for m in MODELS:
    for L in ["indic", "eng"]:
        g = CP[(CP.model == m) & (CP.lang == L)]
        f = smf.ols("dprob ~ jl + C(task)", data=g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.cluster)[0]})
        rows.append(dict(model=m, lang=L, n=len(g), mean_drop=g.dprob.mean(), flip_rate=g.flip.mean(), mean_jl=g.jl.mean(),
                         slope_jl=f.params["jl"], slope_p=f.pvalues["jl"]))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\nInteraction test per model (is the identity-loss slope different for Indic vs English words?):")
for m in MODELS:
    g = CP[CP.model == m]
    f = smf.ols("dprob ~ jl * C(lang) + C(task)", data=g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.cluster)[0]})
    k = [c for c in f.params.index if c.startswith("jl:")][0]
    print(f"  {m:5s} {k}: b={f.params[k]:+.4f} p={f.pvalues[k]:.3g}")

print("\n=== PART 3: attack targeting (share of edited words that are Indic / share of Indic words in attacked sentences) ===")
tg = []
for task in TASKS:
    for m in MODELS:
        for a in ["rn", "dwb", "tf", "rn_rand"]:
            f = pd.read_csv(f"{OUT}/results/attacks/{a}/{m}_{task}.csv")
            f = f[f.status.isin(["success", "failed"])]
            ed, base = [], []
            for r in f.itertuples(index=False):
                base += [lang(w) for w in str(r.orig_text).split()]
                ed += [lang(o) for _, o, _ in json.loads(r.changes)]
            ed = [x for x in ed if x]; base = [x for x in base if x]
            if ed:
                tg.append(dict(model=m, task=task, attack=a, edited_indic=np.mean([x == "indic" for x in ed]),
                               base_indic=np.mean([x == "indic" for x in base])))
TG = pd.DataFrame(tg); TG["ratio"] = TG.edited_indic / TG.base_indic
print(TG.pivot_table(index=["model"], columns="attack", values="ratio").round(3).to_string())

print("\n=== PART 4: reliance — share of positive occlusion attribution on Indic words vs their word share (orig texts) ===")
rl = []
for task in TASKS:
    for m in MODELS:
        S = pd.read_csv(f"{OUT}/data/samples/{task}.csv").set_index("row_id")
        for l in open(f"{OUT}/results/ig/{m}_{task}.jsonl"):
            r = json.loads(l)
            if r["kind"] != "orig": continue
            ws = str(S.loc[r["row_id"], "text"]).split(); occ = np.clip(np.array(r["occ"]), 0, None)
            tags = [lang(w) for w in ws]
            if len(tags) != len(occ) or occ.sum() <= 0: continue
            ind = np.array([t == "indic" for t in tags]); valid = np.array([t is not None for t in tags])
            if valid.sum() == 0: continue
            rl.append(dict(model=m, task=task, attr_share=occ[ind].sum() / occ[valid].sum(), word_share=ind[valid].mean()))
RL = pd.DataFrame(rl); RL["reliance"] = RL.attr_share - RL.word_share
print(RL.groupby(["model", "task"])[["attr_share", "word_share", "reliance"]].mean().round(3).unstack("task").to_string())
for name, df in [("fertility_by_language", FR), ("targeting", TG), ("reliance", RL)]:
    df.to_csv(f"{A}/lang_{name}.csv", index=False)
