import os, re, time
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon, binomtest
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
TOPK, SEED, BS = 3, 42, 64
D = f"{OUT}/results/controlled_frag"; os.makedirs(D, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# --- same romanization variant generator as 07_attacks.py ---
ABBR = {"hai": ["h", "he", "hain"], "nahi": ["nhi", "nai", "nahin"], "kya": ["kia", "kyaa"],
        "bahut": ["bhut", "bohot", "boht", "bahot"], "acha": ["achha", "accha", "acchha"],
        "achha": ["acha", "accha"], "accha": ["acha", "achha"], "yaar": ["yr", "yar", "yaaar"],
        "kuch": ["kch", "kuchh"], "mein": ["me", "mai", "main"], "main": ["mai", "me", "mein"],
        "please": ["plz", "pls"], "you": ["u", "yu"], "are": ["r"], "good": ["gud", "gd"],
        "very": ["vry"], "thanks": ["thnx", "thx"], "romba": ["rmba", "rombha"], "semma": ["sema", "semmaa"],
        "enna": ["ena", "yenna"], "illa": ["ila", "illai"], "nalla": ["nala", "nallaa"],
        "iruku": ["irukku", "iruk"], "irukku": ["iruku"], "pola": ["pol", "polae"], "da": ["daa"]}
SUBS = [("ee", "i"), ("i", "ee"), ("oo", "u"), ("u", "oo"), ("w", "v"), ("v", "w"), ("ph", "f"), ("f", "ph"),
        ("z", "j"), ("j", "z"), ("sh", "s"), ("ch", "chh"), ("chh", "ch"), ("th", "t"), ("dh", "d"),
        ("kh", "k"), ("q", "k"), ("zh", "l"), ("zh", "z"), ("ll", "l"), ("tt", "t"), ("nn", "n"),
        ("aa", "a"), ("a", "aa"), ("ai", "e"), ("ck", "k"), ("x", "ks")]
VOW = set("aeiou")
def rn_variants(word):
    w = word.lower(); out = set(ABBR.get(w, []))
    if len(w) >= 3:
        for a, b in SUBS:
            k = w.find(a)
            if k != -1: out.add(w[:k] + b + w[k+len(a):])
        for j in range(len(w)-1, -1, -1):
            if w[j] in VOW: out.add(w[:j+1] + w[j]*2 + w[j+1:]); break
        sk = w[0] + "".join(c for c in w[1:-1] if c not in VOW) + w[-1]
        if len(sk) >= 2: out.add(sk)
        if w[-1] in VOW and len(w) > 3: out.add(w[:-1])
        for j in range(1, len(w)-1):
            if w[j] not in VOW and w[j] != w[j-1] and w[j] != w[j+1]:
                out.add(w[:j] + w[j] + w[j:]); break
    out.discard(w); out = {v for v in out if v and v.isalpha()}
    if word[0].isupper(): out = {v.capitalize() for v in out}
    return sorted(out)

CORE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

def load_model(m, task):
    new = f"{OUT}/models/{m}_{task}"
    path = new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()

@torch.no_grad()
def run(texts):
    P, H = [], []
    for i in range(0, len(texts), BS):
        enc = TOK(texts[i:i+BS], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            o = MOD(**enc, output_hidden_states=True)
        mask = enc["attention_mask"][:, :, None].float()
        H.append(((o.hidden_states[-1].float() * mask).sum(1) / mask.sum(1)).cpu())
        P.append(torch.softmax(o.logits.float(), -1).cpu())
    return torch.cat(P).numpy(), torch.cat(H)

nsub = lambda w: len(TOK.tokenize(w))
cosd = lambda a, b: float(1 - torch.nn.functional.cosine_similarity(a[None], b[None]).item())

summary = []
for task in TASKS:
    S = pd.read_csv(f"{OUT}/data/samples/{task}.csv").set_index("row_id")
    for m in MODELS:
        fout = f"{D}/{m}_{task}.csv"
        if os.path.exists(fout): log("SKIP (done):", fout); continue
        t0 = time.time()
        TOK, MOD = load_model(m, task)
        C = pd.read_csv(f"{OUT}/results/clean/{m}_{task}.csv")
        rows = []
        for rid in C.loc[C.correct == 1, "row_id"]:
            toks = " ".join(str(S.loc[rid, "text"]).split()).split(); y = int(S.loc[rid, "y"])
            rng = np.random.default_rng(SEED + int(rid))
            cand = {}
            for i, t in enumerate(toks):
                mt = CORE.match(t)
                if not mt or (i > 0 and toks[i-1] in ("@", "#")): continue
                pre, core, suf = mt.groups()
                if len(core) < 3: continue
                n0 = nsub(core); plus, zero = [], []
                for v in rn_variants(core):
                    nv = nsub(v)
                    if nv > n0: plus.append(v)
                    elif nv == n0: zero.append(v)
                if plus and zero: cand[i] = (pre, core, suf, n0, plus, zero)
            if not cand: continue
            P0, H0 = run([" ".join(toks)])
            idx = list(cand)
            Pd, _ = run([" ".join(toks[:i] + toks[i+1:]) for i in idx])
            top = [idx[k] for k in np.argsort(-(P0[0, y] - Pd[:, y]))[:TOPK]]
            texts, meta = [], []
            for i in top:
                pre, core, suf, n0, plus, zero = cand[i]
                vp, vz = plus[rng.integers(len(plus))], zero[rng.integers(len(zero))]
                for v in (vp, vz):
                    texts.append(" ".join(toks[:i] + [pre + v + suf] + toks[i+1:]))
                meta.append((i, core, n0, vp, nsub(vp), lev(core.lower(), vp.lower()), vz, nsub(vz), lev(core.lower(), vz.lower())))
            P, H = run(texts)
            for k, (i, core, n0, vp, npl, edp, vz, nz, edz) in enumerate(meta):
                pp, pz = P[2*k], P[2*k+1]
                rows.append(dict(row_id=int(rid), pos=i, word=core, nsub_orig=n0,
                                 var_plus=vp, nsub_plus=npl, ed_plus=edp, var_zero=vz, nsub_zero=nz, ed_zero=edz,
                                 p_orig=float(P0[0, y]), p_plus=float(pp[y]), p_zero=float(pz[y]),
                                 drop_plus=float(P0[0, y] - pp[y]), drop_zero=float(P0[0, y] - pz[y]),
                                 flip_plus=int(pp.argmax() != y), flip_zero=int(pz.argmax() != y),
                                 drift_plus=cosd(H[2*k], H0[0]), drift_zero=cosd(H[2*k+1], H0[0])))
        df = pd.DataFrame(rows); df.to_csv(fout, index=False)
        def stats(d, tag):
            if len(d) < 10: return
            w = wilcoxon(d.drop_plus, d.drop_zero, alternative="greater")
            b, c = int(((d.flip_plus == 1) & (d.flip_zero == 0)).sum()), int(((d.flip_plus == 0) & (d.flip_zero == 1)).sum())
            mc = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c > 0 else float("nan")
            log(f"   [{tag}] pairs={len(d)} drop+={d.drop_plus.mean():.4f} drop0={d.drop_zero.mean():.4f} "
                f"flip+={d.flip_plus.mean():.3f} flip0={d.flip_zero.mean():.3f} drift+={d.drift_plus.mean():.4f} "
                f"drift0={d.drift_zero.mean():.4f} wilcoxon_p={w.pvalue:.2e} mcnemar_p={mc:.2e}")
            summary.append(dict(model=m, task=task, subset=tag, pairs=len(d), drop_plus=d.drop_plus.mean(),
                                drop_zero=d.drop_zero.mean(), flip_plus=d.flip_plus.mean(), flip_zero=d.flip_zero.mean(),
                                drift_plus=d.drift_plus.mean(), drift_zero=d.drift_zero.mean(),
                                wilcoxon_p=w.pvalue, mcnemar_p=mc))
        log(f"DONE {m:5s} {task:18s} time={(time.time()-t0)/60:.1f}min")
        stats(df, "all"); stats(df[df.ed_plus == df.ed_zero], "same_edit_dist")
        del MOD; torch.cuda.empty_cache()
if summary:
    pd.DataFrame(summary).to_csv(f"{D}/summary.csv", index=False, mode="a",
                                 header=not os.path.exists(f"{D}/summary.csv"))
log("ALL DONE")
