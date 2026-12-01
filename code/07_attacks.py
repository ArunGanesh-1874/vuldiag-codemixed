import os, re, json, time, argparse, pickle
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"
E = f"{OUT}/embeddings"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
SEED, BUDGET, SIM_MIN, SYN_MIN, MAXLEN, BS = 42, 0.20, 0.80, 0.50, 128, 128

ap = argparse.ArgumentParser()
ap.add_argument("--attacks", nargs="+", default=["rn", "dwb", "tf", "rn_rand"])
ap.add_argument("--tasks", nargs="+", default=TASKS)
ap.add_argument("--models", nargs="+", default=MODELS)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUTDIR = f"{OUT}/results/attacks_test" if args.limit else f"{OUT}/results/attacks"

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------- synonym resources (TextFooler) ----------
W2I = pickle.load(open(f"{E}/wordlist.pickle", "rb")); I2W = {i: w for w, i in W2I.items()}
NN, NNS = np.load(f"{E}/nn.npy"), np.load(f"{E}/nn_sim.npy")
STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of
off on once only or other our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves""".split())

# ---------- romanization variants ----------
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

def dwb_variants(w, rng):
    L, out = len(w), set()
    for _ in range(2):
        p = rng.integers(0, L-1); out.add(w[:p] + w[p+1] + w[p] + w[p+2:])
        p = rng.integers(0, L);   out.add(w[:p] + w[p+1:])
        p = rng.integers(0, L+1); out.add(w[:p] + chr(rng.integers(97, 123)) + w[p:])
        p = rng.integers(0, L);   out.add(w[:p] + chr(rng.integers(97, 123)) + w[p+1:])
    out.discard(w); return sorted(out)

def tf_variants(word):
    w = word.lower()
    if w in STOP or w not in W2I: return []
    i = W2I[w]
    c = [I2W[j] for j, s in zip(NN[i][1:], NNS[i][1:]) if s >= SYN_MIN and j in I2W]
    if word[0].isupper(): c = [x.capitalize() for x in c]
    return c

def candidates(attack, core, rng):
    if attack in ("rn", "rn_rand"):
        return rn_variants(core) if (len(core) >= 3 or core.lower() in ABBR) else []
    if attack == "dwb": return dwb_variants(core, rng) if len(core) >= 3 else []
    if attack == "tf":  return tf_variants(core)

def eligible(attack, core):
    if attack == "dwb": return len(core) >= 3
    return len(candidates(attack, core, None)) > 0

CORE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
def split_core(tok):
    m = CORE.match(tok); return m.groups() if m else None

# ---------- model helpers ----------
def load_model(m, task):
    new = f"{OUT}/models/{m}_{task}"
    path = new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}"
    tok = AutoTokenizer.from_pretrained(path)
    mod = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
    return tok, mod

@torch.no_grad()
def probs(texts):
    out = []
    for i in range(0, len(texts), BS):
        enc = TOK(texts[i:i+BS], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(MOD(**enc).logits.float(), -1).cpu())
    return torch.cat(out).numpy()

def sims(oemb, texts):
    e = LABSE.encode(texts, convert_to_tensor=True, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return (e @ oemb).float().cpu().numpy()

J = lambda t: " ".join(t)

def attack_one(attack, text, y, rng):
    toks = text.split(); parts = [split_core(t) for t in toks]
    elig = [i for i, pc in enumerate(parts) if pc and not (i > 0 and toks[i-1] in ("@", "#")) and eligible(attack, pc[1])]
    res = dict(n_words=len(toks), n_eligible=len(elig), n_changed=0, changes="[]", adv_text=text,
               labse=1.0, queries=0, status="failed", adv_pred=y, p_true_adv=np.nan)
    if not elig: res["status"] = "no_eligible"; return res
    budget = max(1, int(round(BUDGET * len(toks))))
    base = probs([text])[0]; q = 1
    oemb = LABSE.encode(text, convert_to_tensor=True, normalize_embeddings=True)
    cur, changes = list(toks), []

    if attack == "rn_rand":
        for i in sorted(rng.choice(elig, size=min(budget, len(elig)), replace=False)):
            pre, core, suf = parts[i]; c = candidates(attack, core, rng)
            cur[i] = pre + c[rng.integers(len(c))] + suf; changes.append([int(i), toks[i], cur[i]])
        P = probs([J(cur)])[0]; q += 1
        res.update(adv_text=J(cur), n_changed=len(changes), changes=json.dumps(changes, ensure_ascii=False),
                   labse=float(sims(oemb, [J(cur)])[0]), queries=q, adv_pred=int(P.argmax()),
                   p_true_adv=float(P[y]), status="success" if P.argmax() != y else "failed")
        return res

    Pd = probs([J(toks[:i] + toks[i+1:]) for i in elig]); q += len(elig)
    order = [elig[k] for k in np.argsort(-(base[y] - Pd[:, y]), kind="stable")]
    cur_p = base
    for i in order:
        if len(changes) >= budget: break
        pre, core, suf = parts[i]
        cands = candidates(attack, core, rng)
        if not cands: continue
        texts = [J(cur[:i] + [pre + c + suf] + cur[i+1:]) for c in cands]
        P = probs(texts); q += len(texts)
        flips = np.where(P.argmax(1) != y)[0]
        if len(flips):
            s = sims(oemb, [texts[k] for k in flips]); ok = np.where(s >= SIM_MIN)[0]
            if len(ok):
                k = flips[ok[np.argmax(s[ok])]]
                cur[i] = pre + cands[k] + suf; changes.append([int(i), toks[i], cur[i]])
                res.update(adv_text=texts[k], n_changed=len(changes), changes=json.dumps(changes, ensure_ascii=False),
                           labse=float(s[ok].max()), queries=q, adv_pred=int(P[k].argmax()),
                           p_true_adv=float(P[k, y]), status="success")
                return res
        k = int(P[:, y].argmin())
        if P[k, y] < cur_p[y]:
            s = float(sims(oemb, [texts[k]])[0])
            if s >= SIM_MIN:
                cur[i] = pre + cands[k] + suf; cur_p = P[k]
                changes.append([int(i), toks[i], cur[i]]); res["labse"] = s
    res.update(adv_text=J(cur), n_changed=len(changes), changes=json.dumps(changes, ensure_ascii=False),
               queries=q, adv_pred=int(cur_p.argmax()), p_true_adv=float(cur_p[y]))
    return res

# ---------- main ----------
log("Loading LaBSE ...")
LABSE = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
log("LaBSE ready. Output folder:", OUTDIR)
for attack in args.attacks:
    for task in args.tasks:
        S = pd.read_csv(f"{OUT}/data/samples/{task}.csv")
        if args.limit: S = S.head(args.limit)
        for m in args.models:
            os.makedirs(f"{OUTDIR}/{attack}", exist_ok=True)
            fout = f"{OUTDIR}/{attack}/{m}_{task}.csv"
            if os.path.exists(fout) and not args.limit:
                log("SKIP (already done):", fout); continue
            TOK, MOD = load_model(m, task)
            C = pd.read_csv(f"{OUT}/results/clean/{m}_{task}.csv").set_index("row_id")
            out, t0, n = [], time.time(), len(S)
            for j, r in enumerate(S.itertuples(index=False)):
                row = dict(row_id=int(r.row_id), y=int(r.y), orig_text=J(str(r.text).split()))
                if int(C.loc[r.row_id, "correct"]) != 1:
                    row["status"] = "skipped_incorrect"
                else:
                    rng = np.random.default_rng(SEED + int(r.row_id))
                    row.update(attack_one(attack, row["orig_text"], int(r.y), rng))
                out.append(row)
                if (j + 1) % 50 == 0:
                    el = time.time() - t0
                    log(f"{attack} {m} {task}: {j+1}/{n} | {el/60:.1f} min | ETA {el/(j+1)*(n-j-1)/60:.1f} min")
            df = pd.DataFrame(out); df.to_csv(fout, index=False)
            att = df[df.status.isin(["success", "failed"])]
            sr = (att.status == "success").mean() if len(att) else float("nan")
            log(f"DONE {attack:7s} {m:5s} {task:18s} attacked={len(att):4d} success={sr:.3f} "
                f"changed={att.n_changed.mean():.2f} labse={att.labse.mean():.3f} "
                f"queries={att.queries.mean():.0f} time={(time.time()-t0)/60:.1f}min")
            del MOD; torch.cuda.empty_cache()
log("ALL DONE")
