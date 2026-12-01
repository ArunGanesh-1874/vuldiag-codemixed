import os, json, time
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import LayerIntegratedGradients

SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
ATTACKS = ["rn", "dwb", "tf", "rn_rand"]
N_PER_ATTACK, STEPS, IBS, SEED, BASELINE = 200, 128, 32, 42, "mask"
D = f"{OUT}/results/ig"; os.makedirs(D, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def load_model(m, task):
    new = f"{OUT}/models/{m}_{task}"
    path = new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()

@torch.no_grad()
def logit_y(texts, y, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        enc = TOK(texts[i:i+bs], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")
        out.append(MOD(**enc).logits[:, y].float().cpu())
    return torch.cat(out).numpy()

def occlusion(words, y):
    full = logit_y([" ".join(words)], y)[0]
    occ = [" ".join(words[:i] + [TOK.mask_token] + words[i+1:]) for i in range(len(words))]
    return (full - logit_y(occ, y)).round(6).tolist()

def word_attr(words, y):
    enc = TOK(words, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
    ids, am = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
    special = torch.tensor(TOK.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True),
                           device="cuda").bool()
    ref = torch.full_like(ids, TOK.mask_token_id); ref[0, special] = ids[0, special]
    with torch.no_grad():
        fx = MOD(input_ids=ids, attention_mask=am).logits[0, int(y)].item()
        fb = MOD(input_ids=ref, attention_mask=am).logits[0, int(y)].item()
    attr, delta = LIG.attribute(inputs=ids, baselines=ref, additional_forward_args=(am,), target=int(y),
                                n_steps=STEPS, internal_batch_size=IBS, return_convergence_delta=True)
    s = attr.sum(-1)[0].detach().cpu().numpy()
    w, nsub = np.zeros(len(words)), np.zeros(len(words), dtype=int)
    for t, wi in enumerate(enc.word_ids(0)):
        if wi is not None: w[wi] += s[t]; nsub[wi] += 1
    d = float(delta.item())
    return dict(attr=w.round(6).tolist(), nsub=nsub.tolist(), delta=d, rel_delta=abs(d) / max(abs(fx - fb), 1e-6),
                occ=occlusion(words, int(y)))

t_all = time.time()
for task in TASKS:
    for m in MODELS:
        fout = f"{D}/{m}_{task}.jsonl"
        if os.path.exists(fout): log("SKIP (done):", fout); continue
        t0 = time.time()
        TOK, MOD = load_model(m, task)
        LIG = LayerIntegratedGradients(lambda i, a: MOD(input_ids=i, attention_mask=a).logits, MOD.base_model.embeddings)
        picks, rng = {}, np.random.default_rng(SEED)
        for a in ATTACKS:
            f = pd.read_csv(f"{OUT}/results/attacks/{a}/{m}_{task}.csv")
            f = f[f.status.isin(["success", "failed"]) & (f.n_changed >= 1)]
            if len(f) > N_PER_ATTACK: f = f.iloc[np.sort(rng.choice(len(f), N_PER_ATTACK, replace=False))]
            picks[a] = f
        recs, done_orig = [], {}
        for a, f in picks.items():
            for r in f.itertuples(index=False):
                ow, aw = str(r.orig_text).split(), str(r.adv_text).split()
                if len(ow) != len(aw): continue
                if r.row_id not in done_orig:
                    done_orig[r.row_id] = 1
                    recs.append(dict(row_id=int(r.row_id), kind="orig", attack="", y=int(r.y), **word_attr(ow, r.y)))
                recs.append(dict(row_id=int(r.row_id), kind="adv", attack=a, y=int(r.y), success=int(r.status == "success"),
                                 changes=json.loads(r.changes), **word_attr(aw, r.y)))
        with open(fout, "w") as fh:
            for rec in recs: fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rd = np.array([r["rel_delta"] for r in recs])
        ig_occ = [pd.Series(r["attr"]).corr(pd.Series(r["occ"]), method="spearman") for r in recs if len(r["attr"]) > 2]
        log(f"DONE {m:5s} {task:18s} records={len(recs)} orig={len(done_orig)} median_rel={np.median(rd):.4f} "
            f"IG_ok(rel<0.05)={np.mean(rd < 0.05):.2f} IG-vs-occlusion_spearman={np.nanmedian(ig_occ):.2f} "
            f"time={(time.time()-t0)/60:.1f}min")
        del MOD, LIG; torch.cuda.empty_cache()
log(f"ALL DONE in {(time.time()-t_all)/60:.1f} min")
