import os, time
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
ATTACKS = ["rn", "dwb", "tf", "rn_rand"]
D = f"{OUT}/results/hidden"; os.makedirs(D, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def load_model(m, task):
    new = f"{OUT}/models/{m}_{task}"
    path = new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()

@torch.no_grad()
def extract(tok, mod, texts, bs=64):
    C, M, N = [], [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            hs = mod(**enc, output_hidden_states=True).hidden_states
        H = torch.stack(hs, 1).float()                          # batch, 13 layers, tokens, 768
        mask = enc["attention_mask"][:, None, :, None].float()
        C.append(H[:, :, 0, :].half().cpu())
        M.append(((H * mask).sum(2) / mask.sum(2)).half().cpu())
        N.append(enc["attention_mask"].sum(1).cpu())
    return torch.cat(C).numpy(), torch.cat(M).numpy(), torch.cat(N).numpy()

t_all = time.time()
for task in TASKS:
    for m in MODELS:
        if os.path.exists(f"{D}/{m}_{task}_rn_rand.npz"):
            log("SKIP (done):", m, task); continue
        t0 = time.time()
        tok, mod = load_model(m, task)
        F = {a: pd.read_csv(f"{OUT}/results/attacks/{a}/{m}_{task}.csv") for a in ATTACKS}
        ids = sorted(set().union(*[set(f.loc[f.status.isin(["success", "failed"]), "row_id"]) for f in F.values()]))
        orig = F["rn"].set_index("row_id").loc[ids, "orig_text"].astype(str).tolist()
        c, mn, ns = extract(tok, mod, orig)
        np.savez_compressed(f"{D}/{m}_{task}_orig.npz", row_id=np.array(ids), cls=c, mean=mn, n_sub=ns)
        for a, f in F.items():
            f = f[f.status.isin(["success", "failed"])]
            c, mn, ns = extract(tok, mod, f["adv_text"].astype(str).tolist())
            np.savez_compressed(f"{D}/{m}_{task}_{a}.npz", row_id=f["row_id"].values,
                                success=(f["status"] == "success").values, cls=c, mean=mn, n_sub=ns)
        log(f"DONE {m:5s} {task:18s} orig={len(ids)} layers={c.shape[1]} dim={c.shape[2]} time={(time.time()-t0)/60:.1f}min")
        del mod; torch.cuda.empty_cache()
log(f"ALL DONE in {(time.time()-t_all)/60:.1f} min")
