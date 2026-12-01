import os, time
os.environ.setdefault("HF_HOME", "/workspace/vuldiag/.hf_cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import LayerIntegratedGradients

SRC, OUT, N = "/workspace/comixattack", "/workspace/vuldiag", 30
RUNS = [("muril", "hinglish_sentiment"), ("muril", "tamil_offensive"), ("xlmr", "hinglish_sentiment"), ("mbert", "hinglish_sentiment")]
CONFIGS = [("pad", 128), ("mask", 128), ("mask", 256)]
print("TF32 matmul allowed:", torch.backends.cuda.matmul.allow_tf32, "| NVIDIA_TF32_OVERRIDE =", os.environ.get("NVIDIA_TF32_OVERRIDE"))

def load_model(m, task):
    new = f"{OUT}/models/{m}_{task}"
    path = new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()

def rel_delta(tok, mod, lig, words, y, base, steps):
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
    ids, am = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
    special = torch.tensor(tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True), device="cuda").bool()
    ref = torch.full_like(ids, {"pad": tok.pad_token_id, "mask": tok.mask_token_id}[base]); ref[0, special] = ids[0, special]
    with torch.no_grad():
        fx = mod(input_ids=ids, attention_mask=am).logits[0, y].item()
        fb = mod(input_ids=ref, attention_mask=am).logits[0, y].item()
    _, d = lig.attribute(inputs=ids, baselines=ref, additional_forward_args=(am,), target=y,
                         n_steps=steps, internal_batch_size=32, return_convergence_delta=True)
    return abs(d.item()) / max(abs(fx - fb), 1e-6)

print(f"{'model':6s} {'task':18s} {'baseline':8s} {'steps':>5s} {'median_rel':>10s} {'rel<0.05':>8s} {'time_s':>7s}")
for m, task in RUNS:
    tok, mod = load_model(m, task)
    lig = LayerIntegratedGradients(lambda i, a: mod(input_ids=i, attention_mask=a).logits, mod.base_model.embeddings)
    f = pd.read_csv(f"{OUT}/results/attacks/rn/{m}_{task}.csv")
    f = f[f.status.isin(["success", "failed"])].sample(N, random_state=42)
    for base, steps in CONFIGS:
        t0 = time.time()
        r = np.array([rel_delta(tok, mod, lig, str(t).split(), int(y), base, steps) for t, y in zip(f.orig_text, f.y)])
        print(f"{m:6s} {task:18s} {base:8s} {steps:5d} {np.median(r):10.4f} {np.mean(r < 0.05):8.2f} {time.time()-t0:7.1f}", flush=True)
    del mod, lig; torch.cuda.empty_cache()
