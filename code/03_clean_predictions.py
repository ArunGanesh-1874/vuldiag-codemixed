import os, re, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split

SRC = "/workspace/comixattack"
OUT = "/workspace/vuldiag"
TASKS = {
    "hinglish_sentiment": ("hinglish_test_final.csv",  {"positive": 0, "negative": 1, "neutral": 2}),
    "hinglish_hate":      ("hate_test.csv",            {"hate": 0, "not_hate": 1}),
    "tamil_sentiment":    ("tamil_sentiment_test.csv", {"positive": 0, "negative": 1, "neutral": 2}),
    "tamil_offensive":    ("tamil_offensive_test.csv", {"offensive": 0, "not_offensive": 1}),
}
MODELS = ["mbert", "muril", "xlmr"]
N, SEED, MAXLEN, BS = 1000, 42, 128, 64
os.makedirs(f"{OUT}/data/samples", exist_ok=True)
os.makedirs(f"{OUT}/results/clean", exist_ok=True)

def latin_only(t):
    return not re.search(r"[\u0B80-\u0BFF\u0900-\u097F]", t)

def predict(model, tok, texts):
    out = []
    for i in range(0, len(texts), BS):
        enc = tok(texts[i:i+BS], truncation=True, max_length=MAXLEN,
                  padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out.append(model(**enc).logits.float().cpu())
    return torch.cat(out).numpy()

summary = []
t0 = time.time()
for task, (fname, lmap) in TASKS.items():
    full = pd.read_csv(f"{SRC}/data/processed/{fname}").dropna(subset=["text", "label"]).reset_index(drop=True)
    full["text"] = full["text"].astype(str)
    full["row_id"] = full.index
    full["y"] = full["label"].map(lmap)
    assert full["y"].notna().all(), f"unknown label in {task}"

    latin = full[full["text"].apply(latin_only)]
    if len(latin) <= N:
        sample = latin.copy()
    else:
        sample, _ = train_test_split(latin, train_size=N, stratify=latin["y"], random_state=SEED)
    sample = sample.sort_values("row_id")
    sample[["row_id", "text", "label", "y"]].to_csv(f"{OUT}/data/samples/{task}.csv", index=False)
    print(f"\n[{task}] full={len(full)} latin_only={len(latin)} sample={len(sample)}")

    for m in MODELS:
        path = f"{OUT}/models/{m}_{task}" if os.path.isdir(f"{OUT}/models/{m}_{task}") else f"{SRC}/models/{m}_{task}"
        print("      using:", path)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()

        lf = predict(model, tok, full["text"].tolist())
        f1_full = f1_score(full["y"], lf.argmax(1), average="macro")
        acc_full = accuracy_score(full["y"], lf.argmax(1))

        ls = predict(model, tok, sample["text"].tolist())
        y = sample["y"].values.astype(int)
        pred = ls.argmax(1)
        srt = np.sort(ls, axis=1)
        other = ls.copy(); other[np.arange(len(y)), y] = -np.inf
        probs = torch.softmax(torch.tensor(ls), dim=1).numpy()
        res = pd.DataFrame({
            "row_id": sample["row_id"].values, "y": y, "pred": pred,
            "correct": (pred == y).astype(int),
            "p_max": probs.max(1),
            "margin_pred": srt[:, -1] - srt[:, -2],
            "margin_true": ls[np.arange(len(y)), y] - other.max(1),
            "entropy": -(probs * np.log(probs + 1e-12)).sum(1),
        })
        for k in range(ls.shape[1]):
            res[f"logit_{k}"] = ls[:, k]
        res.to_csv(f"{OUT}/results/clean/{m}_{task}.csv", index=False)
        f1_s = f1_score(y, pred, average="macro")
        summary.append({"model": m, "task": task, "f1_full": round(f1_full, 4),
                        "acc_full": round(acc_full, 4), "f1_sample": round(f1_s, 4),
                        "n_sample": len(y), "n_correct_sample": int((pred == y).sum())})
        print(f"   {m:6s} F1(full)={f1_full:.4f} Acc(full)={acc_full:.4f} | F1(sample)={f1_s:.4f}")
        del model; torch.cuda.empty_cache()

pd.DataFrame(summary).to_csv(f"{OUT}/results/clean/summary.csv", index=False)
print(f"\nDone in {(time.time()-t0)/60:.1f} min. Saved to results/clean/")
