import os, itertools
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification
SRC, OUT = "/workspace/comixattack", "/workspace/vuldiag"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
rows = []
for task in TASKS:
    for m in ["mbert", "muril", "xlmr"]:
        new = f"{OUT}/models/{m}_{task}"
        path = new if os.path.isdir(new) else f"{SRC}/models/{m}_{task}"
        mod = AutoModelForSequenceClassification.from_pretrained(path).eval()
        if mod.config.model_type == "xlm-roberta":
            Wd, Wo = mod.classifier.dense.weight, mod.classifier.out_proj.weight
        else:
            Wd, Wo = mod.bert.pooler.dense.weight, mod.classifier.weight
        nd = torch.linalg.matrix_norm(Wd.detach().float(), ord=2).item()
        no = torch.linalg.matrix_norm(Wo.detach().float(), ord=2).item()
        pair = max(torch.norm(Wo[i] - Wo[j]).item() for i, j in itertools.combinations(range(Wo.shape[0]), 2))
        rows.append(dict(model=m, task=task, norm_dense=round(nd, 4), norm_out=round(no, 4),
                         L_upper=round(nd * no, 4), L_pairwise=round(nd * pair, 4)))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/results/lipschitz.csv", index=False)
print(df.to_string(index=False))
