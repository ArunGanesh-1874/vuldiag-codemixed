import json, os, pandas as pd
from sklearn.metrics import confusion_matrix
for m in ["mbert", "muril", "xlmr"]:
    r = pd.read_csv(f"/workspace/vuldiag/results/clean/{m}_hinglish_hate.csv")
    print(f"\n{m}: prediction counts = {r['pred'].value_counts().to_dict()}  (0=hate, 1=not_hate)")
    print("confusion matrix (rows=true, cols=pred):\n", confusion_matrix(r['y'], r['pred']))
p = "/workspace/comixattack/models/muril_hinglish_hate"
print("\nFiles in muril_hinglish_hate:", os.listdir(p))
cfg = json.load(open(p + "/config.json"))
print("base model:", cfg.get("_name_or_path"), "| architectures:", cfg.get("architectures"))
