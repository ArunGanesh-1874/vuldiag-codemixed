import json, glob, os
import pandas as pd

print("=== TEST FILES ===")
for f in sorted(glob.glob("/workspace/comixattack/data/processed/*test*.csv")):
    df = pd.read_csv(f)
    print(f"\n{os.path.basename(f)} | rows={len(df)} | columns={list(df.columns)}")
    for c in df.columns:
        if df[c].nunique() <= 6:
            print(f"   {c} values: {df[c].value_counts().to_dict()}")
    print("   first text:", str(df.iloc[0].to_dict())[:200])

print("\n=== 12 MODELS ===")
for m in sorted(glob.glob("/workspace/comixattack/models/*/")):
    cfg = json.load(open(m + "config.json"))
    tr = m + "training_results.json"
    info = json.load(open(tr)) if os.path.exists(tr) else {}
    c = info.get("config", {})
    print(f"{os.path.basename(m[:-1]):28s} labels={cfg.get('id2label')} "
          f"max_len={c.get('max_length')} test_f1={info.get('test_f1_macro')}")
