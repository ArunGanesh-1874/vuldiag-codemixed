import re
import pandas as pd
D = "/workspace/comixattack/data/processed/"
for f in ["tamil_sentiment_test.csv", "tamil_offensive_test.csv", "hinglish_test_final.csv", "hate_test.csv"]:
    df = pd.read_csv(D + f).dropna()
    tamil = df["text"].astype(str).apply(lambda t: bool(re.search(r"[\u0B80-\u0BFF]", t)))
    deva  = df["text"].astype(str).apply(lambda t: bool(re.search(r"[\u0900-\u097F]", t)))
    print(f"{f:28s} rows={len(df):5d} | with Tamil script={tamil.sum():5d} | with Devanagari={deva.sum():4d} | Latin-only={(~tamil & ~deva).sum():5d}")
