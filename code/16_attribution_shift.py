import json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

OUT = "/workspace/vuldiag"; A = f"{OUT}/results/analysis"
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
MODELS = ["mbert", "muril", "xlmr"]
pd.set_option("display.width", 220)

rows = []
for task in TASKS:
    for m in MODELS:
        recs = [json.loads(l) for l in open(f"{OUT}/results/ig/{m}_{task}.jsonl")]
        orig = {r["row_id"]: r for r in recs if r["kind"] == "orig"}
        for r in recs:
            if r["kind"] != "adv": continue
            o = orig[r["row_id"]]; n = len(o["occ"])
            if n < 3: continue
            ch = sorted(set(c[0] for c in r["changes"]))
            unch = np.array([i not in ch for i in range(n)])
            for method, key in [("occ", "occ"), ("ig", "attr")]:
                if method == "ig" and (o["rel_delta"] >= 0.05 or r["rel_delta"] >= 0.05): continue
                a, b = np.array(o[key], float), np.array(r[key], float)
                rho = spearmanr(a, b).correlation if a.std() > 0 and b.std() > 0 else np.nan
                diff = np.abs(b - a); tot = diff.sum()
                rank_desc = (-a).argsort().argsort()
                pct = np.mean([1 - rank_desc[i] / (n - 1) for i in ch]) if ch else np.nan
                rows.append(dict(model=m, task=task, attack=r["attack"], row_id=r["row_id"], success=r["success"],
                                 method=method, n=n, n_changed=len(ch), rank_shift=1 - rho if rho == rho else np.nan,
                                 top3_jacc=len(set(np.argsort(-a)[:3]) & set(np.argsort(-b)[:3])) / len(set(np.argsort(-a)[:3]) | set(np.argsort(-b)[:3])),
                                 changed_pct=pct, spill=diff[unch].sum() / tot if tot > 0 else np.nan,
                                 unch_share=unch.mean()))
R = pd.DataFrame(rows); R.to_csv(f"{A}/attribution_shift.csv", index=False)
O = R[R.method == "occ"]

print("=== OCCLUSION (primary): mean per model x attack ===")
print(O.groupby(["model", "attack"])[["rank_shift", "top3_jacc", "changed_pct", "spill", "unch_share"]].mean().round(3).to_string())

print("\n=== Spillover beyond chance: spill - unch_share (mean), and share of pairs with spill > 0.5 ===")
O = O.assign(excess=O.spill - O.unch_share)
print(O.groupby(["model", "attack"]).agg(excess=("excess", "mean"), spill_gt_half=("spill", lambda s: (s > 0.5).mean())).round(3).to_string())

print("\n=== SUCCESS vs FAILED (occlusion, attacks rn/dwb/tf pooled over tasks) ===")
for m in MODELS:
    g = O[(O.model == m) & O.attack.isin(["rn", "dwb", "tf"])].dropna(subset=["spill", "rank_shift"])
    s, f = g[g.success == 1], g[g.success == 0]
    p1 = mannwhitneyu(s.spill, f.spill, alternative="two-sided").pvalue
    p2 = mannwhitneyu(s.rank_shift, f.rank_shift, alternative="two-sided").pvalue
    print(f"  {m:5s} spill succ={s.spill.mean():.3f} fail={f.spill.mean():.3f} p={p1:.2e} | "
          f"rank_shift succ={s.rank_shift.mean():.3f} fail={f.rank_shift.mean():.3f} p={p2:.2e} | n={len(s)}/{len(f)}")

print("\n=== IG (secondary, converged pairs only) vs occlusion agreement ===")
P = R.pivot_table(index=["model", "task", "attack", "row_id"], columns="method", values=["spill", "rank_shift"]).dropna()
for m in MODELS:
    g = P.xs(m, level="model")
    if len(g) < 10: print(f"  {m:5s} too few converged IG pairs ({len(g)})"); continue
    print(f"  {m:5s} pairs={len(g):5d} | spill occ={g[('spill','occ')].mean():.3f} ig={g[('spill','ig')].mean():.3f} "
          f"corr={g[('spill','occ')].corr(g[('spill','ig')], method='spearman'):.2f} | "
          f"rank_shift occ={g[('rank_shift','occ')].mean():.3f} ig={g[('rank_shift','ig')].mean():.3f}")
