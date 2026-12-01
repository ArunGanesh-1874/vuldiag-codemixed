import os, re, json, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve

OUT = "/workspace/vuldiag"; A = f"{OUT}/results/analysis"
FIG, TAB = f"{OUT}/results/figures", f"{OUT}/results/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
TASKS = ["hinglish_sentiment", "hinglish_hate", "tamil_sentiment", "tamil_offensive"]
TNAME = {"hinglish_sentiment": "H-Sent", "hinglish_hate": "H-Hate", "tamil_sentiment": "T-Sent", "tamil_offensive": "T-Off"}
MODELS = ["mbert", "muril", "xlmr"]; NAME = {"mbert": "mBERT", "muril": "MuRIL", "xlmr": "XLM-R"}
COL = {"mbert": "#257de0", "muril": "#f47230", "xlmr": "#00b894"}
MK = {"mbert": "o", "muril": "s", "xlmr": "^"}; LS = {"mbert": "-", "muril": "--", "xlmr": "-."}
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "text.color": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "axes.axisbelow": True, "lines.linewidth": 1.5})
def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)
def table(df, name, caption):
    df.to_csv(f"{TAB}/{name}.csv", index=False)
    with open(f"{TAB}/{name}.tex", "w") as f: f.write(df.to_latex(index=False, float_format="%.3f", caption=caption, label=f"tab:{name}"))
    print("saved", name)

# ---------- Fig 1: layer-wise drift ----------
D = pd.read_csv(f"{A}/layer_drift.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
for ax, (title, atk) in zip(axs, [("Targeted attacks (RN, DWB, TF)", ["rn", "dwb", "tf"]), ("Random romanization noise", ["rn_rand"])]):
    for m in MODELS:
        s = D[(D.model == m) & D.attack.isin(atk)].groupby("layer").cka_drift.mean()
        ax.plot(s.index, s.values, color=COL[m], ls=LS[m], marker=MK[m], ms=4, label=NAME[m])
    ax.set_title(title, fontsize=8, color=TXT); ax.set_xlabel("Layer (0 = embeddings)"); ax.set_xticks(range(0, 13, 2))
axs[0].set_ylabel("Representation drift (1 − linear CKA)"); axs[0].legend(loc="upper left")
save(fig, "fig1_layer_drift")

# ---------- Fig 2 + Table 3: standardized controlled-pair effects ----------
CP = pd.read_csv(f"{A}/controlled_pairs_features.csv")
rows = []
for m in MODELS:
    g = CP[CP.model == m].copy()
    for c in ["d_count", "d_jl", "d_ed"]: g[c + "_z"] = (g[c] - g[c].mean()) / g[c].std()
    f = smf.ols("d_drop ~ d_count_z + d_jl_z + d_ed_z + C(task)", data=g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.cluster)[0]})
    for v, lab in [("d_jl_z", "Identity loss"), ("d_count_z", "Piece count"), ("d_ed_z", "Edit distance")]:
        lo, hi = f.conf_int().loc[v]
        rows.append(dict(model=NAME[m], predictor=lab, beta_std=f.params[v], ci_low=lo, ci_high=hi, p=f.pvalues[v], n=len(g)))
B = pd.DataFrame(rows)
table(B, "table3_controlled_pairs_std", "Standardized effects (per 1 SD) on the difference in confidence drop between paired variants of the same word; cluster-robust 95\\% CI.")
fig, ax = plt.subplots(figsize=(3.5, 2.3))
preds = ["Identity loss", "Piece count", "Edit distance"]
for k, m in enumerate(MODELS):
    s = B[B.model == NAME[m]].set_index("predictor").loc[preds]
    y = np.arange(len(preds)) + (k - 1) * 0.22
    ax.errorbar(s.beta_std, y, xerr=[s.beta_std - s.ci_low, s.ci_high - s.beta_std], fmt=MK[m], color=COL[m], ms=5,
                capsize=2, elinewidth=1.2, label=NAME[m])
ax.axvline(0, color=TXT2, lw=0.8); ax.set_yticks(range(len(preds))); ax.set_yticklabels(preds); ax.invert_yaxis()
ax.set_xlabel("Standardized effect on Δ confidence drop"); ax.legend(loc="lower right", fontsize=7); ax.grid(axis="y", visible=False)
save(fig, "fig2_controlled_pairs")

# ---------- Fig 3: English vs Indic sensitivity ----------
ENG = set(pickle.load(open(f"{OUT}/embeddings/wordlist.pickle", "rb")))
IND = set("""hai hain main mai me mein to na ho se ye yeh wo woh bhi aur nahi nhi ki ka ke ko ek koi kya kuch sab hum tum aap ab
jab tab par pe yaar bhai log din raat ji haan han bas abhi kab kaun kyu kyun accha acha bahut bohot da di la va po ku dhan than
illa enna nalla romba semma iruku irukku thala anna pola ah eh oh vera ellam""".split())
L = []
for task in TASKS:
    for m in MODELS:
        d = pd.read_csv(f"{OUT}/results/controlled_frag/{m}_{task}.csv", keep_default_na=False, na_values=[""])
        lang = d.word.astype(str).str.lower().map(lambda w: "English" if (w in ENG and w not in IND) else "Indic")
        L.append(pd.DataFrame({"model": m, "lang": lang, "drop": (d.drop_plus + d.drop_zero) / 2}))
L = pd.concat(L)
fig, ax = plt.subplots(figsize=(3.5, 2.2))
LC = {"Indic": "#008a17", "English": "#6a4ce2"}
for j, lg in enumerate(["Indic", "English"]):
    st = L[L.lang == lg].groupby("model")["drop"].agg(["mean", "sem"]).loc[MODELS]
    x = np.arange(3) + (j - 0.5) * 0.36
    ax.bar(x, st["mean"], width=0.34, yerr=1.96 * st["sem"], color=LC[lg], label=lg, capsize=2,
           hatch=None if lg == "Indic" else "///", edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1})
ax.set_xticks(range(3)); ax.set_xticklabels([NAME[m] for m in MODELS]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Mean drop in p(true class)"); ax.legend(title="Edited word", fontsize=7, title_fontsize=7)
save(fig, "fig3_language_sensitivity")

# ---------- Fig 4: margin vs bound ----------
MB = pd.read_csv(f"{A}/margin_bound.csv"); MB = MB[MB.attack.isin(["rn", "dwb", "tf"])]
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
for ax, m in zip(axs, MODELS):
    g = MB[MB.model == m].sample(min(3000, (MB.model == m).sum()), random_state=42)
    for s, col, mk, lab in [(0, "#257de0", "o", "Failed"), (1, "#f47230", "^", "Successful flip")]:
        h = g[g.success == s]; ax.scatter(h.bound, h.margin, s=6, color=col, marker=mk, alpha=0.45, linewidths=0, label=lab)
    lim = [max(1e-3, g[["bound", "margin"]].min().min()), g[["bound", "margin"]].max().max()]
    ax.plot(lim, lim, color=TXT2, lw=1, ls=":"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(NAME[m], fontsize=8); ax.set_xlabel(r"Bound $L\,\|\Delta h\|$")
    ax.text(0.97, 0.04, "flip possible only\nbelow dotted line", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=TXT2)
axs[0].set_ylabel("Clean logit margin"); axs[0].legend(loc="upper left", fontsize=7, markerscale=2)
save(fig, "fig4_margin_bound")

# ---------- Fig 5 + Table 4: VRS ROC ----------
F = pd.read_csv(f"{A}/vrs_features.csv")
FEATS = ["margin", "entropy", "fert", "whole", "log_len", "cmi", "eng_share"]
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
fig, ax = plt.subplots(figsize=(3.0, 2.6)); t4 = []
for name, feats, col, ls in [("VRS", FEATS, "#257de0", "-"), ("Margin only", ["margin"], "#f47230", "--")]:
    p = cross_val_predict(clf(), F[feats], F.y_rn, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, _ = roc_curve(F.y_rn, p); a = roc_auc_score(F.y_rn, p)
    ax.plot(fpr, tpr, color=col, ls=ls, label=f"{name} (AUC {a:.3f})")
ax.plot([0, 1], [0, 1], color=TXT2, lw=0.8, ls=":"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(loc="lower right", fontsize=7); save(fig, "fig5_vrs_roc")
W = pd.read_csv(f"{A}/vrs_auc_within.csv")
for y in ["y_rn", "y_any"]:
    w = W[W.y == y][["VRS", "margin_only", "entropy_only", "no_margin"]].mean()
    t4.append(dict(label=y, setting="within model-task (5-fold CV, mean of 12)", VRS=w.VRS, margin_only=w.margin_only))
    for m in MODELS:
        tr, te = F[F.model != m], F[F.model == m]
        t4.append(dict(label=y, setting=f"leave-one-model-out: test {NAME[m]}",
                       VRS=roc_auc_score(te[y], clf().fit(tr[FEATS], tr[y]).predict_proba(te[FEATS])[:, 1]),
                       margin_only=roc_auc_score(te[y], clf().fit(tr[["margin"]], tr[y]).predict_proba(te[["margin"]])[:, 1])))
    for a, b in [("hinglish", "tamil"), ("tamil", "hinglish")]:
        tr, te = F[F.lang_pair == a], F[F.lang_pair == b]
        t4.append(dict(label=y, setting=f"cross-language: {a} -> {b}",
                       VRS=roc_auc_score(te[y], clf().fit(tr[FEATS], tr[y]).predict_proba(te[FEATS])[:, 1]),
                       margin_only=roc_auc_score(te[y], clf().fit(tr[["margin"]], tr[y]).predict_proba(te[["margin"]])[:, 1])))
table(pd.DataFrame(t4), "table4_vrs_auc", "Vulnerability Risk Score: AUC compared with margin-only baseline.")

# ---------- Table 1: clean performance ----------
S = pd.read_csv(f"{OUT}/results/clean/summary.csv")
S["model"] = S.model.map(NAME); S["task"] = S.task.map(TNAME)
table(S[["model", "task", "f1_full", "acc_full", "f1_sample", "n_sample"]], "table1_clean",
      "Clean macro-F1 and accuracy (full test set) and macro-F1 on the romanized analysis sample.")

# ---------- Table 2: attack success ----------
r2 = []
for task in TASKS:
    for m in MODELS:
        for a in ["rn", "dwb", "tf", "rn_rand"]:
            f = pd.read_csv(f"{OUT}/results/attacks/{a}/{m}_{task}.csv"); f = f[f.status.isin(["success", "failed"])]
            r2.append(dict(model=NAME[m], task=TNAME[task], attack=a.upper().replace("_RAND", "-rand"),
                           attacked=len(f), success_rate=(f.status == "success").mean(),
                           words_changed=f.n_changed.mean(), labse=f.labse.mean(), queries=f.queries.mean()))
table(pd.DataFrame(r2), "table2_attack_success", "Attack success rate, perturbation size, semantic similarity (LaBSE) and queries.")

# ---------- Table 5: onset layer ----------
ON = pd.read_csv(f"{A}/onset_layer.csv")
ON["model"] = ON.model.map(NAME); ON["task"] = ON.task.map(TNAME)
P5 = ON.pivot_table(index=["model", "attack"], columns="task", values="onset").reset_index()
table(P5, "table5_onset_layer", "First layer at which successful attacks drift significantly more than failed ones (Mann-Whitney, p<0.01); blank = never.")
print("\nStandardized controlled-pair effects:"); print(B.round(4).to_string(index=False))
