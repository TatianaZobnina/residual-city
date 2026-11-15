"""Step 13 — are sounds of materials residual because the models rarely heard them in training?

All three judges learned from AudioSet: AST was trained on it, CLAP's training data includes it, and ImageBind
paired sound with the frames of its videos. We count how often each class is labelled in the AudioSet training
set (unbalanced_train_segments.csv, about 2 million 10 s clips; download it into data/audioset/ from
http://storage.googleapis.com/eu_audioset/youtube_corpus/v1/csv/unbalanced_train_segments.csv) and ask:

  1. across kinds of sound: are rarer branches more residual?
  2. for every FSD50K clip: is its most specific human label rarer in training when the clip is residual,
     and when each judge is wrong, also within a kind of sound?
  3. does training frequency explain the materials gap, i.e. does the gap shrink once frequency is taken into account?

python scripts/13_training_frequency.py  → results/fsd50k/training_frequency.md, results/figures/fsd50k_training_frequency.png
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import DATA, OUT, RESULTS  # noqa: E402

RF = RESULTS / "fsd50k"
MATERIALS = ["Wind", "Glass", "Deformable shell", "Generic impact sounds", "Tools", "Human locomotion", "Mechanisms"]
JUDGES = ["AST", "CLAP", "ImageBind"]

# ---- how often every class is labelled in AudioSet training data
seg = Counter()
n_seg = 0
with open(DATA / "audioset" / "unbalanced_train_segments.csv") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        n_seg += 1
        seg.update(line.split('"')[1].split(","))
o = {x["id"]: x for x in json.load(open(DATA / "audioset_ontology.json"))}
parent = {c: p for p in o for c in o[p]["child_ids"]}


def path(m):
    out = []
    while m is not None:
        out.append(m)
        m = parent.get(m)
    return out                                     # leaf … root


def subtree(m):
    out, stack = set(), [m]
    while stack:
        x = stack.pop()
        out.add(x)
        stack += o[x]["child_ids"]
    return out


f = pd.read_csv(OUT / "fsd" / "fragments.csv")
# the most specific human label that AudioSet labels directly (FSD50K lists the leaf first, then its ancestors)
leaf = [next((m for m in str(ms).split(",") if seg[m] > 0), None) for ms in f.mids]
f["train_count"] = [seg[m] if m else 0 for m in leaf]
f["log_count"] = np.log10(f.train_count.clip(lower=1))
f = f[f.groupby("human_branch").fname.transform("size") >= 20].reset_index(drop=True)

# per-judge correctness from scripts/12_anatomy.py, if it was run
an = None
pf = OUT / "fsd" / "judge_probs.npz"
if pf.exists():
    from residual_city.judges import NOISE
    P = np.load(pf)
    labels = list(P["labels"])
    name2id = {x["name"]: i for i, x in o.items()}
    cls_id = [name2id[l] for l in labels]
    cls_anc = [set(path(c)) for c in cls_id]
    informative = np.array([l not in NOISE for l in labels])
    allf = pd.read_csv(OUT / "fsd" / "fragments.csv").set_index("fname")
    idx = allf.index.get_indexer(f.fname)
    for name, key in zip(JUDGES, ["ast", "clap", "ib"]):
        top = np.where(informative, P[key][idx], -1).argmax(1)
        ok = []
        for ms, t in zip(f.mids, top):
            human = set(str(ms).split(","))
            on_path = {a for m in human for a in path(m)}
            ok.append(cls_id[t] in on_path or bool(human & cls_anc[t]))
        f[f"{name}_right"] = ok
    an = True

y = f.residual.to_numpy().astype(int)
mat = f.human_branch.isin(MATERIALS).to_numpy()
md = ["# Did the models rarely hear these sounds in training?", "",
      f"AudioSet training set: {n_seg:,} clips. For every FSD50K clip, *training count* = number of AudioSet "
      "training clips labelled with its most specific human label. "
      f"{len(f)} clips in branches with ≥ 20 clips.", ""]

# 1. across kinds of sound
br = f.groupby("human_branch").agg(clips=("fname", "size"), residual=("residual", "mean"),
                                   median_label_count=("train_count", "median"))
name2mid = {x["name"]: i for i, x in o.items()}
sub_counts = {}
for b in br.index:
    ids = subtree(name2mid[b])
    sub_counts[b] = sum(seg[i] for i in ids)          # label occurrences anywhere in the branch
br["branch_count"] = pd.Series(sub_counts)
br["materials"] = br.index.isin(MATERIALS)
br = br.sort_values("residual", ascending=False)
br.to_csv(RF / "training_frequency_by_branch.csv")
r1, p1 = spearmanr(np.log10(br.branch_count), br.residual)
r2, p2 = spearmanr(np.log10(br.median_label_count.clip(lower=1)), br.residual)
md += ["## 1. Across kinds of sound", "",
       br.assign(residual=br.residual.round(3)).to_markdown(), "",
       f"Rank correlation of residual share with training labels in the whole branch: {r1:+.2f} (p = {p1:.2g}); "
       f"with the median count of the clips' own labels: {r2:+.2f} (p = {p2:.2g}).", "",
       "Median training count of the clip's own label: materials "
       f"{f.train_count[mat].median():,.0f}, other sounds {f.train_count[~mat].median():,.0f}.", ""]

# 2. clip level: fifths of training count, and within-branch effect
f["count_fifth"] = pd.qcut(f.log_count.rank(method="first"), 5, labels=["rarest", "2", "3", "4", "most common"])
cols = {"residual": ("residual", "mean"), "median_count": ("train_count", "median")}
if an:
    cols.update({f"{n} right": (f"{n}_right", "mean") for n in JUDGES})
fifths = f.groupby("count_fifth", observed=True).agg(**cols).round(3)
Xb = OneHotEncoder(sparse_output=False).fit_transform(f[["human_branch"]])
z = ((f.log_count - f.log_count.mean()) / f.log_count.std()).to_numpy()[:, None]


def within(target):
    t = np.asarray(target).astype(int)
    fit = lambda i: LogisticRegression(max_iter=3000, C=1e4).fit(np.hstack([Xb[i], z[i]]), t[i]).coef_[0][-1]
    rng = np.random.default_rng(0)
    boot = [fit(rng.integers(0, len(t), len(t))) for _ in range(200)]
    return np.exp(fit(np.arange(len(t)))), np.exp(np.quantile(boot, 0.025)), np.exp(np.quantile(boot, 0.975))


eff = {"residual": within(y)}
if an:
    eff.update({f"{n} right": within(f[f"{n}_right"]) for n in JUDGES})
eff = pd.DataFrame(eff, index=["odds ratio per 1 SD of log count", "ci_low", "ci_high"]).T.round(2)
md += ["## 2. Clip by clip", "", "By fifths of the training count of the clip's own label:", "",
       fifths.to_markdown(), "",
       "Within the same kind of sound (one intercept per branch), effect of one standard deviation of log training "
       "count:", "", eff.to_markdown(), ""]

# 3. does frequency explain the materials gap?
def or_materials(extra):
    X = np.hstack([mat[:, None].astype(float)] + extra)
    return float(np.exp(LogisticRegression(max_iter=3000, C=1e4).fit(X, y).coef_[0][0]))


cv = StratifiedKFold(5, shuffle=True, random_state=0)
auc = lambda X: roc_auc_score(y, cross_val_predict(LogisticRegression(max_iter=3000), X, y, cv=cv,
                                                     method="predict_proba")[:, 1])
md += ["## 3. Does it explain the materials gap?", "",
       f"- Odds ratio of the residual for materials vs. other sounds: {or_materials([]):.2f}; "
       f"taking training count into account: {or_materials([z]):.2f}.",
       f"- Cross-validated AUC: training count alone {auc(z):.3f}, kind of sound alone {auc(Xb):.3f}, "
       f"both {auc(np.hstack([Xb, z])):.3f}.", ""]
(RF / "training_frequency.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=160, gridspec_kw={"width_ratios": [1.5, 1]})
for m_, col, lab in [(True, "#1f6feb", "materials"), (False, "#6e7781", "other sounds")]:
    d = br[br.materials == m_]
    a1.scatter(d.branch_count, d.residual * 100, s=np.sqrt(d.clips) * 6, color=col, alpha=0.8, label=lab)
for b, r in br.iterrows():
    if r.materials or r.residual > 0.5 or r.residual < 0.2 or r.branch_count > 3e5:
        a1.annotate(b, (r.branch_count, r.residual * 100), fontsize=7, xytext=(4, -9) if b == "Mechanisms" else (4, 2), textcoords="offset points",
                    color="#1f2328")
a1.set_xscale("log"); a1.set_xlabel("AudioSet training labels in the branch (log scale)")
a1.set_ylabel("% of clips in the residual"); a1.legend(frameon=False, fontsize=8)
a1.set_title(f"Kinds of sound (ρ = {r1:+.2f})", loc="left", color="#1f2328", fontsize=10)
x = np.arange(len(fifths))
a2.bar(x, fifths.residual * 100, color="#1f6feb", width=0.6)
a2.axhline(f.residual.mean() * 100, color="#6e7781", lw=1, ls="--")
a2.set_xticks(x, [f"{v:,.0f}" for v in fifths.median_count], fontsize=8)
a2.set_xlabel("training count of the clip's own label (median of fifth)")
a2.set_title("Clips, by fifths of training count", loc="left", color="#1f2328", fontsize=10)
for a in (a1, a2):
    a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_training_frequency.png"); plt.close(fig)
