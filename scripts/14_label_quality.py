"""Step 14 — what did the models hear when they learned these labels?

Training count did not explain the materials gap (scripts/13_training_frequency.py). The candidate left is the
*quality* of the training examples: in a 10 s AudioSet clip, a material sound may be short and buried under speech
or music, so a label is attached to audio in which the sound is barely there. Two measurements, both from Google's
own AudioSet label files (download into data/audioset/ from
http://storage.googleapis.com/eu_audioset/youtube_corpus/v1/csv/unbalanced_train_segments.csv and
http://storage.googleapis.com/eu_audioset/youtube_corpus/strong/audioset_{train,eval}_strong.tsv):

  A. company (weak labels, ~2 M clips): how often a class is labelled together with speech or music from another
     top-level category, and how often it is the only sound labelled;
  B. duration (strong labels, ~100 k clips with time stamps): how many seconds of a 10 s clip the sound really
     occupies, and how much of that time it overlaps speech or music.

Each FSD50K clip gets the values of its most specific human label; then, as before: across kinds of sound, within a
kind of sound, and whether it explains the materials gap.

python scripts/14_label_quality.py  → results/fsd50k/label_quality.md, results/figures/fsd50k_label_quality.png
"""
import json
import sys
from collections import defaultdict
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
A = DATA / "audioset"
MATERIALS = ["Wind", "Glass", "Deformable shell", "Generic impact sounds", "Tools", "Human locomotion", "Mechanisms"]
SPEECH, MUSIC = "/m/09x0r", "/m/04rlf"
MIN_N = 30          # a class needs at least this many examples to get a value

o = {x["id"]: x for x in json.load(open(DATA / "audioset_ontology.json"))}
parent = {c: p for p in o for c in o[p]["child_ids"]}


def path(m):
    out = []
    while m is not None:
        out.append(m)
        m = parent.get(m)
    return out                                      # leaf … root


def subtree(m):
    out, stack = set(), [m]
    while stack:
        x = stack.pop()
        out.add(x)
        stack += o[x]["child_ids"]
    return out


root = {m: path(m)[-1] for m in o}
anc = {m: set(path(m)) for m in o}
masker = subtree(SPEECH) | subtree(MUSIC)           # speech and music: what most often dominates a YouTube clip


def foreign_masker(c, others):
    """Is there speech or music in `others` that belongs to another top-level category than c?"""
    return any(x in masker and root.get(x) != root.get(c) for x in others)


# ---- A. company of a label in the weak training labels
cnt, alone, masked, n_other = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
with open(A / "unbalanced_train_segments.csv") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        labs = [x for x in line.split('"')[1].split(",") if x in o]
        for c in labs:
            others = [x for x in labs if x != c and x not in anc[c] and c not in anc.get(x, ())]
            cnt[c] += 1
            alone[c] += not others
            masked[c] += foreign_masker(c, others)
            n_other[c] += len(others)
weak = pd.DataFrame({m: dict(weak_n=cnt[m], alone=alone[m] / cnt[m], with_speech_music=masked[m] / cnt[m],
                             other_labels=n_other[m] / cnt[m]) for m in cnt}).T

# ---- B. duration and overlap in the strong labels
ev = pd.concat([pd.read_csv(A / f"audioset_{s}_strong.tsv", sep="\t") for s in ("train", "eval")], ignore_index=True)
ev.columns = ["seg", "start", "end", "label"]
seg_len = ev.groupby("seg").end.max().clip(lower=10.0)


def union(iv):
    iv = sorted(iv)
    if not iv:
        return []
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def overlap(a, b):
    return sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


rows = []
for seg, g in ev.groupby("seg"):
    ivs = {lab: union(list(zip(d.start, d.end))) for lab, d in g.groupby("label")}
    for lab, iv in ivs.items():
        dur = sum(e - s for s, e in iv)
        mask = union([x for m, v in ivs.items() if m != lab and m in masker and root.get(m) != root.get(lab)
                      for x in v]) if any(m in masker for m in ivs) else []
        rows.append((lab, dur / seg_len[seg], dur, overlap(iv, mask) / dur if mask and dur > 0 else 0.0))
st = pd.DataFrame(rows, columns=["label", "coverage", "seconds", "masked_time"])
strong = st.groupby("label").agg(strong_n=("coverage", "size"), seconds=("seconds", "median"),
                                 coverage=("coverage", "median"),
                                 short=("seconds", lambda s: (s < 1).mean()), masked_time=("masked_time", "mean"))

q = weak.join(strong, how="outer")
q.loc[q.weak_n < MIN_N, ["alone", "with_speech_music", "other_labels"]] = np.nan
q.loc[~(q.strong_n >= MIN_N), ["seconds", "coverage", "short", "masked_time"]] = np.nan
FEAT = ["alone", "with_speech_music", "seconds", "short", "masked_time"]

# ---- FSD50K clips: values of the most specific human label that has them
f = pd.read_csv(OUT / "fsd" / "fragments.csv")
f = f[f.groupby("human_branch").fname.transform("size") >= 20].reset_index(drop=True)
for c in FEAT:
    f[c] = [next((q.at[m, c] for m in str(ms).split(",") if m in q.index and pd.notna(q.at[m, c])), np.nan)
            for ms in f.mids]
y = f.residual.to_numpy().astype(int)
mat = f.human_branch.isin(MATERIALS).to_numpy()
names = {"alone": "labelled alone", "with_speech_music": "labelled with speech/music",
         "seconds": "seconds the sound lasts (median)", "short": "share of examples shorter than 1 s",
         "masked_time": "share of its time under speech/music"}

md = ["# What did the models hear when they learned these labels?", "",
      f"Weak labels: {len(weak)} classes from about 2 M AudioSet training clips. "
      f"Strong labels: {ev.seg.nunique():,} clips with time stamps. A class needs ≥ {MIN_N} examples. "
      f"Each of {len(f)} FSD50K clips gets the values of its most specific human label "
      "(coverage: " + ", ".join(f"{c} {f[c].notna().mean():.0%}" for c in FEAT) + ").", ""]

# 1. materials vs. other sounds, and across kinds of sound
comp = pd.DataFrame({g: f.loc[m, FEAT].median() for g, m in [("materials", mat), ("other", ~mat)]}).T
comp.columns = [names[c] for c in FEAT]
br = f.groupby("human_branch").agg(clips=("fname", "size"), residual=("residual", "mean"),
                                   **{c: (c, "median") for c in FEAT}).sort_values("residual", ascending=False)
br.to_csv(RF / "label_quality_by_branch.csv")
rho = {c: spearmanr(br[c], br.residual, nan_policy="omit") for c in FEAT}
md += ["## 1. Materials vs. other sounds (median over clips)", "", comp.round(3).to_markdown(), "",
       "## 2. Kinds of sound", "", br.round(3).to_markdown(), "",
       "Rank correlation with the residual share across kinds of sound: " +
       ", ".join(f"{names[c]} {r.statistic:+.2f} (p = {r.pvalue:.2g})" for c, r in rho.items()) + ".", ""]

# 3. within a kind of sound, and the materials gap
Xb = OneHotEncoder(sparse_output=False).fit_transform(f[["human_branch"]])
out = []
for c in FEAT:
    ok = f[c].notna().to_numpy()
    z = ((f[c] - f[c][ok].mean()) / f[c][ok].std()).to_numpy()[ok][:, None]
    fit = lambda X, t: LogisticRegression(max_iter=3000, C=1e4).fit(X, t).coef_[0]
    w_in = fit(np.hstack([Xb[ok], z]), y[ok])[-1]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(200):
        i = rng.integers(0, ok.sum(), ok.sum())
        boot.append(fit(np.hstack([Xb[ok][i], z[i]]), y[ok][i])[-1])
    m0 = np.exp(fit(mat[ok][:, None].astype(float), y[ok])[0])
    m1 = np.exp(fit(np.hstack([mat[ok][:, None].astype(float), z]), y[ok])[0])
    out.append(dict(property=names[c], clips=int(ok.sum()), within_kind_OR=np.exp(w_in),
                    ci_low=np.exp(np.quantile(boot, 0.025)), ci_high=np.exp(np.quantile(boot, 0.975)),
                    materials_OR=m0, materials_OR_given_property=m1))
md += ["## 3. Within a kind of sound, and the materials gap", "",
       "within_kind_OR: odds ratio of the residual per 1 SD of the property, one intercept per branch. "
       "materials_OR: odds ratio of the residual for materials vs. other sounds, alone and with the property "
       "taken into account (on the clips that have it).", "",
       pd.DataFrame(out).round(2).to_markdown(index=False), ""]
ok = f[FEAT].notna().all(1).to_numpy()
Z = ((f.loc[ok, FEAT] - f.loc[ok, FEAT].mean()) / f.loc[ok, FEAT].std()).to_numpy()
cv = StratifiedKFold(5, shuffle=True, random_state=0)
auc = lambda X: roc_auc_score(y[ok], cross_val_predict(LogisticRegression(max_iter=3000), X, y[ok], cv=cv,
                                                         method="predict_proba")[:, 1])
md += [f"Cross-validated AUC on {ok.sum()} clips with all properties: label quality alone {auc(Z):.3f}, "
       f"kind of sound alone {auc(Xb[ok]):.3f}, both {auc(np.hstack([Xb[ok], Z])):.3f}.", ""]
(RF / "label_quality.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
show = ["with_speech_music", "seconds", "masked_time"]
fig, axes = plt.subplots(1, len(show), figsize=(11, 3.6), dpi=160)
for ax, c in zip(axes, show):
    for m_, col, lab in [(True, "#1f6feb", "materials"), (False, "#6e7781", "other sounds")]:
        d = br[br.index.isin(MATERIALS) == m_]
        ax.scatter(d[c], d.residual * 100, s=np.sqrt(d.clips) * 5, color=col, alpha=0.8, label=lab)
    for b, r in br.iterrows():
        if b in MATERIALS or r.residual < 0.2:
            ax.annotate(b, (r[c], r.residual * 100), fontsize=6.5, xytext=(3, 2), textcoords="offset points",
                        color="#1f2328")
    ax.set_xlabel(names[c]); ax.grid(color="#e6e6e6"); ax.set_axisbelow(True)
    ax.set_title(f"ρ = {rho[c].statistic:+.2f}", loc="left", color="#1f2328", fontsize=10)
axes[0].set_ylabel("% of clips in the residual"); axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("FSD50K kinds of sound: residual vs. how their labels look in AudioSet training data", x=0.01,
             ha="left", color="#1f2328")
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_label_quality.png"); plt.close(fig)
