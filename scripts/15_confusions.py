"""Step 15 — what do the models hear instead? Confusions by kind of sound.

Uses the judges' full probabilities kept by scripts/12_anatomy.py. For every FSD50K clip whose judge's first guess
is wrong (not on the ontology path of a human label), we look at where the guess went:
  near   — another class in the same top-level category (e.g. Tools → Mechanisms, both "Sounds of things");
  far    — another top-level category (e.g. Wind → Music);
  and how concentrated the wrong guesses are: one habitual substitute, or scattered over many classes.

python scripts/15_confusions.py  → results/fsd50k/confusions.md, results/figures/fsd50k_confusions.png
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import DATA, OUT, RESULTS  # noqa: E402
from residual_city.judges import NOISE, branches  # noqa: E402

RF = RESULTS / "fsd50k"
MATERIALS = ["Wind", "Glass", "Deformable shell", "Generic impact sounds", "Tools", "Human locomotion", "Mechanisms"]
JUDGES = {"AST": "ast", "CLAP": "clap", "ImageBind": "ib"}

P = np.load(OUT / "fsd" / "judge_probs.npz")
labels = list(P["labels"])
o = {x["id"]: x for x in json.load(open(DATA / "audioset_ontology.json"))}
parent = {c: p for p in o for c in o[p]["child_ids"]}
name2id = {x["name"]: i for i, x in o.items()}


def path(m):
    out = []
    while m is not None:
        out.append(m)
        m = parent.get(m)
    return out


cls_id = [name2id[l] for l in labels]
cls_anc = [set(path(c)) for c in cls_id]
cls_root = np.array([o[path(c)[-1]]["name"] for c in cls_id])
cls_branch = branches(labels)
informative = np.array([l not in NOISE for l in labels])

f = pd.read_csv(OUT / "fsd" / "fragments.csv")
keep = (f.groupby("human_branch").fname.transform("size") >= 20).to_numpy()
human_root = np.array([o[path(str(ms).split(",")[0])[-1]]["name"] for ms in f.mids])

rows = []
for jn, key in JUDGES.items():
    top = np.where(informative, P[key], -1).argmax(1)
    for i, (ms, t) in enumerate(zip(f.mids, top)):
        if not keep[i]:
            continue
        human = set(str(ms).split(","))
        on_path = {a for m in human for a in path(m)}
        right = cls_id[t] in on_path or bool(human & cls_anc[t])
        rows.append(dict(judge=jn, branch=f.human_branch[i], residual=f.residual[i], right=right,
                         guess=labels[t], guess_branch=str(cls_branch[t]),
                         near=(not right) and cls_root[t] == human_root[i]))
d = pd.DataFrame(rows)
w = d[~d.right]


def summary(g):
    c = Counter(g.guess)
    p = np.array(list(c.values())) / len(g)
    top = c.most_common(3)
    return pd.Series({"wrong": len(g), "near": g.near.mean(),
                      "effective_substitutes": float(np.exp(-(p * np.log(p)).sum())),
                      "top_substitute_share": top[0][1] / len(g),
                      "most_common_substitutes": "; ".join(f"{k} {v / len(g):.0%}" for k, v in top)})


by = w.groupby("branch").apply(summary)
res = f[keep].groupby("human_branch").residual.mean()
wrong_rate = d.groupby("branch").right.apply(lambda s: 1 - s.mean())
by.insert(0, "residual", res)
by.insert(1, "wrong_rate", wrong_rate)
by = by.sort_values("residual", ascending=False)
by.to_csv(RF / "confusions_by_branch.csv")
mat = by.index.isin(MATERIALS)

md = ["# What do the models hear instead?", "",
      "All three judges pooled. *wrong_rate*: share of first guesses not on the path of a human label. Of the wrong "
      "guesses: *near* = same top-level category; *effective_substitutes* = exp(entropy) of the wrong classes "
      "(1 = always the same substitute); *top_substitute_share* = share taken by the single most common one.", "",
      by.round(3).to_markdown(), ""]
for c in ["near", "effective_substitutes", "top_substitute_share"]:
    r = spearmanr(by[c], by.residual)
    md.append(f"- {c}: materials median {by[c][mat].median():.2f}, other {by[c][~mat].median():.2f}; "
              f"rank correlation with residual share across kinds of sound {r.statistic:+.2f} (p = {r.pvalue:.2g}).")
md.append("")

# per judge, materials only: where does each judge go wrong?
pj = []
for b in MATERIALS:
    for jn in JUDGES:
        g = w[(w.branch == b) & (w.judge == jn)]
        c = Counter(g.guess).most_common(3)
        pj.append(dict(branch=b, judge=jn, wrong=f"{1 - d[(d.branch == b) & (d.judge == jn)].right.mean():.0%}",
                       near=f"{g.near.mean():.0%}", substitutes="; ".join(f"{k} {v / len(g):.0%}" for k, v in c)))
md += ["## Materials, judge by judge", "", pd.DataFrame(pj).to_markdown(index=False), ""]

# where wrong guesses for materials land, by branch of the guess
flow = (w[w.branch.isin(MATERIALS)].groupby(["branch", "guess_branch"]).size()
        .groupby(level=0, group_keys=False).apply(lambda s: (s / s.sum()).nlargest(4)).round(2))
md += ["## Materials: branches the wrong guesses fall into", "", flow.rename("share").to_frame().to_markdown(), ""]
(RF / "confusions.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=160)
for m_, col, lab in [(True, "#1f6feb", "materials"), (False, "#6e7781", "other sounds")]:
    s = by[mat == m_]
    a1.scatter(s.near * 100, s.residual * 100, color=col, s=40, label=lab, alpha=0.85)
    a2.scatter(s.effective_substitutes, s.residual * 100, color=col, s=40, label=lab, alpha=0.85)
for b, r in by.iterrows():
    if b in MATERIALS or r.residual < 0.2:
        for a, x in ((a1, r.near * 100), (a2, r.effective_substitutes)):
            a.annotate(b, (x, r.residual * 100), fontsize=6.5, xytext=(3, 2), textcoords="offset points",
                       color="#1f2328")
a1.set_xlabel("wrong guesses in the same top-level category, %"); a1.set_ylabel("% of clips in the residual")
a2.set_xlabel("effective number of substitute classes")
a1.legend(frameon=False, fontsize=8)
a1.set_title("Near misses or far misses?", loc="left", color="#1f2328", fontsize=10)
a2.set_title("One habitual substitute or many?", loc="left", color="#1f2328", fontsize=10)
for a in (a1, a2):
    a.grid(color="#e6e6e6"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_confusions.png"); plt.close(fig)
