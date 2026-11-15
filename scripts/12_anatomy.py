"""Step 12 — anatomy of the residual: does the machine not know these sounds, or know them but fail to agree?

For every FSD50K clip the full probability vectors of the three judges (527 AudioSet classes) are kept, and each
judge is scored against the human labels: a class counts as correct if it lies on the ontology path of a human label
(more general or more specific), as in scripts/09_fsd50k.py.

  1. what the residual is made of: "nothing found" vs. "judges disagree" vs. "agree, but unsure";
  2. each judge alone, by kind of sound: is its first guess correct? is a correct class among its first five?
  3. inside the residual: how often were two or more judges right, each in its own words?
  4. a coarser rule (agreement on the top-level category instead of the second-level branch):
     how much of the residual it would recover, and whether what it recovers is correct.

python scripts/12_anatomy.py  → out/fsd/judge_probs.npz, results/fsd50k/anatomy.md, results/figures/fsd50k_anatomy.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import DATA, DEVICE, OUT, RESULTS  # noqa: E402

O = OUT / "fsd"
RF = RESULTS / "fsd50k"
BATCH = 16
K = 5
JUDGES = ["AST", "CLAP", "ImageBind"]
MATERIALS = ["Wind", "Glass", "Deformable shell", "Generic impact sounds", "Tools", "Human locomotion", "Mechanisms"]

pf = O / "judge_probs.npz"
if not pf.exists():
    import torch
    from residual_city.judges import _features
    from residual_city.machine import Machine
    m = Machine()
    w = np.load(O / "waves16.npy", mmap_mode="r")
    pa, pc = [], []
    with torch.no_grad():
        for k in range(0, len(w), BATCH):
            b = np.asarray(w[k:k + BATCH], dtype=np.float32)
            x = m.ast_fe(list(b), sampling_rate=16000, return_tensors="pt").to(DEVICE)
            pa.append(torch.sigmoid(m.ast(**x).logits).cpu().numpy())
            a = m.clap_proc(audio=list(m.up(torch.from_numpy(b)).numpy()), sampling_rate=48000,
                            return_tensors="pt").to(DEVICE)
            ce = torch.nn.functional.normalize(_features(m.clap.get_audio_features(**a)), dim=-1)
            pc.append(torch.softmax(100 * ce @ m.clap_text.T, -1).cpu().numpy())
            if k % (BATCH * 40) == 0:
                print(f"{k + len(b)}/{len(w)}", flush=True)
        emb = torch.tensor(np.load(O / "emb.npy"), device=DEVICE)       # ImageBind vectors were saved by `hear`
        pi = torch.softmax(100 * emb @ m.ib_text.T, -1).cpu().numpy()
    np.savez_compressed(pf, ast=np.concatenate(pa), clap=np.concatenate(pc), ib=pi, labels=np.array(m.labels))

from residual_city.judges import NOISE, branches, judge  # noqa: E402

P = np.load(pf)
labels = list(P["labels"])
probs = [P["ast"], P["clap"], P["ib"]]
f = pd.read_csv(O / "fragments.csv")
branch = branches(labels)
J = judge(*probs, labels, branch)
print(f"re-judged: same verdict for {(J['recognized'] == f.recognized.to_numpy()).mean():.1%} of clips", flush=True)

# ontology: which classes are correct for which clip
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
root = np.array([o[path(c)[-1]]["name"] for c in cls_id])
informative = np.array([l not in NOISE for l in labels])
correct = np.zeros((len(f), len(labels)), bool)
for i, mids in enumerate(f.mids):
    human = set(str(mids).split(","))
    on_path = {a for m in human for a in path(m)}
    correct[i] = [c in on_path or bool(human & anc) for c, anc in zip(cls_id, cls_anc)]

rows = np.arange(len(f))
d = pd.DataFrame({"branch": f.human_branch, "residual": ~J["recognized"], "nothing": J["nothing"],
                  "disagree": ~J["nothing"] & ~J["consensus"],
                  "unsure": ~J["nothing"] & J["consensus"] & ~J["recognized"]})
for name, p in zip(JUDGES, probs):
    q = np.where(informative, p, -1)
    top = np.argsort(-q, 1)[:, :K]
    d[f"{name}_top1"] = correct[rows, top[:, 0]]
    d[f"{name}_top5"] = correct[rows[:, None], top].any(1)
d["n_right"] = d[[f"{n}_top1" for n in JUDGES]].sum(1)
d = d[d.groupby("branch").branch.transform("size") >= 20].reset_index(drop=True)
mat = d.branch.isin(MATERIALS)
groups = {"all": np.ones(len(d), bool), "materials": mat.to_numpy(), "other": ~mat.to_numpy()}

md = ["# Anatomy of the residual", "",
      f"{len(d)} FSD50K clips in branches with ≥ 20 clips. *Materials* = {', '.join(MATERIALS)}. A judge is "
      "*right* if its class lies on the ontology path of a human label.", ""]

# 1. what the residual is made of
comp = pd.DataFrame({g: [d.residual[m].mean(), d.nothing[m].mean(), d.disagree[m].mean(), d.unsure[m].mean()]
                     for g, m in groups.items()},
                    index=["residual", "nothing found", "judges disagree", "agree, but unsure"]).T
md += ["## 1. What the residual is made of (share of all clips)", "", comp.map(lambda v: f"{v:.0%}").to_markdown(), ""]

# 2. each judge alone
acc = pd.DataFrame({g: {f"{n} {t}": d[f"{n}_{t}"][m].mean() for n in JUDGES for t in ("top1", "top5")}
                    for g, m in groups.items()})
md += ["## 2. Each judge alone: share of clips where it is right", "",
       "top1 = its first guess; top5 = a correct class among its first five.", "",
       acc.map(lambda v: f"{v:.0%}").to_markdown(), ""]
by_b = d.groupby("branch").agg(clips=("residual", "size"), residual=("residual", "mean"),
                               **{f"{n} top1": (f"{n}_top1", "mean") for n in JUDGES},
                               **{f"{n} top5": (f"{n}_top5", "mean") for n in JUDGES}) \
    .sort_values("residual", ascending=False).round(3)
by_b.to_csv(RF / "anatomy_by_branch.csv")
md += ["By kind of sound:", "", by_b.to_markdown(), ""]

# 3. inside the residual: were the judges right in different words?
r = d[d.residual]
inside = pd.DataFrame({g: [(r.n_right[m[d.residual]] >= 2).mean(), (r.n_right[m[d.residual]] == 1).mean(),
                           (r.n_right[m[d.residual]] == 0).mean(),
                           (~r[[f"{n}_top5" for n in JUDGES]][m[d.residual]].any(axis=1)).mean()]
                       for g, m in groups.items()},
                      index=["≥ 2 judges right", "1 judge right", "no judge right",
                             "no correct class in any top 5"]).T
md += ["## 3. Inside the residual", "", "Share of residual clips:", "",
       inside.map(lambda v: f"{v:.0%}").to_markdown(), ""]

# 4. a coarser rule: agreement on the top-level category
J2 = judge(*probs, labels, root)
ast_top = np.where(informative, probs[0], -1).argmax(1)
full = pd.DataFrame({"res": ~J["recognized"], "res2": ~J2["recognized"], "ast_right": correct[rows, ast_top],
                     "branch": f.human_branch})
full = full[full.groupby("branch").branch.transform("size") >= 20].reset_index(drop=True)
rec = full[full.res & ~full.res2]
coarse = pd.DataFrame({g: [full.res[m].mean(), full.res2[m].mean(), full.ast_right[~full.res & m].mean(),
                           rec.ast_right[m[rec.index]].mean()]
                       for g, m in groups.items()},
                      index=["residual, branch rule", "residual, top-level rule",
                             "AST right, recognised by branch rule", "AST right, recovered by top-level rule"]).T
md += ["## 4. A coarser rule", "",
       "Two of three judges agreeing on one of the seven top-level categories (Human sounds, Animal, Music, "
       "Natural sounds, Sounds of things, Source-ambiguous sounds, Channel/environment/background) instead of the "
       "second-level branch.", "", coarse.map(lambda v: f"{v:.0%}").to_markdown(), ""]

(RF / "anatomy.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), dpi=160)
cols = ["nothing found", "judges disagree", "agree, but unsure"]
colors = ["#6e7781", "#1f6feb", "#9ecbff"]
left = np.zeros(len(comp))
for c, col in zip(cols, colors):
    a1.barh(range(len(comp))[::-1], comp[c] * 100, left=left, color=col, label=c, height=0.6)
    left += comp[c].to_numpy() * 100
a1.set_yticks(range(len(comp))[::-1], comp.index)
a1.set_xlabel("% of clips"); a1.legend(frameon=False, fontsize=8, loc="lower right")
a1.set_title("What the residual is made of", loc="left", color="#1f2328", fontsize=10)
x = np.arange(len(JUDGES))
for k, (g, col) in enumerate([("materials", "#1f6feb"), ("other", "#6e7781")]):
    a2.bar(x + (k - 0.5) * 0.38, [acc.loc[f"{n} top1", g] * 100 for n in JUDGES], 0.36, color=col, label=g)
    a2.scatter(x + (k - 0.5) * 0.38, [acc.loc[f"{n} top5", g] * 100 for n in JUDGES], color="#1f2328", s=120,
               marker="_", linewidths=2, zorder=3)
a2.set_xticks(x, JUDGES); a2.set_ylabel("% of clips where the judge is right")
a2.set_ylim(0, 112); a2.set_yticks(range(0, 101, 20))
a2.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
a2.set_title("Each judge alone (bar: first guess, tick: top 5)", loc="left", color="#1f2328", fontsize=10)
for a in (a1, a2):
    a.grid(axis="x" if a is a1 else "y", color="#e6e6e6"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_anatomy.png"); plt.close(fig)
