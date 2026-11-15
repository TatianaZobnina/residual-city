"""Step 16 — can the residual of material sounds be reduced by merging names that compete for the same event?

The judges often call one event by its material (Glass) and by its action (Breaking) — names in different ontology
branches (scripts/15_confusions.py). Here the "two of three judges in one branch" rule is applied to *groups* of
branches instead. To avoid fitting the groups to the clips we score them on, the groups are learned on one half of
FSD50K and evaluated on the other (and the other way round):

  learn: on half A, for every human branch, where do the judges' wrong first guesses go? Pairs of branches
         where ≥ SHARE of one's wrong guesses fall into the other are merged, strongest first, as long as no group
         exceeds MAX_GROUP branches (without this cap the groups chain into one, which is always "right");
  test:  on half B, residual share, and whether the verdict is right: the agreed group contains a human label.

Compared with: the installation's rule (no merge) and the coarse rule (seven top-level categories).

python scripts/16_merge.py  → results/fsd50k/merge.md, results/figures/fsd50k_merge.png
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import DATA, OUT, RESULTS  # noqa: E402
from residual_city.judges import NOISE, T_FOUND, T_SURE, branches  # noqa: E402

RF = RESULTS / "fsd50k"
MATERIALS = ["Wind", "Glass", "Deformable shell", "Generic impact sounds", "Tools", "Human locomotion", "Mechanisms"]
SHARES = [0.10, 0.15, 0.20, 0.30]
MAIN = 0.15
MAX_GROUP = 3      # at most three branches per group, so a group still says something about the sound

P = np.load(OUT / "fsd" / "judge_probs.npz")
labels = list(P["labels"])
probs = [P["ast"], P["clap"], P["ib"]]
o = {x["id"]: x for x in json.load(open(DATA / "audioset_ontology.json"))}
parent = {c: p for p in o for c in o[p]["child_ids"]}
name2id = {x["name"]: i for i, x in o.items()}


def path(m):
    out = []
    while m is not None:
        out.append(m)
        m = parent.get(m)
    return out


def branch_of(m):
    p = path(m)
    return o[p[-2]]["name"] if len(p) > 1 else o[p[-1]]["name"]


cls_branch = branches(labels).astype(str)
cls_root = np.array([o[path(name2id[l])[-1]]["name"] for l in labels])
branch_root = dict(zip(cls_branch, cls_root))
cls_id = [name2id[l] for l in labels]
cls_anc = [set(path(c)) for c in cls_id]
informative = np.array([l not in NOISE for l in labels])
tops = np.stack([np.where(informative, p, -1).argmax(1) for p in probs], 1)
ast_conf = (probs[0] * informative).max(1)

f = pd.read_csv(OUT / "fsd" / "fragments.csv")
human_br = [{branch_of(m) for m in str(ms).split(",") if m in o} for ms in f.mids]
right = np.zeros(tops.shape, bool)
for i, ms in enumerate(f.mids):
    human = set(str(ms).split(","))
    on_path = {a for m in human for a in path(m)}
    right[i] = [cls_id[t] in on_path or bool(human & cls_anc[t]) for t in tops[i]]
keep = (f.groupby("human_branch").fname.transform("size") >= 20).to_numpy()
mat = f.human_branch.isin(MATERIALS).to_numpy()


def verdict(group):
    """The installation's rule with branches replaced by group[branch]. Returns residual flag and the agreed group."""
    g = np.vectorize(lambda b: group.get(b, b))(cls_branch[tops])
    same = [(g[:, 0] == g[:, 1]), (g[:, 0] == g[:, 2]), (g[:, 1] == g[:, 2])]
    consensus = same[0] | same[1] | same[2]
    unanimous = same[0] & same[2]
    nothing = ast_conf <= T_FOUND
    doubt = ~nothing & (~consensus | ((ast_conf < T_SURE) & ~unanimous))
    agreed = np.where(same[0] | same[1], g[:, 0], g[:, 1])
    hg = [{group.get(b, b) for b in hb} for hb in human_br]
    ok = np.array([a in h for a, h in zip(agreed, hg)])
    freq = Counter(x for h, k in zip(hg, keep) if k for x in h)
    chance = np.array([freq[a] / keep.sum() for a in agreed])
    return nothing | doubt, ok, chance


def learn(idx, share):
    """Merge branches that absorb ≥ share of each other's wrong first guesses on clips idx."""
    pairs = Counter()
    wrong = Counter()
    for i in idx:
        for j in range(3):
            if not right[i, j]:
                wrong[f.human_branch[i]] += 1
                pairs[(f.human_branch[i], cls_branch[tops[i, j]])] += 1
    par = {}

    def find(x):
        while par.get(x, x) != x:
            x = par[x]
        return x
    merged, size = [], Counter()
    for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1] / wrong[kv[0][0]]):
        if a != b and n / wrong[a] >= share:
            ra, rb = find(a), find(b)
            if ra != rb and size.get(ra, 1) + size.get(rb, 1) <= MAX_GROUP:
                par[rb] = ra
                size[ra] = size.get(ra, 1) + size.get(rb, 1)
                merged.append((a, b, n / wrong[a]))
    groups = {}
    for b in set(cls_branch) | set(f.human_branch):
        groups.setdefault(find(b), []).append(b)
    group = {b: " + ".join(sorted(m)) for m in groups.values() for b in m if len(m) > 1}
    return group, merged


rng = np.random.default_rng(0)
half = rng.permutation(np.flatnonzero(keep))
folds = [half[: len(half) // 2], half[len(half) // 2:]]
base_res, base_ok, base_ch = verdict({})
top_res, top_ok, top_ch = verdict(branch_root)
print(f"installation rule reproduced for {(base_res == f.residual.to_numpy()).mean():.1%} of clips", flush=True)


def score(res, ok, chance, idx):
    idx = np.asarray(idx)
    out = {}
    for name, m in [("all", np.ones(len(f), bool)), ("materials", mat), ("other", ~mat)]:
        i = idx[m[idx]]
        out[name] = dict(residual=res[i].mean(), right_if_recognised=ok[i][~res[i]].mean(),
                         chance_if_recognised=chance[i][~res[i]].mean(), right_overall=(ok[i] & ~res[i]).mean())
    return out


rows, learned = [], {}
for share in SHARES:
    acc = []
    for k in (0, 1):
        group, merged = learn(folds[k], share)
        if share == MAIN:
            learned[k] = (group, merged)
        res, ok, ch = verdict(group)
        acc.append(score(res, ok, ch, folds[1 - k]))
    for g in ("all", "materials", "other"):
        rows.append(dict(rule=f"merged ≥ {share:.2f}", subset=g,
                         **{c: np.mean([a[g][c] for a in acc]) for c in acc[0][g]}))
test = np.concatenate(folds)
for name, (res, ok, ch) in [("installation rule", (base_res, base_ok, base_ch)),
                            ("top-level categories", (top_res, top_ok, top_ch))]:
    for g, v in score(res, ok, ch, test).items():
        rows.append(dict(rule=name, subset=g, **v))
t = pd.DataFrame(rows)
t["right_overall"] = t.right_overall
order = ["installation rule"] + [f"merged ≥ {s:.2f}" for s in SHARES] + ["top-level categories"]
tab = t.pivot(index="rule", columns="subset").loc[order]
tab.columns = [f"{s}: {c}" for c, s in tab.columns]
tab = tab[[f"{s}: {c}" for s in ("materials", "other", "all")
           for c in ("residual", "right_if_recognised", "chance_if_recognised", "right_overall")]]
tab.to_csv(RF / "merge.csv")

# per material branch at the main threshold (both halves, each tested on the other)
per = []
for k in (0, 1):
    res, ok, _ = verdict(learned[k][0])
    idx = folds[1 - k]
    for b in MATERIALS:
        i = idx[(f.human_branch.to_numpy()[idx] == b)]
        per.append(dict(branch=b, clips=len(i), before=base_res[i].mean(), after=res[i].mean(),
                        right_before=(base_ok[i] & ~base_res[i]).mean(), right_after=(ok[i] & ~res[i]).mean()))
per = pd.DataFrame(per).groupby("branch", sort=False).agg(clips=("clips", "sum"), **{c: (c, "mean") for c in
                                                         ["before", "after", "right_before", "right_after"]})

md = ["# Merging names that compete for the same event", "",
      "Groups of branches are learned on one half of FSD50K and tested on the other (two folds, averaged). "
      "*right_if_recognised*: of the clips the rule recognises, the share where the agreed group contains a human "
      "label; *chance_if_recognised*: the same for a random clip, i.e. how little the group says. *right_overall*: share of all clips recognised **and** right — the number an archive cares about.", "",
      tab.map(lambda v: f"{v:.0%}").to_markdown(), "",
      f"## Material branches, merge threshold {MAIN:.2f}", "",
      "before / after: residual share; right_*: share of clips recognised and right.", "",
      per.round(3).to_markdown(), ""]
for k in (0, 1):
    group, merged = learned[k]
    gs = sorted(set(group.values()), key=len, reverse=True)
    md += [f"## Groups learned on half {'AB'[k]} (threshold {MAIN:.2f})", ""] + [f"- {g}" for g in gs] + [""]
(RF / "merge.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=160, sharey=True)
short = {"installation rule": "installation", "top-level categories": "top level"}
for ax, g in zip(axes, ("materials", "other")):
    x = np.arange(len(order))
    ax.bar(x - 0.2, tab[f"{g}: residual"] * 100, 0.4, color="#6e7781", label="residual")
    ax.bar(x + 0.2, tab[f"{g}: right_overall"] * 100, 0.4, color="#1f6feb", label="recognised and right")
    ax.set_xticks(x, [short.get(r, r.replace("merged ", "merge ")) for r in order], fontsize=8, rotation=20)
    ax.set_title(g, loc="left", color="#1f2328", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axes[0].set_ylabel("% of clips (held-out half)"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_merge.png"); plt.close(fig)
