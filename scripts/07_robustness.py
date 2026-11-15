"""Step 6 — how robust are the results? No model is run: everything is recomputed from saved judgements.

1. Thresholds: the residual share over a grid of T_FOUND, T_SURE and the agreement rule; the decay ranking
   under stricter rules (stricter rules can be applied exactly to the saved loop, looser ones cannot —
   lines that died under the original rule were never continued).
2. Uncertainty: 95% bootstrap intervals, resampling *recordings* (the unit that was actually sampled).
3. Diversity: does memory not only shrink but narrow? Effective number of classes per generation,
   against a baseline of random subsets of the original memory of the same size.
4. First step: what happens to each category of memory in generation 1.

python scripts/07_robustness.py  → results/robustness/*.csv, results/figures/{thresholds,diversity}.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.categories import category  # noqa: E402
from residual_city.config import OUT, RESULTS  # noqa: E402
from residual_city.judges import T_FOUND, T_SURE, branches, judge  # noqa: E402

R = RESULTS / "robustness"
R.mkdir(parents=True, exist_ok=True)
FIG = RESULTS / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})
INK, MUTED, ACCENT = "#1f2328", "#6e7781", "#1f6feb"
rng = np.random.default_rng(0)
B = 2000
SHOW = ["birds", "insects", "voice", "water", "transport", "mechanisms, signals", "explosion, eruption"]
report = ["# Robustness", ""]

frags = pd.read_csv(OUT / "fragments.csv")
J = np.load(OUT / "judgements.npz")
labels = [str(l) for l in J["labels"]]
branch = branches(labels)
BR = dict(zip(labels, branch))
runs = {int(p.stem.removeprefix("decay_lines_seed")): pd.read_csv(p) for p in sorted(RESULTS.glob("decay_lines_seed*.csv"))}

# ---------------------------------------------------------------- 1a. residual share over a threshold grid
TF = [0.05, 0.075, 0.10, 0.15, 0.20]
TS = [0.15, 0.20, 0.25, 0.30, 0.40]
grid = []
for agree in (2, 3):
    for tf in TF:
        for ts in TS:
            if ts < tf:
                continue
            r = judge(J["ast"], J["clap"], J["ib"], labels, branch, t_found=tf, t_sure=ts, agree=agree)
            res = r["nothing"] | r["doubt"]
            st = frags.sound_type.to_numpy()
            grid.append(dict(agree=agree, t_found=tf, t_sure=ts, residual=res.mean(),
                             industrial=res[st == "industrial"].mean(), birds=res[st == "birds"].mean(),
                             transport=res[st == "transport"].mean()))
grid = pd.DataFrame(grid).round(3)
grid.to_csv(R / "threshold_grid.csv", index=False)
g2 = grid[grid.agree == 2]
report += ["## 1. Thresholds", "",
           f"Residual share of the archive over {len(g2)} threshold pairs (two of three judges): "
           f"{g2.residual.min():.0%}–{g2.residual.max():.0%} (installation: "
           f"{grid.query('agree == 2 and t_found == @T_FOUND and t_sure == @T_SURE').residual.item():.0%}). "
           f"With all three judges required: {grid[grid.agree == 3].residual.min():.0%}–"
           f"{grid[grid.agree == 3].residual.max():.0%}.",
           f"Industrial recordings are more residual than bird recordings in "
           f"{(grid.industrial > grid.birds).sum()} of {len(grid)} settings.", ""]

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=160, sharey=True)
for ax, agree in zip(axes, (2, 3)):
    m = grid[grid.agree == agree].pivot(index="t_found", columns="t_sure", values="residual").reindex(index=TF, columns=TS)
    ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
    for i in range(len(TF)):
        for j in range(len(TS)):
            v = m.iloc[i, j]
            if np.isfinite(v):
                bold = TF[i] == T_FOUND and TS[j] == T_SURE and agree == 2
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.6 else INK, fontweight="bold" if bold else "normal")
    ax.set_xticks(range(len(TS)), TS); ax.set_yticks(range(len(TF)), TF)
    ax.set_xlabel("T_SURE (confident finding)")
    ax.set_title(f"{'two' if agree == 2 else 'all three'} judges must agree", loc="left", color=INK, fontsize=10)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("T_FOUND (anything found)")
fig.suptitle("Share of the archive in the residual, by threshold", x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(FIG / "thresholds.png"); plt.close(fig)


# ---------------------------------------------------------------- 1b. decay under stricter rules
def recognised(t, tf, ts, agree):
    b = np.stack([t[c].map(BR).to_numpy() for c in ("top_ast", "top_clap", "top_ib")], 1)
    una = (b[:, 0] == b[:, 1]) & (b[:, 1] == b[:, 2])
    con = ((b[:, 0] == b[:, 1]) | (b[:, 0] == b[:, 2]) | (b[:, 1] == b[:, 2])) if agree == 2 else una
    conf = t.ast_conf.to_numpy()
    nothing = conf <= tf
    return ~nothing & ~(~con | ((conf < ts) & ~una))


def survival(t, ok):
    """Generations each line stays recognised when 'ok' is the recognition rule (stricter than the original)."""
    t = t.assign(ok=ok & t.recognized.to_numpy()).sort_values(["line", "gen"])
    out = {}
    for line, d in t.groupby("line"):
        if not d.ok.iloc[0]:
            continue                                       # not a memory line under this rule
        bad = d.gen[~d.ok]
        out[line] = int(bad.min()) - 1 if len(bad) else int(d.gen.max())
    return pd.Series(out)


variants = {"installation (0.10 / 0.25 / two)": (T_FOUND, T_SURE, 2), "T_SURE 0.30": (T_FOUND, 0.30, 2),
            "T_SURE 0.40": (T_FOUND, 0.40, 2), "T_FOUND 0.15": (0.15, T_SURE, 2), "T_FOUND 0.20": (0.20, T_SURE, 2),
            "all three agree": (T_FOUND, T_SURE, 3)}
for s, t in runs.items():   # the recomputed default rule must reproduce the saved one exactly
    assert (recognised(t, T_FOUND, T_SURE, 2) == t.recognized.to_numpy()).all(), f"rule mismatch, seed {s}"
rows = []
for name, (tf, ts, agree) in variants.items():
    surv = []
    for s, t in runs.items():
        sv = survival(t, recognised(t, tf, ts, agree))
        cat = t[t.gen == 0].set_index("line").top_ast.map(category)
        surv.append(pd.DataFrame(dict(seed=s, line=sv.index, survived=sv.values, category=cat.loc[sv.index].values)))
    surv = pd.concat(surv)
    m = surv.groupby("category").survived.mean()
    rows.append(dict(rule=name, lines=round(len(surv) / len(runs)), **{c: m.get(c, np.nan) for c in SHOW}))
dec = pd.DataFrame(rows).set_index("rule").round(2)
dec.to_csv(R / "decay_by_rule.csv")
order = [c for c in SHOW if dec[c].notna().all()]
same = all(list(dec.loc[r, order].rank(ascending=False)) == list(dec.iloc[0][order].rank(ascending=False))
           for r in dec.index)
report += ["Survival by category (generations, mean over lines and 5 seeds) under stricter rules:", "",
           dec.to_markdown(), "",
           f"Birds outlive transport under every rule: {bool((dec.birds > dec.transport).all())}. "
           f"Full category order unchanged: {same}.", ""]

# ---------------------------------------------------------------- 2. bootstrap over recordings
recs = frags.rec.unique()
per_rec = frags.groupby("rec").agg(n=("frag", "size"), res=("residual", "sum"))
surv = []
for s, t in runs.items():
    sv = survival(t, t.recognized.to_numpy())
    o = t[t.gen == 0].set_index("line")
    surv.append(pd.DataFrame(dict(seed=s, survived=sv.values, rec=o.loc[sv.index, "rec"].values,
                                  category=o.loc[sv.index, "top_ast"].map(category).values)))
surv = pd.concat(surv)
cat_rec = surv.groupby(["rec", "category"]).survived.agg(["sum", "size"]).unstack("category").fillna(0)
boot_res, boot_cat = [], []
for _ in range(B):
    pick = rng.choice(recs, len(recs), replace=True)
    p = per_rec.loc[pick]
    boot_res.append(p.res.sum() / p.n.sum())
    c = cat_rec.reindex(pick).fillna(0).sum()
    boot_cat.append((c["sum"] / c["size"].replace(0, np.nan)).reindex(SHOW))
boot_cat = pd.DataFrame(boot_cat)
point = surv.groupby("category").survived.mean().reindex(SHOW)
ci = pd.DataFrame({"mean": point, "ci_low": boot_cat.quantile(0.025), "ci_high": boot_cat.quantile(0.975),
                   "recordings": surv.groupby("category").rec.nunique().reindex(SHOW)}).round(2)
ci.loc["birds − transport"] = [point["birds"] - point["transport"],
                              *(boot_cat.birds - boot_cat.transport).quantile([0.025, 0.975]).round(2), np.nan]
ci.to_csv(R / "bootstrap_survival.csv")
lo, hi = np.quantile(boot_res, [0.025, 0.975])
report += ["## 2. Uncertainty (bootstrap over the 22 recordings, 2000 resamples)", "",
           f"Residual share: {frags.residual.mean():.0%} (95% interval {lo:.0%}–{hi:.0%}).", "",
           "Survival by category, generations:", "", ci.to_markdown(), "",
           "Intervals are wide where a category comes from few recordings: the unit of evidence is the recording, "
           "not the fragment.", ""]


# ---------------------------------------------------------------- 3. diversity
def eff_classes(lbls):
    p = pd.Series(lbls).value_counts(normalize=True).to_numpy()
    return float(np.exp(-(p * np.log(p)).sum())) if len(p) else np.nan


div = []
for s, t in runs.items():
    base = t[t.gen == 0].top_ast.to_numpy()
    for g, d in t[t.recognized].groupby("gen"):
        n = len(d)
        sub = [eff_classes(rng.choice(base, n, replace=False)) for _ in range(100)] if n < len(base) else [eff_classes(base)]
        div.append(dict(seed=s, gen=g, lines=n, classes=d.top_ast.nunique(), effective=eff_classes(d.top_ast),
                        baseline=float(np.mean(sub)), birds=(d.top_ast.map(category) == "birds").mean()))
div = pd.DataFrame(div)
div.to_csv(R / "diversity.csv", index=False)
dm = div[div.gen <= 12].groupby("gen")[["lines", "effective", "baseline", "birds"]].mean()
report += ["## 3. Does memory narrow?", "",
           "Effective number of classes (exp of entropy of the AST top label) among recognised sounds, mean over "
           "seeds, against random subsets of the original memory of the same size:", "",
           dm.round(2).to_markdown(), ""]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=160)
for col, c, lab in (("baseline", MUTED, "random subset of the archive's memory"), ("effective", ACCENT, "generated memory")):
    p = div[div.gen <= 12].groupby("gen")[col]
    a1.fill_between(p.mean().index, p.min(), p.max(), color=c, alpha=0.15, lw=0)
    a1.plot(p.mean().index, p.mean(), color=c, lw=2, marker="o", ms=3, label=lab)
a1.set_xlabel("generation"); a1.set_ylabel("effective number of classes")
a1.set_title("Memory narrows, not only shrinks", loc="left", color=INK, fontsize=10)
a1.legend(frameon=False, fontsize=8.5, loc="upper right"); a1.grid(color="#e6e6e6")
p = div[div.gen <= 12].groupby("gen").birds
a2.fill_between(p.mean().index, p.min() * 100, p.max() * 100, color=ACCENT, alpha=0.15, lw=0)
a2.plot(p.mean().index, p.mean() * 100, color=ACCENT, lw=2, marker="o", ms=3)
a2.set_ylim(0, 100); a2.set_xlabel("generation"); a2.set_ylabel("% of recognised sounds")
a2.set_title("Share of birds among what is recognised", loc="left", color=INK, fontsize=10)
a2.grid(color="#e6e6e6")
fig.tight_layout(); fig.savefig(FIG / "diversity.png"); plt.close(fig)

# ---------------------------------------------------------------- 4. the first step, by category
fs = []
for s, t in runs.items():
    o = t[t.gen == 0].set_index("line").top_ast.map(category)
    d = t[t.gen == 1].copy()
    d["from"] = d.line.map(o)
    d["outcome"] = np.select([d.recognized & (d.top_ast.map(category) == d["from"]), d.recognized, d.nothing],
                             ["kept (same category)", "kept, but as something else", "nothing found"], "doubt")
    fs.append(d)
fs = pd.concat(fs, ignore_index=True)
first = pd.crosstab(fs["from"], fs.outcome, normalize="index").reindex(SHOW).round(2)
first["lines"] = (fs.groupby("from").size() / len(runs)).reindex(SHOW).round().astype(int)
first.to_csv(R / "first_step.csv")
report += ["## 4. Generation 1: what happens to each kind of memory (share of lines, 5 seeds)", "",
           first.to_markdown(), ""]

(R / "robustness.md").write_text("\n".join(report) + "\n")
print("\n".join(report))
