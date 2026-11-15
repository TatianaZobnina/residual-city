"""Step 5 — analysis across seeds: residual by recording, decay curves, what is forgotten first.

python scripts/06_analyze.py  → results/*.csv, results/figures/*.png, results/summary.md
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

FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "axes.axisbelow": True})
INK, MUTED, ACCENT = "#1f2328", "#6e7781", "#1f6feb"

frags = pd.read_csv(OUT / "fragments.csv")
keep = ["frag", "rec", "sound_type", "start", "top_ast", "top_clap", "top_ib", "ast_conf",
        "consensus", "unanimous", "nothing_found", "doubt", "residual"]
frags[keep].to_csv(RESULTS / "fragments.csv", index=False)

# ---- 1. residual by recording
by_rec = (frags.groupby(["rec", "sound_type"])
          .agg(fragments=("frag", "size"), nothing_found=("nothing_found", "sum"), doubt=("doubt", "sum"),
               residual=("residual", "sum"))
          .reset_index())
by_rec["residual_share"] = (by_rec.residual / by_rec.fragments).round(3)
by_rec = by_rec.sort_values("residual_share", ascending=False)
by_rec.to_csv(RESULTS / "residual_by_recording.csv", index=False)

# ---- 2. decay across seeds
runs = {int(p.parent.name.removeprefix("seed")): pd.read_csv(p) for p in sorted((OUT / "decay").glob("seed*/lines.csv"))}
if not runs:
    raise SystemExit("no decay runs in out/decay/seed*/lines.csv — run scripts/05_decay_loop.py first")
G = max(int(t.gen.max()) for t in runs.values())
alive = pd.DataFrame({s: t[t.recognized].groupby("gen").line.nunique().reindex(range(G + 1), fill_value=0)
                      for s, t in runs.items()})
alive.index.name = "gen"
alive.to_csv(RESULTS / "alive_by_generation.csv")
# first generation with no line left; None if some line was still alive at the last generation run
empty_at = {s: (int(alive.index[alive[s] == 0].min()) if (alive[s] == 0).any() else None) for s in alive}
for s, t in runs.items():
    t.to_csv(RESULTS / f"decay_lines_seed{s}.csv", index=False)

# survival of each line = last generation it was still recognised
surv = []
for s, t in runs.items():
    origin = t[t.gen == 0].set_index("line")
    last = t[t.recognized].groupby("line").gen.max()
    for line, g in last.items():
        surv.append(dict(seed=s, line=line, rec=origin.loc[line, "rec"],
                         category=category(origin.loc[line, "top_ast"]), survived=int(g)))
surv = pd.DataFrame(surv).merge(frags[["frag", "sound_type"]].rename(columns={"frag": "line"}), on="line")
by_cat = (surv.groupby("category").survived
          .agg(lines="size", mean_generations="mean", median_generations="median", max_generations="max")
          .round(2).sort_values("mean_generations", ascending=False))
by_cat["lines"] = (by_cat["lines"] / len(runs)).round().astype(int)   # lines per seed
by_cat.to_csv(RESULTS / "survival_by_category.csv")

# ---- figures
# decay curve: mean across seeds with min–max band
fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=160)
m, lo, hi = alive.mean(axis=1), alive.min(axis=1), alive.max(axis=1)
ax.fill_between(alive.index, lo, hi, color=ACCENT, alpha=0.15, lw=0, label=f"min–max over {len(runs)} seeds")
ax.plot(alive.index, m, color=ACCENT, lw=2, marker="o", ms=3.5, label="mean")
ax.set_xlabel("generation"); ax.set_ylabel("memory lines still recognised")
ax.set_title("Memory empties by itself", loc="left", color=INK)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "decay_curve.png"); plt.close(fig)

# survival by category (top categories by number of lines)
top = by_cat.sort_values("lines", ascending=False).head(6).index
fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=160)
order = by_cat.loc[top].sort_values("mean_generations").index
ax.barh(order, by_cat.loc[order, "mean_generations"], color=ACCENT, height=0.55)
for y, c in enumerate(order):
    ax.text(by_cat.loc[c, "mean_generations"] + 0.05, y, f'{by_cat.loc[c, "mean_generations"]:.1f}  '
            f'({by_cat.loc[c, "lines"]} lines)', va="center", color=MUTED, fontsize=9)
ax.set_xlabel("generations a memory line survives (mean over lines and seeds)")
ax.set_title("What is forgotten first", loc="left", color=INK)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "survival_by_category.png"); plt.close(fig)

# residual share by recording
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
r = by_rec.sort_values("residual_share")
ax.barh([f"{a} · {b}" for a, b in zip(r.rec, r.sound_type)], r.residual_share, color=MUTED, height=0.6)
ax.axvline(frags.residual.mean(), color=ACCENT, lw=1.5)
ax.text(frags.residual.mean() + 0.01, len(r) - 0.6, f"archive {frags.residual.mean():.0%}", color=ACCENT, fontsize=9)
ax.set_xlim(0, 1); ax.set_xlabel("share of fragments in the residual")
ax.set_title("What the machine could not understand, by recording", loc="left", color=INK)
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "residual_by_recording.png"); plt.close(fig)

# ---- summary
n0 = int(alive.iloc[0, 0])
g1 = alive.loc[1]
lines = [
    "# Results summary", "",
    f"- Fragments: {len(frags)} × 6 s from {frags.rec.nunique()} recordings.",
    f"- Residual: {frags.residual.sum()} fragments ({frags.residual.mean():.0%}) — "
    f"nothing found {frags.nothing_found.sum()}, doubt {frags.doubt.sum()}.",
    f"- Memory lines at generation 0: {n0}.",
    f"- Seeds: {len(runs)} ({', '.join(map(str, sorted(runs)))}).",
    f"- After generation 1: {g1.mean():.0f} lines on average (min {g1.min()}, max {g1.max()}).",
    "- Memory empty at generation: " + ", ".join(
        f"seed {s} → {g}" if g is not None else f"seed {s} → not empty after {G} ({int(alive[s].iloc[-1])} line left)"
        for s, g in sorted(empty_at.items())) + ".",
    "", "## Survival by category (generations, mean over lines and seeds)", "",
    by_cat.to_markdown(),
]
(RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
