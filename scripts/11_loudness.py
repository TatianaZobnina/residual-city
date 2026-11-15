"""Step 11 — is quietness a cause of the residual, or only a correlate?

Every window is scaled to the same RMS level (TARGET dBFS; the gain is limited so that the peak stays below 0.99)
and heard again by the same machine. Scaling changes only the absolute level: the sound, its noise floor and its
signal-to-noise ratio stay the same. If quiet sounds stop falling into the residual, level itself is a cause.

Runs on FSD50K (out/fsd) and on the city archive (out/), both heard by the 16 kHz ear of the loop.

python scripts/11_loudness.py  → out/fsd/loudness.csv, out/loudness_city.csv, results/loudness.md, results/figures/loudness.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import OUT, RESULTS  # noqa: E402

TARGET = -23.0
BATCH = 16


def normalise(w):
    rms = np.sqrt((w ** 2).mean(1, keepdims=True)) + 1e-12
    gain = 10 ** (TARGET / 20) / rms
    gain = np.minimum(gain, 0.99 / (np.abs(w).max(1, keepdims=True) + 1e-12))
    out = (w * gain).astype(np.float32)
    return out, 20 * np.log10(rms[:, 0]), 20 * np.log10(np.sqrt((out ** 2).mean(1)) + 1e-12)


def hear_all(machine, waves, both):
    rows = []
    for k in range(0, len(waves), BATCH):
        w = np.asarray(waves[k:k + BATCH], dtype=np.float32)
        n, lvl, lvl_new = normalise(w)
        for name, x in ([("original", w)] if both else []) + [("normalised", n)]:
            h = machine.hear(x)
            rows += [dict(i=k + j, condition=name, level_db=lvl[j], level_after_db=lvl_new[j],
                          recognized=bool(h["recognized"][j]), nothing=bool(h["nothing"][j]), top_ast=h["top"][j][0])
                     for j in range(len(x))]
        if k % (BATCH * 40) == 0:
            print(f"{k + len(w)}/{len(waves)}", flush=True)
    return pd.DataFrame(rows)


ff, fc = OUT / "fsd" / "loudness.csv", OUT / "loudness_city.csv"
if not (ff.exists() and fc.exists()):
    from residual_city.machine import Machine
    m = Machine()
    if not fc.exists():   # the city archive: original and normalised, both through the 16 kHz ear
        hear_all(m, np.load(OUT / "waves16.npy"), both=True).to_csv(fc, index=False)
    if not ff.exists():   # FSD50K was already heard by this ear (fragments.csv): only the normalised version
        hear_all(m, np.load(OUT / "fsd" / "waves16.npy", mmap_mode="r"), both=False).to_csv(ff, index=False)

# ------------------------------------------------------------------------------------------------- analysis
f = pd.read_csv(OUT / "fsd" / "fragments.csv")
L = pd.read_csv(ff).set_index("i")
f["level_db"] = L.level_db.to_numpy()
f["res_norm"] = ~L.recognized.to_numpy()
f["reached"] = (L.level_after_db > TARGET - 1).to_numpy()
f = f[f.groupby("human_branch").fname.transform("size") >= 20].reset_index(drop=True)
f["level_fifth"] = pd.qcut(f.level_db.rank(method="first"), 5, labels=["quietest", "2", "3", "4", "loudest"])

md = ["# Is quietness a cause?", "",
      f"Every 6 s window scaled to {TARGET:.0f} dBFS RMS (peak ≤ 0.99) and heard again by the same 16 kHz ear.", "",
      "## FSD50K", "",
      f"- Residual: {f.residual.mean():.1%} as recorded → {f.res_norm.mean():.1%} at equal level.",
      f"- Windows that reached the target level: {f.reached.mean():.0%} (the rest are limited by their peaks).",
      f"- Changed verdict: {(f.residual != f.res_norm).mean():.0%} of clips "
      f"(residual → recognised {(f.residual & ~f.res_norm).mean():.1%}, "
      f"recognised → residual {(~f.residual & f.res_norm).mean():.1%}).", ""]
by_l = f.groupby("level_fifth", observed=True).agg(level_db=("level_db", "median"), as_recorded=("residual", "mean"),
                                                   equal_level=("res_norm", "mean")).round(3)
md += ["By original level:", "", by_l.to_markdown(), ""]


def level_or(res):
    """Odds ratio of the residual per 1 SD of the *original* level, within kinds of sound."""
    Xb = OneHotEncoder(sparse_output=False).fit_transform(f[["human_branch"]])
    z = ((f.level_db - f.level_db.mean()) / f.level_db.std()).to_numpy()[:, None]
    return float(np.exp(LogisticRegression(max_iter=2000, C=1e4).fit(np.hstack([Xb, z]), res).coef_[0][-1]))


rng = np.random.default_rng(0)
ors = {}
for name, col in [("as recorded", "residual"), ("equal level", "res_norm")]:
    pt = level_or(f[col].to_numpy().astype(int))
    ors[name] = pt
md += ["Odds ratio of the residual per 1 SD of original level, within kinds of sound: " +
       ", ".join(f"{k} {v:.2f}" for k, v in ors.items()) + ".", ""]
by_b = (f.groupby("human_branch").agg(clips=("fname", "size"), level_db=("level_db", "median"),
                                      as_recorded=("residual", "mean"), equal_level=("res_norm", "mean"))
        .assign(change=lambda d: d.equal_level - d.as_recorded).sort_values("as_recorded", ascending=False).round(3))
by_b.to_csv(RESULTS / "fsd50k" / "loudness_by_branch.csv")
md += ["By kind of sound:", "", by_b.to_markdown(), ""]

c = pd.read_csv(fc)
frags = pd.read_csv(OUT / "fragments.csv")
cc = c.pivot(index="i", columns="condition", values="recognized")
lv = c[c.condition == "original"].set_index("i").level_db
city = pd.DataFrame({"sound_type": frags.sound_type, "level_db": lv, "orig": ~cc.original.astype(bool),
                     "norm": ~cc.normalised.astype(bool)})
cb = (city.groupby("sound_type").agg(fragments=("level_db", "size"), level_db=("level_db", "median"),
                                     as_recorded=("orig", "mean"), equal_level=("norm", "mean"))
      .sort_values("as_recorded", ascending=False).round(3))
md += ["## City archive (16 kHz ear for both)", "",
       f"- Residual: {city.orig.mean():.1%} as recorded → {city.norm.mean():.1%} at equal level.", "",
       cb.to_markdown(), ""]
(RESULTS / "loudness.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=160, gridspec_kw={"width_ratios": [1, 1.6]})
x = np.arange(len(by_l))
a1.bar(x - 0.18, by_l.as_recorded * 100, 0.36, color="#6e7781", label="as recorded")
a1.bar(x + 0.18, by_l.equal_level * 100, 0.36, color="#1f6feb", label=f"all at {TARGET:.0f} dBFS")
a1.set_xticks(x, by_l.index); a1.set_xlabel("original level (fifths of clips)")
a1.set_ylabel("% of clips in the residual"); a1.legend(frameon=False, fontsize=8.5)
a1.set_title("FSD50K, by original level", loc="left", color="#1f2328", fontsize=10)
top = by_b.head(8).index.tolist() + by_b.tail(4).index.tolist()
b = by_b.loc[top]
y = np.arange(len(b))[::-1]
a2.barh(y + 0.18, b.as_recorded * 100, 0.36, color="#6e7781")
a2.barh(y - 0.18, b.equal_level * 100, 0.36, color="#1f6feb")
a2.set_yticks(y, [f"{n}  ({lv:.0f} dB)" for n, lv in zip(b.index, b.level_db)], fontsize=8.5)
a2.set_xlabel("% of clips in the residual")
a2.set_title("FSD50K, by kind of sound (median level)", loc="left", color="#1f2328", fontsize=10)
for a in (a1, a2):
    a.grid(axis="x" if a is a2 else "y", color="#e6e6e6"); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "loudness.png"); plt.close(fig)
