"""Step 7 — where is memory lost? Controls that separate the links of the chain.

The loop is: memory (ImageBind) → bridge → AudioLDM → three judges. A memory line can die because
  (a) the bridge carries it to the wrong place in AudioLDM's space,
  (b) AudioLDM cannot make that kind of sound recognisably,
  (c) the judges recognise that kind of sound only in a fragile way, whatever made it.

  bridge quality  — held-out cosine of the bridge, per category (no generation)                     → (a)
  oracle          — generation 1 again with the same seeds, but from the *true* AudioLDM-CLAP vector
                    of the original fragment instead of the bridged one                               → (a) vs (b)
  perturbations   — the original fragments with white noise (SNR 20 / 10 dB) and a 4 kHz low-pass,
                    judged by the same machine (no generation)                                         → (c)

python scripts/08_controls.py [--seeds=0] [--skip-oracle]  → out/controls/*.csv, results/controls/*, results/figures/controls.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.categories import category  # noqa: E402
from residual_city.config import OUT, RESULTS  # noqa: E402
from residual_city.generator import Bridge, generate, load_audioldm  # noqa: E402
from residual_city.machine import Machine  # noqa: E402

SEEDS = [int(x) for x in next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--seeds=")), "0").split(",")]
C = OUT / "controls"
C.mkdir(parents=True, exist_ok=True)
RC = RESULTS / "controls"
RC.mkdir(parents=True, exist_ok=True)
SHOW = ["birds", "insects", "voice", "water", "transport", "mechanisms, signals", "explosion, eruption"]
BATCH = 16

frags = pd.read_csv(OUT / "fragments.csv")
ib = np.load(OUT / "emb.npy")
ldm = np.load(OUT / "ldm_clap.npy")
lines0 = frags.index[~frags.residual].to_numpy()
cat0 = frags.top_ast.map(category)

# ---------------------------------------------------------------- (a) bridge quality per category, held-out recordings
recs = frags.rec.to_numpy()
ur = np.unique(recs)
cos = np.zeros(len(frags))
for tr, te in KFold(5, shuffle=True, random_state=0).split(ur):
    m = np.isin(recs, ur[tr])
    cos[~m] = (Bridge(ib[m], ldm[m])(ib[~m]) * ldm[~m]).sum(1)
bq = pd.Series(cos[lines0]).groupby(cat0.iloc[lines0].to_numpy()).mean().reindex(SHOW).round(3)


def judged(h, idx, extra):
    return pd.DataFrame(dict(line=idx, recognized=h["recognized"], nothing=h["nothing"],
                             top_ast=[t[0] for t in h["top"]], ast_conf=h["ast_conf"], **extra))


machine = Machine()

# ---------------------------------------------------------------- (c) perturbations of the originals
pf = C / "perturbations.csv"
if not pf.exists():
    w16 = np.load(OUT / "waves16.npy")[lines0].astype(np.float32)
    g = np.random.default_rng(0)

    def noise(w, snr):
        p = (w ** 2).mean(1, keepdims=True)
        return (w + g.standard_normal(w.shape).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))).astype(np.float32)

    def lowpass(w):
        return torchaudio.functional.lowpass_biquad(torch.from_numpy(w), 16000, 4000.0).numpy()

    out = []
    for name, f in [("original", lambda w: w), ("noise 20 dB", lambda w: noise(w, 20)),
                    ("noise 10 dB", lambda w: noise(w, 10)), ("low-pass 4 kHz", lowpass)]:
        for k in range(0, len(lines0), BATCH):
            b = lines0[k:k + BATCH]
            out.append(judged(machine.hear(f(w16[k:k + BATCH])), b, dict(condition=name)))
        print("perturbation", name, "done", flush=True)
    pd.concat(out).to_csv(pf, index=False)

# ---------------------------------------------------------------- (b) oracle generation 1
if "--skip-oracle" not in sys.argv:
    pipe = None
    for s in SEEDS:
        of = C / f"oracle_seed{s}.csv"
        if of.exists():
            continue
        pipe = pipe or load_audioldm()
        out = []
        for k in range(0, len(lines0), BATCH):
            b = lines0[k:k + BATCH]
            seeds = [s * 10_000_000 + 1 * 100_000 + int(i) for i in b]   # the same noise as generation 1 of the loop
            out.append(judged(machine.hear(generate(pipe, ldm[b], seeds)), b, dict(seed=s)))
            print(f"oracle seed {s}: {k + len(b)}/{len(lines0)}", flush=True)
        pd.concat(out).to_csv(of, index=False)

# ---------------------------------------------------------------- summary
def kept(d):
    """Share of lines recognised as the same category as the original fragment."""
    same = d.recognized & (d.top_ast.map(category).to_numpy() == cat0.loc[d.line].to_numpy())
    return pd.Series(same.to_numpy()).groupby(cat0.loc[d.line].to_numpy()).mean().reindex(SHOW)


tab = {"bridge cosine (held-out)": bq}
pert = pd.read_csv(pf)
tab["original, re-heard by the loop's ear"] = kept(pert[pert.condition == "original"])
for name in ["noise 20 dB", "noise 10 dB", "low-pass 4 kHz"]:
    tab[f"original + {name}"] = kept(pert[pert.condition == name])
oracle = [pd.read_csv(p) for p in sorted(C.glob("oracle_seed*.csv"))]
if oracle:
    o = pd.concat(oracle, ignore_index=True)
    used = sorted(o.seed.unique())
    tab["generated from true CLAP (oracle)"] = kept(o)
    loop = pd.concat([pd.read_csv(RESULTS / f"decay_lines_seed{s}.csv").query("gen == 1") for s in used], ignore_index=True)
    tab["generated through the bridge (loop)"] = kept(loop)
tab = pd.DataFrame(tab).round(2)
tab.insert(0, "lines", pd.Series(cat0.iloc[lines0].to_numpy()).value_counts().reindex(SHOW))
tab.to_csv(RC / "controls_by_category.csv")
txt = ["# Where is memory lost?", "",
       "Share of memory lines whose sound is recognised *as the same category* as the original fragment "
       "(first column: how well the bridge reproduces AudioLDM's own vector on held-out recordings). "
       "The loop's ear hears at 16 kHz, the generator's rate; the archive was first judged with CLAP at 48 kHz, "
       "so even the unchanged originals are not all re-recognised.", "",
       tab.to_markdown(), ""]
if oracle:
    txt.append(f"Oracle and loop columns: generation 1, seed(s) {', '.join(map(str, used))}, identical noise.")
(RC / "controls.md").write_text("\n".join(txt) + "\n")
print("\n".join(txt))

cols = [c for c in tab.columns if c not in ("lines", "bridge cosine (held-out)")]
colors = ["#d0d7de", "#9ecae1", "#6baed6", "#c6dbef", "#6e7781", "#1f6feb"][:len(cols)]
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
x = np.arange(len(SHOW))
w = 0.8 / len(cols)
for k, (c, col) in enumerate(zip(cols, colors)):
    ax.bar(x + (k - (len(cols) - 1) / 2) * w, tab[c] * 100, w, color=col, label=c)
ax.set_xticks(x, [s.replace(", ", ",\n") for s in SHOW], fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("% kept as the same category")
ax.set_title("Where is memory lost: hearing, generating, or the bridge?", loc="left", color="#1f2328")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.grid(axis="y", color="#e6e6e6")
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "controls.png"); plt.close(fig)
