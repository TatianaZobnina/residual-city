"""Step 9 — why are sounds of materials residual? Properties of the sound vs. what kind of sound it is.

For every FSD50K clip (the same central 6 s window the machine heard) we measure, with no model:
  hf_share     — share of energy above 8 kHz in the original 44.1 kHz audio: what a 16 kHz ear never hears;
  flatness     — spectral flatness (0 = tonal, 1 = white noise);
  harmonic     — share of energy in the harmonic part of a harmonic/percussive separation;
  peakiness    — share of energy in the loudest 10% of 50 ms frames (1 = a single short event, 0.1 = steady);
  level_db     — RMS level of the window, dBFS.
Then: do these properties predict the residual *within* a kind of sound (human-labelled ontology branch)?
If yes, the cause is (partly) in the sound and the way it is heard, not only in which classes the models know.

python scripts/10_acoustics.py  → out/fsd/acoustics.csv, results/fsd50k/acoustics.md, results/figures/fsd50k_acoustics.png
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import DATA, OUT, RESULTS, SR  # noqa: E402

O = OUT / "fsd"
RF = RESULTS / "fsd50k"
FEAT = ["hf_share", "flatness", "harmonic", "peakiness", "level_db"]
SEC = 6.0


def features(w44, sr44, w16):
    f, p = welch(w44, sr44, nperseg=4096)
    hf = p[f > 8000].sum() / max(p.sum(), 1e-20)
    flat = float(np.mean(librosa.feature.spectral_flatness(y=w44, n_fft=2048, hop_length=1024)))
    S = np.abs(librosa.stft(w16, n_fft=1024, hop_length=256)) ** 2
    H, P = librosa.decompose.hpss(S)
    harm = H.sum() / max(H.sum() + P.sum(), 1e-20)
    fr = librosa.util.frame(w16, frame_length=800, hop_length=800)          # 50 ms frames
    e = np.sort((fr ** 2).sum(0))[::-1]
    peak = e[:max(1, len(e) // 10)].sum() / max(e.sum(), 1e-20)
    lvl = 10 * np.log10(max(float((w16 ** 2).mean()), 1e-12))
    return dict(hf_share=hf, flatness=flat, harmonic=harm, peakiness=peak, level_db=lvl)


af = O / "acoustics.csv"
if not af.exists():
    clips = pd.read_csv(O / "clips.csv")
    w16 = np.load(O / "waves16.npy", mmap_mode="r")
    audio = next(p for p in (DATA / "fsd50k").rglob("FSD50K.eval_audio") if p.is_dir())
    rows = []
    for k, r in enumerate(clips.itertuples()):
        info = sf.info(audio / f"{r.fname}.wav")
        start = int((info.frames - SEC * info.samplerate) / 2)
        w, sr = sf.read(audio / f"{r.fname}.wav", start=start, frames=int(SEC * info.samplerate), dtype="float32",
                        always_2d=True)
        rows.append(dict(fname=r.fname, **features(w.mean(1), sr, np.asarray(w16[k], dtype=np.float32))))
        if k % 500 == 0:
            print(f"{k}/{len(clips)}", flush=True)
    pd.DataFrame(rows).to_csv(af, index=False)

f = pd.read_csv(O / "fragments.csv").merge(pd.read_csv(af), on="fname")
f = f[f.groupby("human_branch").fname.transform("size") >= 20].reset_index(drop=True)
y = f.residual.to_numpy().astype(int)
md = ["# Why are sounds of materials residual?", "",
      f"{len(f)} FSD50K clips in ontology branches with ≥ 20 clips. Features are measured on the same 6 s window "
      "the machine heard; hf_share on the original 44.1 kHz audio.", ""]

# 1. one feature at a time
q = []
for c in FEAT:
    r, p = spearmanr(f[c], y)
    bins = pd.qcut(f[c].rank(method="first"), 5, labels=False)
    rate = f.residual.groupby(bins).mean()
    q.append(dict(feature=c, spearman=round(r, 3), p=f"{p:.1e}", lowest_fifth=f"{rate.iloc[0]:.0%}",
                  highest_fifth=f"{rate.iloc[-1]:.0%}"))
md += ["## 1. Each property alone", "", "Residual share in the lowest and highest fifth of clips by each property:", "",
       pd.DataFrame(q).to_markdown(index=False), ""]

# 2. kind of sound vs. properties of the sound: cross-validated AUC
X_feat = StandardScaler().fit_transform(f[FEAT])
X_br = OneHotEncoder(sparse_output=False).fit_transform(f[["human_branch"]])
cv = StratifiedKFold(5, shuffle=True, random_state=0)
auc = {}
for name, X in [("kind of sound only (branch)", X_br), ("properties of the sound only", X_feat),
                ("both", np.hstack([X_br, X_feat]))]:
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), X, y, cv=cv, method="predict_proba")[:, 1]
    auc[name] = roc_auc_score(y, p)
md += ["## 2. What predicts the residual better? (5-fold cross-validated ROC AUC; 0.5 = chance)", "",
       pd.Series(auc).round(3).rename("AUC").to_markdown(), ""]

# 3. within a kind of sound: effect of each property, with branch fixed effects; bootstrap 95% intervals
def coefs(idx):
    m = LogisticRegression(max_iter=2000, C=1e4).fit(np.hstack([X_br[idx], X_feat[idx]]), y[idx])
    return m.coef_[0][-len(FEAT):]


rng = np.random.default_rng(0)
point = coefs(np.arange(len(f)))
boot = np.array([coefs(rng.integers(0, len(f), len(f))) for _ in range(300)])
within = pd.DataFrame({"odds ratio per 1 SD": np.exp(point), "ci_low": np.exp(np.quantile(boot, 0.025, 0)),
                       "ci_high": np.exp(np.quantile(boot, 0.975, 0))}, index=FEAT).round(2)
md += ["## 3. Within the same kind of sound", "",
       "Logistic regression with one intercept per ontology branch, so differences *between* kinds of sound are "
       "taken out. Odds ratio > 1: more of this property → more often residual, for sounds of the same kind.", "",
       within.to_markdown(), ""]

# 4. kinds of sound: their average properties
br = (f.groupby("human_branch")
       .agg(clips=("fname", "size"), residual=("residual", "mean"), **{c: (c, "median") for c in FEAT})
       .sort_values("residual", ascending=False))
br.to_csv(RF / "acoustics_by_branch.csv")
rho = {c: spearmanr(br[c], br.residual)[0] for c in FEAT}
md += ["## 4. Kinds of sound: median properties", "", br.round(3).to_markdown(), "",
       "Across branches, rank correlation of residual share with: " +
       ", ".join(f"{c} {v:+.2f}" for c, v in rho.items()) + ".", ""]
(RF / "acoustics.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# figure: residual share by fifth of each property
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, axes = plt.subplots(1, len(FEAT), figsize=(11, 2.8), dpi=160, sharey=True)
names = {"hf_share": "energy above 8 kHz", "flatness": "noisiness (flatness)", "harmonic": "harmonic share",
         "peakiness": "peakiness (short events)", "level_db": "level"}
for ax, c in zip(axes, FEAT):
    bins = pd.qcut(f[c].rank(method="first"), 5, labels=False)
    rate = f.residual.groupby(bins).mean()
    ax.bar(range(5), rate * 100, color="#1f6feb", width=0.65)
    ax.axhline(f.residual.mean() * 100, color="#6e7781", lw=1, ls="--")
    ax.set_xticks(range(5), ["low", "", "", "", "high"])
    ax.set_title(names[c], loc="left", color="#1f2328", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axes[0].set_ylabel("% of clips in the residual")
fig.suptitle("FSD50K: residual share by fifths of each acoustic property", x=0.01, ha="left", color="#1f2328")
fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_acoustics.png"); plt.close(fig)
