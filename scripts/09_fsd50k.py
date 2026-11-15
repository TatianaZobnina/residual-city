"""Step 8 — the same machine on FSD50K: thousands of sounds with human labels.

FSD50K (Fonseca et al., TASLP 2022): Freesound clips labelled by people with classes of the AudioSet ontology.
We use the evaluation split (best-verified labels). Download it from https://zenodo.org/records/4060432
(FSD50K.eval_audio.zip + .z01, FSD50K.ground_truth.zip) and unpack into data/fsd50k/.

Differences from the city archive, by design:
  - one ear only: the clips are judged by the same 16 kHz ear as the loop (Machine.hear), so the
    "two ears" caveat of the archive does not apply;
  - one 6 s window per clip (the centre of clips ≥ 6 s);
  - the decay loop runs on a subsample of memory lines balanced over the human-labelled branch.

python scripts/09_fsd50k.py prepare          → out/fsd/clips.csv, waves16.npy
python scripts/09_fsd50k.py hear             → out/fsd/fragments.csv, emb.npy, ldm_clap.npy, noise20.csv
python scripts/09_fsd50k.py loop --seed=N    → out/fsd/decay/seedN/lines.csv
python scripts/09_fsd50k.py oracle --seed=N  → out/fsd/oracle_seedN.csv
python scripts/09_fsd50k.py analyze          → results/fsd50k/*
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.categories import category  # noqa: E402
from residual_city.config import DATA, OUT, RESULTS, SR  # noqa: E402

FSD = DATA / "fsd50k"
O = OUT / "fsd"
O.mkdir(parents=True, exist_ok=True)
RF = RESULTS / "fsd50k"
SEC = 6.0
N = int(SEC * SR)
MAX_LINES, PER_BRANCH = 900, 80
GENS, BATCH = 25, 16


def arg(name, default):
    return next((type(default)(a.split("=", 1)[1]) for a in sys.argv if a.startswith(f"--{name}=")), default)


def ontology():
    o = {x["id"]: x for x in json.load(open(DATA / "audioset_ontology.json"))}
    parent = {c: p for p in o for c in o[p]["child_ids"]}

    def path(m):
        out = []
        while m is not None:
            out.append(m)
            m = parent.get(m)
        return out[::-1]                       # root … leaf
    return o, path


# ------------------------------------------------------------------------------------------------- prepare
def prepare():
    import soundfile as sf
    import torch
    import torchaudio
    gt = pd.read_csv(next(FSD.rglob("eval.csv")))
    audio_dir = next(p for p in FSD.rglob("FSD50K.eval_audio") if p.is_dir())
    o, path = ontology()
    rows, waves = [], []
    for r in gt.itertuples():
        f = audio_dir / f"{r.fname}.wav"
        info = sf.info(f)
        if info.duration < SEC:
            continue
        sr = info.samplerate
        start = int((info.frames - SEC * sr) / 2)
        w, _ = sf.read(f, start=start, frames=int(SEC * sr), dtype="float32", always_2d=True)
        w = torchaudio.functional.resample(torch.from_numpy(w.mean(1)), sr, SR).numpy()[:N]
        if np.abs(w).max() < 1e-4:
            continue                                                  # digital silence
        mids = [m for m in r.mids.split(",") if m in o]
        anc = {a for m in mids for a in path(m)[:-1]}
        leaves = [m for m in mids if m not in anc] or mids
        p = path(leaves[0])
        rows.append(dict(fname=r.fname, duration=round(info.duration, 2), human=r.labels, mids=",".join(mids),
                         human_leaf=o[leaves[0]]["name"], human_top=o[p[0]]["name"],
                         human_branch=o[p[1]]["name"] if len(p) > 1 else o[p[0]]["name"]))
        waves.append(w)
    clips = pd.DataFrame(rows)
    clips.to_csv(O / "clips.csv", index=False)
    np.save(O / "waves16.npy", np.stack(waves).astype(np.float32))
    print(f"{len(clips)} of {len(gt)} clips are ≥ {SEC:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- hear
def hear():
    from residual_city.generator import LdmEar
    from residual_city.machine import Machine
    clips = pd.read_csv(O / "clips.csv")
    w = np.load(O / "waves16.npy", mmap_mode="r")
    m = Machine()
    o, path = ontology()
    name2id = {x["name"]: i for i, x in o.items()}
    rows, emb, noise_rows = [], [], []
    g = np.random.default_rng(0)
    for k in range(0, len(clips), BATCH):
        b = np.asarray(w[k:k + BATCH], dtype=np.float32)
        h = m.hear(b)
        emb.append(h["ib"])
        for j in range(len(b)):
            rows.append(dict(top_ast=h["top"][j][0], top_clap=h["top"][j][1], top_ib=h["top"][j][2],
                             ast_conf=float(h["ast_conf"][j]), recognized=bool(h["recognized"][j]),
                             nothing_found=bool(h["nothing"][j]), doubt=bool(h["doubt"][j])))
        p = (b ** 2).mean(1, keepdims=True)                           # the same clips with white noise, 20 dB SNR
        hn = m.hear(b + g.standard_normal(b.shape).astype(np.float32) * np.sqrt(p / 100))
        noise_rows += [dict(recognized=bool(hn["recognized"][j]), top_ast=hn["top"][j][0]) for j in range(len(b))]
        if k % (BATCH * 20) == 0:
            print(f"heard {k + len(b)}/{len(clips)}", flush=True)
    f = pd.concat([clips, pd.DataFrame(rows)], axis=1)
    f["residual"] = ~f.recognized
    # the machine agrees with people if its AST label lies on the path of a human label (more general or more specific)
    agree = []
    for t, mids in zip(f.top_ast, f.mids):
        human = set(str(mids).split(","))
        on_path = {a for m in human for a in path(m)}
        ast_path = set(path(name2id[t])) if t in name2id else set()
        agree.append(name2id.get(t) in on_path or bool(human & ast_path))
    f["machine_agrees"] = agree
    f.to_csv(O / "fragments.csv", index=False)
    np.save(O / "emb.npy", np.concatenate(emb))
    pd.DataFrame(noise_rows).to_csv(O / "noise20.csv", index=False)
    print("AudioLDM-CLAP vectors for the bridge…", flush=True)
    np.save(O / "ldm_clap.npy", LdmEar()(np.asarray(w, dtype=np.float32), SR))
    print(f"recognised {f.recognized.mean():.0%}, residual {f.residual.mean():.0%}", flush=True)


# ------------------------------------------------------------------------------------------------- loop
def memory_lines():
    """Recognised clips, balanced over the human-labelled branch (fixed, independent of the seed)."""
    f = pd.read_csv(O / "fragments.csv")
    r = f[f.recognized]
    pick = (r.groupby("human_branch", group_keys=False)
             .apply(lambda d: d.sample(min(len(d), PER_BRANCH), random_state=0)))
    if len(pick) > MAX_LINES:
        pick = pick.sample(MAX_LINES, random_state=0)
    return f, np.sort(pick.index.to_numpy())


def loop(seed, oracle=False):
    from residual_city.generator import Bridge, generate, load_audioldm
    from residual_city.machine import Machine
    f, lines0 = memory_lines()
    ib0, ldm = np.load(O / "emb.npy"), np.load(O / "ldm_clap.npy")
    bridge = Bridge(ib0, ldm)
    machine, pipe = Machine(), load_audioldm()
    if oracle:   # generation 1 from the true AudioLDM-CLAP vector, same noise as the loop
        out = []
        for k in range(0, len(lines0), BATCH):
            b = lines0[k:k + BATCH]
            h = machine.hear(generate(pipe, ldm[b], [seed * 10_000_000 + 100_000 + int(i) for i in b]))
            out += [dict(line=int(i), recognized=bool(h["recognized"][j]), top_ast=h["top"][j][0])
                    for j, i in enumerate(b)]
        pd.DataFrame(out).to_csv(O / f"oracle_seed{seed}.csv", index=False)
        return
    D = O / "decay" / f"seed{seed}"
    D.mkdir(parents=True, exist_ok=True)
    rows = [dict(gen=0, line=int(i), recognized=True, nothing=False, top_ast=f.top_ast[i], top_clap=f.top_clap[i],
                 top_ib=f.top_ib[i], ast_conf=f.ast_conf[i], cos_origin=1.0) for i in lines0]
    alive = {int(i): ib0[i] for i in lines0}
    origin = dict(alive)
    print(len(lines0), "memory lines, seed", seed, flush=True)
    for g in range(1, GENS + 1):
        ids = list(alive)
        if not ids:
            break
        new = {}
        for k in range(0, len(ids), BATCH):
            b = ids[k:k + BATCH]
            h = machine.hear(generate(pipe, bridge(np.stack([alive[i] for i in b])),
                                      [seed * 10_000_000 + g * 100_000 + i for i in b]))
            for j, i in enumerate(b):
                rows.append(dict(gen=g, line=i, recognized=bool(h["recognized"][j]), nothing=bool(h["nothing"][j]),
                                 top_ast=h["top"][j][0], top_clap=h["top"][j][1], top_ib=h["top"][j][2],
                                 ast_conf=float(h["ast_conf"][j]), cos_origin=float(h["ib"][j] @ origin[i])))
                if h["recognized"][j]:
                    new[i] = h["ib"][j]
        alive = new
        pd.DataFrame(rows).to_csv(D / "lines.csv", index=False)
        print(f"seed {seed} generation {g}: {len(new)}/{len(ids)} recognised", flush=True)


# ------------------------------------------------------------------------------------------------- analyze
def analyze():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    INK, MUTED, ACCENT = "#1f2328", "#6e7781", "#1f6feb"
    RF.mkdir(parents=True, exist_ok=True)
    f, lines0 = memory_lines()
    nz = pd.read_csv(O / "noise20.csv")
    md = ["# FSD50K", "",
          f"- Clips ≥ 6 s from the evaluation split: {len(f)}.",
          f"- Residual (one 16 kHz ear): {f.residual.mean():.0%} — nothing found {f.nothing_found.mean():.0%}, "
          f"doubt {f.doubt.mean():.0%}.",
          f"- Recognised clips whose AST label is the human label or one of its ancestors/descendants on the "
          f"human path: {f[f.recognized].machine_agrees.mean():.0%}.", ""]

    # 1. residual by what people heard
    by = f.groupby("human_branch").agg(clips=("fname", "size"), residual=("residual", "mean"))
    rec = f[f.recognized]
    by["recognised_but_other"] = (~rec.machine_agrees).groupby(rec.human_branch).mean()
    kept = nz.recognized.to_numpy() & f.recognized.to_numpy()
    by["kept_under_noise"] = pd.Series(kept).groupby(f.human_branch.to_numpy()).sum() / f.recognized.groupby(f.human_branch).sum()
    by = by.query("clips >= 20").sort_values("residual", ascending=False).round(2)
    by.to_csv(RF / "residual_by_human_branch.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=160)
    r = by.sort_values("residual")
    ax.barh([f"{n}  ({c})" for n, c in zip(r.index, r.clips)], r.residual, color=MUTED, height=0.6)
    ax.axvline(f.residual.mean(), color=ACCENT, lw=1.5)
    ax.text(f.residual.mean() + 0.01, len(r) - 0.6, f"all clips {f.residual.mean():.0%}", color=ACCENT, fontsize=9)
    ax.set_xlim(0, 1); ax.set_xlabel("share of clips in the residual")
    ax.set_title("FSD50K: what the machine cannot hear, by what people heard", loc="left", color=INK, fontsize=10)
    ax.tick_params(axis="y", labelsize=8.5); ax.grid(axis="x", color="#e6e6e6")
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_residual.png"); plt.close(fig)
    md += ["## What the machine cannot hear, by what people heard", "",
           "Branches of the AudioSet ontology with ≥ 20 clips. *recognised_but_other*: recognised, but as something "
           "off the human label's path. *kept_under_noise*: share of recognised clips still recognised with white "
           "noise at 20 dB.", "", by.to_markdown(), ""]

    # 2. decay
    runs = {int(p.parent.name[4:]): pd.read_csv(p) for p in sorted((O / "decay").glob("seed*/lines.csv"))}
    if runs:
        G = max(int(t.gen.max()) for t in runs.values())
        alive = pd.DataFrame({s: t[t.recognized].groupby("gen").line.nunique().reindex(range(G + 1), fill_value=0)
                              for s, t in runs.items()})
        alive.to_csv(RF / "alive_by_generation.csv")
        surv = []
        for s, t in runs.items():
            last = t[t.recognized].groupby("line").gen.max()
            surv.append(pd.DataFrame(dict(seed=s, line=last.index, survived=last.values)))
        surv = pd.concat(surv, ignore_index=True)
        surv["human_branch"] = f.human_branch.loc[surv.line].to_numpy()
        surv["category"] = f.top_ast.loc[surv.line].map(category).to_numpy()
        sb = (surv.groupby("human_branch").survived.agg(lines="size", mean="mean")
              .assign(lines=lambda d: (d.lines / len(runs)).round().astype(int))
              .sort_values("mean", ascending=False).round(2))
        sb.to_csv(RF / "survival_by_human_branch.csv")
        # diversity and the share of the dominant kind of sound
        def eff(lbl):
            p = pd.Series(lbl).value_counts(normalize=True).to_numpy()
            return float(np.exp(-(p * np.log(p)).sum()))
        rng = np.random.default_rng(0)
        div = []
        for s, t in runs.items():
            base = t[t.gen == 0].top_ast.to_numpy()
            for g, d in t[t.recognized].groupby("gen"):
                div.append(dict(seed=s, gen=g, lines=len(d), effective=eff(d.top_ast),
                                baseline=np.mean([eff(rng.choice(base, len(d), replace=False)) for _ in range(200)]),
                                birds=(d.top_ast.map(category) == "birds").mean(),
                                top_label=d.top_ast.value_counts().index[0]))
        div = pd.DataFrame(div)
        div.to_csv(RF / "diversity.csv", index=False)
        dm = div.groupby("gen")[["lines", "effective", "baseline", "birds"]].mean().round(2)
        g1 = alive.loc[1] / alive.loc[0]
        empty = {s: (int(alive.index[alive[s] == 0].min()) if (alive[s] == 0).any() else None) for s in alive}
        md += ["## Decay", "",
               f"- Memory lines: {len(lines0)} (≤ {PER_BRANCH} per human branch), seeds {sorted(runs)}.",
               f"- Kept after generation 1: {g1.mean():.0%} (min {g1.min():.0%}, max {g1.max():.0%}).",
               "- Memory empty at generation: " + ", ".join(f"seed {s} → {e if e is not None else f'>{G}'}"
                                                           for s, e in empty.items()) + ".", "",
               "Survival by human branch (generations, mean over lines and seeds):", "", sb.to_markdown(), "",
               "Diversity (effective number of AST classes among recognised sounds), against random subsets of the original memory of the same size (baseline), and share of birds:", "",
               dm.head(13).to_markdown(), "",
               "Most frequent label among recognised sounds, by generation (seed 0): " +
               ", ".join(f"{r.gen}: {r.top_label}" for r in div[div.seed == min(runs)].head(8).itertuples()), ""]
        oracle = sorted(O.glob("oracle_seed*.csv"))
        if oracle:
            orc = pd.concat([pd.read_csv(p) for p in oracle])
            loop1 = pd.concat([runs[int(p.stem[11:])].query("gen == 1") for p in oracle if int(p.stem[11:]) in runs])
            md += [f"Oracle (generation 1 from the true AudioLDM-CLAP vector): recognised {orc.recognized.mean():.0%}, "
                   f"through the bridge {loop1.recognized.mean():.0%}.", ""]

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=160)
        m, lo, hi = alive.mean(axis=1), alive.min(axis=1), alive.max(axis=1)
        a1.fill_between(alive.index, lo, hi, color=ACCENT, alpha=0.15, lw=0)
        a1.plot(alive.index, m, color=ACCENT, lw=2, marker="o", ms=3)
        a1.set_xlabel("generation"); a1.set_ylabel("memory lines still recognised")
        a1.set_title("FSD50K: memory empties by itself", loc="left", color=INK, fontsize=10); a1.grid(color="#e6e6e6")
        p = div[div.gen <= 12].groupby("gen")
        a2.plot(p.baseline.mean().index, p.baseline.mean(), color=MUTED, lw=2, marker="o", ms=3,
                label="random subset of the original memory")
        a2.plot(p.effective.mean().index, p.effective.mean(), color=ACCENT, lw=2, marker="o", ms=3,
                label="generated memory")
        a2.legend(frameon=False, fontsize=8.5)
        a2.set_xlabel("generation"); a2.set_ylabel("effective number of classes")
        a2.set_title("…and narrows", loc="left", color=INK, fontsize=10); a2.grid(color="#e6e6e6")
        fig.tight_layout(); fig.savefig(RESULTS / "figures" / "fsd50k_decay.png"); plt.close(fig)

    (RF / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "hear":
        hear()
    elif cmd == "loop":
        loop(arg("seed", 0))
    elif cmd == "oracle":
        loop(arg("seed", 0), oracle=True)
    elif cmd == "analyze":
        analyze()
