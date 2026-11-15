"""Step 4 — the decay loop. Decay is a hypothesis to test, not an effect to apply.

Generation 0 is every fragment the machine recognised in the archive; each one starts a memory line.
For every line and generation:
  memory vector (ImageBind) → sound (AudioLDM, no text) → the machine hears its own sound →
  recognised: what it heard becomes the memory of the next generation;
  not recognised: nothing is kept and the line ends.
Nothing is corrupted or deleted on purpose; the models are never changed.

python scripts/05_decay_loop.py [--seed=N] [--gens=25] [--lines=N] [--save-audio]  → out/decay/seedN/lines.csv
(--lines=N limits the run to the first N memory lines, for a quick check; results then go to out/decay/test/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import OUT  # noqa: E402
from residual_city.generator import Bridge, generate, load_audioldm  # noqa: E402
from residual_city.machine import Machine  # noqa: E402


def arg(name, default):
    return next((type(default)(a.split("=", 1)[1]) for a in sys.argv if a.startswith(f"--{name}=")), default)


SEED = arg("seed", 0)
GENS = arg("gens", 25)
LIMIT = arg("lines", 0)
SAVE_AUDIO = "--save-audio" in sys.argv
BATCH = 16
D = OUT / "decay" / ("test" if LIMIT else f"seed{SEED}")
D.mkdir(parents=True, exist_ok=True)

frags = pd.read_csv(OUT / "fragments.csv")
ib0 = np.load(OUT / "emb.npy")
bridge = Bridge(ib0, np.load(OUT / "ldm_clap.npy"))
lines0 = frags.index[~frags.residual].to_numpy()
if LIMIT:
    lines0 = lines0[:LIMIT]
print(len(lines0), "memory lines from", frags.loc[lines0, "rec"].nunique(), "recordings, seed", SEED, flush=True)

machine = Machine()
pipe = load_audioldm()

rows = [dict(gen=0, line=int(i), rec=frags.loc[i, "rec"], recognized=True, nothing=False,
             top_ast=frags.loc[i, "top_ast"], top_clap=frags.loc[i, "top_clap"], top_ib=frags.loc[i, "top_ib"],
             ast_conf=frags.loc[i, "ast_conf"], cos_origin=1.0) for i in lines0]
alive = {int(i): ib0[i] for i in lines0}     # line → current memory vector
origin = dict(alive)

for g in range(1, GENS + 1):
    ids = list(alive)
    if not ids:
        print(f"generation {g}: memory is empty", flush=True)
        break
    new = {}
    for k in range(0, len(ids), BATCH):
        b = ids[k:k + BATCH]
        seeds = [SEED * 10_000_000 + g * 100_000 + i for i in b]   # seed 0 reproduces the original run
        audio = generate(pipe, bridge(np.stack([alive[i] for i in b])), seeds)
        h = machine.hear(audio)
        for j, i in enumerate(b):
            rec = bool(h["recognized"][j])
            rows.append(dict(gen=g, line=i, rec=frags.loc[i, "rec"], recognized=rec, nothing=bool(h["nothing"][j]),
                             top_ast=h["top"][j][0], top_clap=h["top"][j][1], top_ib=h["top"][j][2],
                             ast_conf=float(h["ast_conf"][j]), cos_origin=float(h["ib"][j] @ origin[i])))
            if SAVE_AUDIO:
                (D / f"g{g:02d}").mkdir(exist_ok=True)
                sf.write(D / f"g{g:02d}" / f"{i}.wav", audio[j], 16000)
            if rec:
                new[i] = h["ib"][j]
    alive = new
    t = pd.DataFrame(rows)
    t.to_csv(D / "lines.csv", index=False)
    cur = t[t.gen == g]
    print(f"generation {g}: recognised {cur.recognized.sum()}/{len(cur)}, "
          f"AST confidence {cur.ast_conf.mean():.3f}, similarity to origin {cur.cos_origin.mean():.3f}", flush=True)
