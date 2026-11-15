"""Step 3 — the bridge from memory (ImageBind) to the generator (AudioLDM's CLAP).

Embeds every fragment with AudioLDM's own CLAP encoder and reports how well a ridge map
ImageBind → CLAP generalises to recordings it was not fitted on (5-fold split by recording).

python scripts/04_bridge.py  → out/ldm_clap.npy
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import OUT  # noqa: E402
from residual_city.generator import Bridge, LdmEar  # noqa: E402

frags = pd.read_csv(OUT / "fragments.csv")
ib = np.load(OUT / "emb.npy")
ldm = LdmEar()(np.load(OUT / "waves16.npy"), 16000)
np.save(OUT / "ldm_clap.npy", ldm)

recs = frags.rec.to_numpy()
ur = np.unique(recs)
cos = []
for tr, te in KFold(5, shuffle=True, random_state=0).split(ur):
    m = np.isin(recs, ur[tr])
    cos.append((Bridge(ib[m], ldm[m])(ib[~m]) * ldm[~m]).sum(1))
print("bridge ImageBind → AudioLDM-CLAP on held-out recordings: mean cosine", np.concatenate(cos).mean().round(3))
