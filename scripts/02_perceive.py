"""Step 1 — perception: one ImageBind vector per 6-second fragment.

python scripts/02_perceive.py  → out/fragments.csv, out/waves16.npy, out/emb.npy
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import OUT  # noqa: E402
from residual_city.perception import embed_audio, fragments, load_imagebind  # noqa: E402

frags, waves = fragments()
frags.to_csv(OUT / "fragments.csv", index=False)
np.save(OUT / "waves16.npy", waves)
np.save(OUT / "emb.npy", embed_audio(load_imagebind(), waves))
print(len(frags), "fragments from", frags.rec.nunique(), "recordings")
