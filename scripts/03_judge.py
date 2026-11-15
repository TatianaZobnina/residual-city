"""Step 2 — three judges and the residual.

python scripts/03_judge.py             → out/judgements.npz (slow: runs AST, CLAP, ImageBind)
python scripts/03_judge.py --classify  → out/fragments.csv with residual flags (fast, from judgements.npz)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import OUT  # noqa: E402
from residual_city.judges import classify, run_ast, run_clap, run_imagebind, waves48  # noqa: E402
from residual_city.perception import load_imagebind  # noqa: E402

frags = pd.read_csv(OUT / "fragments.csv")

if "--classify" not in sys.argv:
    p_ast, labels = run_ast(np.load(OUT / "waves16.npy"))
    p_clap = run_clap(labels, waves48(frags))
    p_ib = run_imagebind(load_imagebind(), labels, np.load(OUT / "emb.npy"))
    np.savez(OUT / "judgements.npz", ast=p_ast, clap=p_clap, ib=p_ib, labels=np.array(labels))

frags = classify(frags, np.load(OUT / "judgements.npz"))
frags.to_csv(OUT / "fragments.csv", index=False)
print(f"nothing found: {frags.nothing_found.sum()}, doubt: {frags.doubt.sum()}, "
      f"residual: {frags.residual.sum()} of {len(frags)} ({frags.residual.mean():.0%})")
