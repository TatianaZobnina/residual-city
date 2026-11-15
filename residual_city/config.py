"""Paths and constants shared by the pipeline.

Directories can be overridden with environment variables:
RC_DATA (input metadata and audio), RC_OUT (intermediate files), RC_CHECKPOINTS (model weights).
"""
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("RC_DATA", ROOT / "data"))
OUT = Path(os.environ.get("RC_OUT", ROOT / "out"))
CHECKPOINTS = Path(os.environ.get("RC_CHECKPOINTS", ROOT / "checkpoints"))
RESULTS = ROOT / "results"

SR = 16000              # sample rate of the perception models
FRAG_SEC = 6.0          # one fragment = the unit the machine hears, recognises or not
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

for d in (OUT, CHECKPOINTS):
    d.mkdir(parents=True, exist_ok=True)
