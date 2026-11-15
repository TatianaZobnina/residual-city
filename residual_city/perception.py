"""Perception: the ImageBind audio encoder.

Every 6-second fragment becomes one 1024-d vector in ImageBind's joint space.
The model is used as is: no fine-tuning, no changes to its weights.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

from .config import CHECKPOINTS, DATA, DEVICE, FRAG_SEC, SR

CLIP_SEC = 2.0          # ImageBind listens to 2-second windows
CLIPS_PER_FRAG = 3      # three windows spread over the fragment
IMAGEBIND_URL = "https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth"


def load_imagebind():
    model = imagebind_model.imagebind_huge(pretrained=False)
    path = CHECKPOINTS / "imagebind_huge.pth"
    if not path.exists():
        torch.hub.download_url_to_file(IMAGEBIND_URL, str(path))
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval().to(DEVICE)


def fragments(recordings_csv=None):
    """Cut every recording into FRAG_SEC fragments. Returns (table, waves at 16 kHz)."""
    rec = pd.read_csv(recordings_csv or DATA / "recordings.csv")
    rows, waves = [], []
    n = int(FRAG_SEC * SR)
    for r in rec.itertuples():
        w, sr = sf.read(DATA / "wav16" / f"{r.id}.wav", dtype="float32")
        assert sr == SR, f"{r.id}: expected {SR} Hz, got {sr}"
        for k in range(len(w) // n):
            rows.append(dict(frag=len(rows), rec=r.id, start=k * FRAG_SEC, sound_type=r.sound_type))
            waves.append(w[k * n:(k + 1) * n])
    return pd.DataFrame(rows), np.stack(waves)


def melspec(clip):
    """Same as imagebind.data.waveform2melspec, with AudioSet normalisation."""
    wav = torch.from_numpy(clip)[None]
    wav = wav - wav.mean()
    fb = torchaudio.compliance.kaldi.fbank(
        wav, htk_compat=True, sample_frequency=SR, use_energy=False,
        window_type="hanning", num_mel_bins=128, dither=0.0,
        frame_length=25, frame_shift=10).T
    target = 204
    if fb.shape[1] < target:
        fb = torch.nn.functional.pad(fb, (0, target - fb.shape[1]))
    fb = fb[:, :target]
    return ((fb - (-4.268)) / 9.138)[None]  # (1, 128, 204)


def frag_input(wave):
    n = int(CLIP_SEC * SR)
    starts = np.linspace(0, len(wave) - n, CLIPS_PER_FRAG).astype(int)
    return torch.stack([melspec(wave[s:s + n]) for s in starts])  # (3, 1, 128, 204)


@torch.no_grad()
def embed_audio(model, waves, batch=32):
    out = []
    for i in range(0, len(waves), batch):
        x = torch.stack([frag_input(w) for w in waves[i:i + batch]]).to(DEVICE)
        e = model({ModalityType.AUDIO: x})[ModalityType.AUDIO]
        out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_text(model, texts):
    """Text side of ImageBind. Used only to name what the machine hears (zero-shot AudioSet labels),
    never to condition generation."""
    from imagebind import data
    cwd = os.getcwd()
    os.chdir(Path(data.__file__).parent.parent)  # the BPE vocabulary is resolved relative to the package
    try:
        t = data.load_and_transform_text(texts, DEVICE)
    finally:
        os.chdir(cwd)
    e = model({ModalityType.TEXT: t})[ModalityType.TEXT]
    return torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy()
