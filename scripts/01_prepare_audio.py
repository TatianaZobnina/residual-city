"""Convert the recordings listed in data/recordings.csv to 16 kHz mono and 48 kHz stereo WAV,
and fetch the AudioSet ontology.

data/recordings.csv columns: id, file, sound_type   (file is relative to data/sounds/)

python scripts/01_prepare_audio.py
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from residual_city.config import DATA  # noqa: E402

ONTOLOGY = "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json"

(DATA / "wav16").mkdir(parents=True, exist_ok=True)
(DATA / "wav48").mkdir(parents=True, exist_ok=True)
if not (DATA / "audioset_ontology.json").exists():
    urllib.request.urlretrieve(ONTOLOGY, DATA / "audioset_ontology.json")

rec = pd.read_csv(DATA / "recordings.csv")
for r in rec.itertuples():
    src = DATA / "sounds" / r.file
    for sr, ch, d in [(48000, 2, "wav48"), (16000, 1, "wav16")]:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ar", str(sr), "-ac", str(ch),
                        str(DATA / d / f"{r.id}.wav")], check=True)
print(len(rec), "recordings converted")
