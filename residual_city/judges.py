"""Three judges and the definition of the residual.

Each fragment is judged over the 527 AudioSet classes by three independent models:
  AST   — trained on AudioSet (multi-label, sigmoid);
  CLAP  — zero-shot, audio vs. "the sound of <label>";
  ImageBind — zero-shot through its own text encoder, the same space the memory lives in.

Residual = the parts of a recording where the machine found nothing it is able to find,
or strongly doubts what it found:
  nothing — no informative AudioSet class above T_FOUND for AST;
  doubt   — the three top labels fall into different branches of the AudioSet ontology,
            or AST confidence is below T_SURE and the judges are not unanimous.
"""
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification, ClapModel, ClapProcessor

from .config import DATA, DEVICE, FRAG_SEC
from .perception import embed_text

AST_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
CLAP_NAME = "laion/clap-htsat-unfused"

# what the machine "can find" are AudioSet classes; noise and room-tone classes do not count as a finding
NOISE = {"Noise", "White noise", "Pink noise", "Environmental noise", "Static", "Hum", "Mains hum",
         "Silence", "Inside, small room", "Inside, large room or hall", "Outside, urban or manmade",
         "Outside, rural or natural", "Reverberation", "Echo"}
T_FOUND = 0.10   # AST: a class is found if sigmoid > T_FOUND
T_SURE = 0.25    # AST: a confident finding


def prompts(labels):
    return [f"the sound of {l.lower()}" for l in labels]


def branches(labels):
    """Second-level node of the AudioSet ontology for every class."""
    o = {x["id"]: x for x in json.load(open(DATA / "audioset_ontology.json"))}
    parent = {c: p for p in o for c in o[p]["child_ids"]}
    by_name = {x["name"]: i for i, x in o.items()}
    out = []
    for l in labels:
        path, n = [], by_name[l]
        while n is not None:
            path.append(n)
            n = parent.get(n)
        out.append(o[path[-2]]["name"] if len(path) > 1 else o[path[-1]]["name"])
    return np.array(out)


def judge(p_ast, p_clap, p_ib, labels, branch=None, t_found=T_FOUND, t_sure=T_SURE, agree=2):
    """Three probability matrices (n × 527) → top labels and residual flags.

    t_found, t_sure and agree (2 = two of three judges in one branch, 3 = all three) default to the
    values of the installation; they are parameters only for the sensitivity analysis.
    """
    informative = np.array([l not in NOISE for l in labels])
    branch = branches(labels) if branch is None else branch
    a = p_ast * informative
    top = np.stack([a.argmax(1), (p_clap * informative).argmax(1), (p_ib * informative).argmax(1)], 1)
    b = branch[top]
    unanimous = (b[:, 0] == b[:, 1]) & (b[:, 1] == b[:, 2])
    consensus = ((b[:, 0] == b[:, 1]) | (b[:, 0] == b[:, 2]) | (b[:, 1] == b[:, 2])) if agree == 2 else unanimous
    nothing = a.max(1) <= t_found
    doubt = ~nothing & (~consensus | ((a.max(1) < t_sure) & ~unanimous))
    return dict(top=[[labels[k] for k in r] for r in top], ast_conf=a.max(1), consensus=consensus,
                unanimous=unanimous, nothing=nothing, doubt=doubt, recognized=~(nothing | doubt))


# ---- judging the archive (batch, from files)

@torch.no_grad()
def run_ast(waves16):
    fe = ASTFeatureExtractor.from_pretrained(AST_NAME)
    m = ASTForAudioClassification.from_pretrained(AST_NAME).to(DEVICE).eval()
    probs = []
    for i in range(0, len(waves16), 32):
        x = fe(list(waves16[i:i + 32]), sampling_rate=16000, return_tensors="pt").to(DEVICE)
        probs.append(torch.sigmoid(m(**x).logits).cpu())
    return torch.cat(probs).numpy(), [m.config.id2label[i] for i in range(m.config.num_labels)]


def _features(x):
    return x if torch.is_tensor(x) else x.pooler_output


@torch.no_grad()
def run_clap(labels, waves48):
    proc, m = ClapProcessor.from_pretrained(CLAP_NAME), ClapModel.from_pretrained(CLAP_NAME).to(DEVICE).eval()
    t = proc(text=prompts(labels), return_tensors="pt", padding=True).to(DEVICE)
    te = torch.nn.functional.normalize(_features(m.get_text_features(**t)), dim=-1)
    probs = []
    for i in range(0, len(waves48), 16):
        a = proc(audio=list(waves48[i:i + 16]), sampling_rate=48000, return_tensors="pt").to(DEVICE)
        ae = torch.nn.functional.normalize(_features(m.get_audio_features(**a)), dim=-1)
        probs.append(torch.softmax(100 * ae @ te.T, -1).cpu())
    return torch.cat(probs).numpy()


def run_imagebind(model, labels, audio_emb):
    te = embed_text(model, prompts(labels))
    logits = 100 * audio_emb @ te.T
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def waves48(frags):
    """The same fragments at 48 kHz (mono mix), for CLAP."""
    cache, out = {}, []
    n = int(FRAG_SEC * 48000)
    for r in frags.itertuples():
        if r.rec not in cache:
            w, _ = sf.read(DATA / "wav48" / f"{r.rec}.wav", dtype="float32")
            cache[r.rec] = w.mean(1) if w.ndim == 2 else w
        s = int(r.start * 48000)
        out.append(cache[r.rec][s:s + n])
    return np.stack(out)


def classify(frags, j):
    """Add judgement columns and the residual flag to the fragment table."""
    labels = [str(l) for l in j["labels"]]
    r = judge(j["ast"], j["clap"], j["ib"], labels)
    frags = frags.copy()
    for k, name in enumerate(["ast", "clap", "ib"]):
        frags[f"top_{name}"] = [t[k] for t in r["top"]]
    frags["ast_conf"] = r["ast_conf"]
    frags["consensus"] = r["consensus"]
    frags["unanimous"] = r["unanimous"]
    frags["nothing_found"] = r["nothing"]
    frags["doubt"] = r["doubt"]
    frags["residual"] = r["nothing"] | r["doubt"]
    return frags
