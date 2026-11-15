"""Sound from a memory vector: AudioLDM conditioned on a CLAP audio vector. No text prompts anywhere.

Memory lives in ImageBind space. A ridge map, fitted on the archive fragments
(pairs ImageBind(fragment) → CLAP(fragment)), carries it into the CLAP space AudioLDM was trained on.
The unconditional branch of classifier-free guidance is a zero vector, not an empty prompt.
"""
import numpy as np
import torch
import torchaudio
from diffusers import AudioLDMPipeline

from .config import CHECKPOINTS, DEVICE

AUDIOLDM = "cvssp/audioldm"
AUDIOLDM_CKPT_REPO = "haoheliu/AudioLDM-S-Full"
GEN_SR = 16000


def extract_audioldm_clap():
    """Pull the CLAP audio encoder out of the original AudioLDM-S-Full checkpoint.

    The CLAP weights on the Hugging Face hub are a different space from the one AudioLDM was trained with;
    only the encoder stored inside the AudioLDM checkpoint produces vectors AudioLDM understands.
    """
    from huggingface_hub import hf_hub_download
    out = CHECKPOINTS / "audioldm_clap.pt"
    if out.exists():
        return out
    ck = hf_hub_download(AUDIOLDM_CKPT_REPO, "audioldm-s-full")
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    prefix = "cond_stage_model.model."
    torch.save({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}, out)
    return out


class LdmEar:
    """The audio half of AudioLDM's own CLAP — the space AudioLDM generates from."""

    def __init__(self):
        import laion_clap
        self.m = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-tiny", tmodel="roberta", device=DEVICE)
        self.m.model.load_state_dict(torch.load(extract_audioldm_clap(), map_location="cpu"), strict=False)
        self.m.eval()

    @torch.no_grad()
    def __call__(self, waves, sr, batch=16):
        w = torch.as_tensor(np.asarray(waves, dtype=np.float32))
        if sr != 48000:
            w = torchaudio.functional.resample(w, sr, 48000)
        out = [self.m.get_audio_embedding_from_data(x=w[i:i + batch].to(DEVICE), use_tensor=True).cpu()
               for i in range(0, len(w), batch)]
        return torch.nn.functional.normalize(torch.cat(out), dim=-1).numpy()


class Bridge:
    """Linear map ImageBind (1024) → AudioLDM-CLAP audio (512), ridge regression."""

    def __init__(self, ib, clap, alpha=1.0):
        from sklearn.linear_model import Ridge
        self.r = Ridge(alpha=alpha, fit_intercept=True).fit(ib, clap)

    def __call__(self, ib):
        c = self.r.predict(np.atleast_2d(ib))
        return c / np.linalg.norm(c, axis=1, keepdims=True)


def load_audioldm():
    pipe = AudioLDMPipeline.from_pretrained(AUDIOLDM, torch_dtype=torch.float32).to(DEVICE)  # fp16 on MPS gives NaN
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def generate(pipe, clap_vecs, seeds, seconds=6.0, steps=50, guidance=2.5):
    """One sound per CLAP vector, one torch generator per sound."""
    e = torch.tensor(np.atleast_2d(clap_vecs), dtype=torch.float32, device=DEVICE)
    gens = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds]
    out = pipe(prompt_embeds=e, negative_prompt_embeds=torch.zeros_like(e), num_inference_steps=steps,
               audio_length_in_s=seconds, guidance_scale=guidance, generator=gens)
    return out.audios[:, :int(seconds * GEN_SR)]
