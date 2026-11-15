"""The whole machine as one ear: hears (ImageBind), judges (AST, CLAP, ImageBind), decides what to keep.

The same ear is used for the archive and for the sound the machine generates itself.
"""
import numpy as np
import torch
import torchaudio
from transformers import ASTFeatureExtractor, ASTForAudioClassification, ClapModel, ClapProcessor

from .config import DEVICE
from .judges import AST_NAME, CLAP_NAME, _features, branches, judge, prompts
from .perception import embed_audio, embed_text, load_imagebind


class Machine:
    def __init__(self):
        self.ib = load_imagebind()
        self.ast_fe = ASTFeatureExtractor.from_pretrained(AST_NAME)
        self.ast = ASTForAudioClassification.from_pretrained(AST_NAME).to(DEVICE).eval()
        self.labels = [self.ast.config.id2label[i] for i in range(self.ast.config.num_labels)]
        self.clap_proc = ClapProcessor.from_pretrained(CLAP_NAME)
        self.clap = ClapModel.from_pretrained(CLAP_NAME).to(DEVICE).eval()
        # AudioSet class names are the vocabulary of recognition (never of generation)
        with torch.no_grad():
            t = self.clap_proc(text=prompts(self.labels), return_tensors="pt", padding=True).to(DEVICE)
            self.clap_text = torch.nn.functional.normalize(_features(self.clap.get_text_features(**t)), dim=-1)
        self.ib_text = torch.tensor(embed_text(self.ib, prompts(self.labels)), device=DEVICE)
        self.branch = branches(self.labels)
        self.up = torchaudio.transforms.Resample(16000, 48000)

    @torch.no_grad()
    def hear(self, waves16):
        """waves16: (n, samples) at 16 kHz → ImageBind vectors and the judgement for every wave."""
        waves16 = np.asarray(waves16, dtype=np.float32)
        ib = embed_audio(self.ib, waves16)
        x = self.ast_fe(list(waves16), sampling_rate=16000, return_tensors="pt").to(DEVICE)
        p_ast = torch.sigmoid(self.ast(**x).logits).cpu().numpy()
        w48 = self.up(torch.from_numpy(waves16)).numpy()
        a = self.clap_proc(audio=list(w48), sampling_rate=48000, return_tensors="pt").to(DEVICE)
        ce = torch.nn.functional.normalize(_features(self.clap.get_audio_features(**a)), dim=-1)
        p_clap = torch.softmax(100 * ce @ self.clap_text.T, -1).cpu().numpy()
        p_ib = torch.softmax(100 * torch.tensor(ib, device=DEVICE) @ self.ib_text.T, -1).cpu().numpy()
        return dict(ib=ib, **judge(p_ast, p_clap, p_ib, self.labels, self.branch))
