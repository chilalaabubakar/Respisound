"""Frozen embeddings of every 6 s clip from two AudioSet-pretrained encoders (post hoc).

  panns  CNN14 16 kHz (Kong et al., 2020), as in icbhi/panns_embed.py, 2048-d
  ast    Audio Spectrogram Transformer (Gong et al., 2021), MIT/ast-finetuned-audioset-10-10-0.4593:
         128-bin Kaldi fbank with the checkpoint's own mean/SD, time positional embeddings cut to
         the 6 s input as in the original code, mean of the class and distillation tokens, 768-d

Usage: python -I embed.py <panns|ast> <checkpoint> <addv2|icbhi> <repo>/experiments <audio> <out.npy>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

enc, ckpt, corpus, exp, audio, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
torch.set_num_threads(2)
sys.path[:0] = [str(exp), str(exp / "aaai27/icbhi")]
from extract_features import load16k  # noqa: E402

N = 96_000
if corpus == "addv2":
    from common import audio_paths, load_manifest
    items = [(p, 0) for p in audio_paths(load_manifest(), audio)]
else:
    c = pd.read_csv(exp / "aaai27/icbhi/clips_with_folds.csv")
    items = [(str(audio / f), k) for f, k in zip(c.file_id, c.clip_idx)]

if enc == "panns":
    from panns_embed import Cnn14_16k
    model = Cnn14_16k(); st = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st.get("model", st), strict=True); model.eval()
    embed = lambda w: model(torch.from_numpy(w))[0]
else:
    import torchaudio
    from transformers import ASTModel
    model = ASTModel.from_pretrained(ckpt).eval()
    MEAN, SD, T = -4.2677393, 4.5689974, 598
    nt, nf = (T - 16) // 10 + 1, 12
    pe = model.embeddings.position_embeddings.data
    full = (pe.shape[1] - 2) // nf
    grid = pe[:, 2:].reshape(1, nf, full, -1)
    s = (full - nt) // 2  # centre crop in time, as in the official AST code
    model.embeddings.position_embeddings = torch.nn.Parameter(
        torch.cat([pe[:, :2], grid[:, :, s:s + nt].reshape(1, nf * nt, -1)], 1))

    def embed(w):
        fb = [torchaudio.compliance.kaldi.fbank(torch.from_numpy(x - x.mean())[None], htk_compat=True, sample_frequency=16000,
              use_energy=False, window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)[:T] for x in w]
        with torch.autocast("cpu", torch.bfloat16):
            h = model((torch.stack(fb) - MEAN) / (2 * SD)).last_hidden_state
        return h[:, :2].float().mean(1)

E, cache, buf, t0 = [], (None, None), [], time.time()
with torch.no_grad():
    for i, (p, k) in enumerate(items):
        if cache[0] != p: cache = (p, load16k(p))
        x = cache[1][k * N:(k + 1) * N]; buf.append(np.pad(x, (0, N - len(x))))
        if len(buf) == 8 or i == len(items) - 1:
            E.append(embed(np.stack(buf)).numpy()); buf = []
        if i % 200 == 199: print(f"{i + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
E = np.concatenate(E); assert len(E) == len(items) and np.isfinite(E).all()
np.save(out, E); print("saved", E.shape)
