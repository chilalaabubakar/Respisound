"""Frozen PANNs CNN14 (16 kHz, AudioSet-pretrained; Kong et al., 2020) embeddings for every clip.

Architecture follows Cnn14_16k in the official audioset_tagging_cnn code; the checkpoint is
loaded with strict=True, so any mismatch in layer names or shapes raises an error.
Each 6.0 s clip at 16 kHz is passed through the network in eval mode; the 2048-d output of
fc1 (the standard PANNs embedding) is saved.

Usage: python -I panns_embed.py <checkpoint.pth> <recordings_dir> <clips.csv> <out.npy>
"""
import sys

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool_size=(2, 2)):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class Cnn14_16k(nn.Module):
    def __init__(self, sample_rate=16000, window_size=512, hop_size=160, mel_bins=64, fmin=50, fmax=8000, classes_num=527):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size,
                                                 window="hann", center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax,
                                                 ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i+1}", ConvBlock(chans[i], chans[i + 1]))
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

    def forward(self, wav):
        x = self.logmel_extractor(self.spectrogram_extractor(wav))      # (B, 1, T, 64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, f"conv_block{i+1}")(x, pool_size=(2, 2) if i < 5 else (1, 1))
        x = torch.mean(x, dim=3)
        x = F.max_pool1d(x, 3, 1, 1) + F.avg_pool1d(x, 3, 1, 1)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        emb = F.relu_(self.fc1(x))
        return emb, torch.sigmoid(self.fc_audioset(emb))


def main():
    ckpt, rec_dir, clips_csv, out = sys.argv[1:5]
    torch.set_num_threads(4)
    model = Cnn14_16k()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    model.load_state_dict(state, strict=True)
    model.eval()
    clips = pd.read_csv(clips_csv)
    n = 96000
    embs, cache = [], {}
    with torch.no_grad():
        for i, r in enumerate(clips.itertuples()):
            if r.file_id not in cache:
                cache = {r.file_id: librosa.load(f"{rec_dir}/{r.file_id}", sr=16000, mono=True)[0].astype(np.float32)}
            seg = cache[r.file_id][r.clip_idx * n:(r.clip_idx + 1) * n]
            emb, _ = model(torch.from_numpy(seg).unsqueeze(0))
            embs.append(emb.squeeze(0).numpy())
            if i % 500 == 0:
                print(f"{i}/{len(clips)}", flush=True)
    np.save(out, np.stack(embs).astype(np.float32))
    print("saved", out, np.stack(embs).shape)


if __name__ == "__main__":
    main()
