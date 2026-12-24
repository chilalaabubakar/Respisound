"""Single-clip latency with one thread on one CPU core (optionally with a CPU-time quota).

Same timing code as measure_latency.py; only the output folder and the feature source change, so
the committed laptop results are not overwritten. This emulates a constrained machine; it is NOT a
measurement on low-cost clinic hardware, for which measure_latency.py should be run on the device.

Usage: OMP_NUM_THREADS=1 taskset -c 0 python latency_onecore.py <audio_root> <f30.npy> <out_dir>
(for a quota, start it inside a cgroup with cpu.max set, e.g. "1250 5000" for a quarter of a core)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C  # noqa: E402
import measure_latency as L  # noqa: E402

torch.set_num_threads(1)
audio, f30, out = sys.argv[1], np.load(sys.argv[2]), Path(sys.argv[3])
C.RESULTS = out; out.mkdir(parents=True, exist_ok=True)
L.features = lambda spec, m: f30
sys.argv = ["measure_latency.py", "--audio-root", audio]
L.main()
