"""Unpack ICBHI 2017 WAV files from the CoughMamba/icbhi parquet copy and build a recording manifest.
Filenames follow the official ICBHI scheme: PID_RecIdx_ChestLoc_Mode_Device.wav
Usage: python -I unpack.py <parquet_dir> <wav_out_dir> <manifest_csv>"""
import hashlib, io, re, sys
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq, soundfile as sf

pq_dir, out_dir, man = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
NAMES = ["Asthma","Bronchiectasis","Bronchiolitis","COPD","Healthy","LRTI","Pneumonia","URTI"]
PAT = re.compile(r"^(\d{3})_(\w+?)_(Tc|Al|Ar|Pl|Pr|Ll|Lr)_(sc|mc)_(AKGC417L|LittC2SE|Litt3200|Meditron)\.wav$")
rows = []
for f in sorted(pq_dir.glob("*.parquet")):
    pf = pq.ParquetFile(f)
    for g in range(pf.metadata.num_row_groups):
        for r in pf.read_row_group(g, columns=["audio", "label"]).to_pylist():
            name = r["audio"]["path"]; data = r["audio"]["bytes"]
            m = PAT.match(name)
            if not m: raise SystemExit(f"unexpected filename: {name!r}")
            if data[:4] != b"RIFF": raise SystemExit(f"not a WAV file: {name}")
            (out_dir / name).write_bytes(data)
            info = sf.info(io.BytesIO(data))
            rows.append(dict(file_id=name, pid=m.group(1), rec=m.group(2), chest=m.group(3), mode=m.group(4),
                             device=m.group(5), label=NAMES[r["label"]], native_sr=info.samplerate,
                             n_channels=info.channels, duration_s=round(info.frames / info.samplerate, 3),
                             subtype=info.subtype, md5=hashlib.md5(data).hexdigest()))
df = pd.DataFrame(rows)
df.to_csv(man, index=False)
print("recordings:", len(df), "| unique files:", df.file_id.nunique(), "| patients:", df.pid.nunique())
print("total hours:", round(df.duration_s.sum() / 3600, 2))
print("diagnoses per patient (must be 1):", df.groupby("pid").label.nunique().max())
pat = df.groupby("pid").label.first().value_counts()
print("patients per class:", pat.to_dict())
print("recordings per class:", df.label.value_counts().to_dict())
print("devices:", df.device.value_counts().to_dict())
print("native sample rates:", df.native_sr.value_counts().to_dict(), "| channels:", df.n_channels.value_counts().to_dict())
print("duration s (min/median/max):", df.duration_s.min(), df.duration_s.median(), df.duration_s.max())
print("exact duplicate files:", int(df.md5.duplicated().sum()))
