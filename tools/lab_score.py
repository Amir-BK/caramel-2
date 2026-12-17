"""Score voice takes without listening, and pick the cleanest per character.

  .venv\\Scripts\\python.exe tools\\lab_score.py pick  lab\\characters.json lab\\takes lab\\picks.json
  .venv\\Scripts\\python.exe tools\\lab_score.py files clips.json out.json      (clips.json = [{"file","text"}])

Metrics (on 16 kHz audio, which is all the VoxCPM2 encoder sees):
  wer       Whisper large-v3 word error rate against the intended text
  hnr       median voiced harmonicity (autocorrelation peak, 0..1; higher = cleaner, less breathy/scratchy)
  fry       share of voiced frames with pitch under 79 Hz (creak)
  flat      median spectral flatness of voiced frames (higher = noisier, "scratchy")
  floor_db  quietest-frame level relative to loud frames (lower = cleaner background)
  f0        median pitch (Hz)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch  # noqa: F401  (CUDA DLLs for faster-whisper)
from faster_whisper import WhisperModel
from scipy import signal
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_verified import wer  # noqa: E402

SR = 16000


def load16(path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def metrics(y):
    win, hop = int(0.03 * SR), int(0.01 * SR)
    band = signal.sosfilt(signal.butter(3, [80, 3400], btype="bandpass", fs=SR, output="sos"), y).astype(np.float32)
    n = (len(y) - win) // hop + 1
    fr = np.lib.stride_tricks.as_strided(band, (n, win), (band.strides[0] * hop, band.strides[0]))
    raw = np.lib.stride_tricks.as_strided(y, (n, win), (y.strides[0] * hop, y.strides[0]))
    rms = np.sqrt((fr ** 2).mean(1)) + 1e-9
    p90 = np.percentile(rms, 90)
    voiced = rms > 0.25 * p90
    v = fr[voiced] - fr[voiced].mean(1, keepdims=True)
    spec = np.fft.rfft(v, 4096, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, 4096, axis=1)
    lo, hi = SR // 400, SR // 65
    r = ac[:, lo:hi] / (ac[:, :1] + 1e-9)
    hnr = float(np.median(r.max(1)))
    lag = r.argmax(1) + lo
    fry = float(np.mean(lag > SR // 79))
    f0 = float(np.median(SR / lag))
    ps = np.abs(np.fft.rfft(raw[voiced] * np.hanning(win), axis=1)) ** 2 + 1e-12
    flat = float(np.median(np.exp(np.log(ps).mean(1)) / ps.mean(1)))
    rraw = np.sqrt((raw ** 2).mean(1)) + 1e-9
    floor_db = float(20 * np.log10(np.percentile(rraw, 5) / np.percentile(rraw, 90)))
    return {"hnr": round(hnr, 3), "fry": round(fry, 3), "flat": round(flat, 4), "floor_db": round(floor_db, 1),
            "f0": round(f0, 1)}


def score_files(items, asr):
    out = []
    for it in items:
        y = load16(it["file"])
        heard = " ".join(s.text.strip() for s in asr.transcribe(y, language="en", beam_size=5)[0])
        m = metrics(y)
        m.update({"file": str(it["file"]), "wer": round(wer(it["text"], heard), 3), "dur": round(len(y) / SR, 2),
                  "heard": heard})
        out.append(m)
        print(json.dumps({k: m[k] for k in ("file", "wer", "hnr", "fry", "flat", "floor_db", "f0")}), flush=True)
    return out


def pick(rows, f0_range=None):
    """Rank-sum over cleanliness metrics; takes Whisper doesn't understand (or off-target pitch) are dropped first."""
    ok = [r for r in rows if r["wer"] <= 0.1] or rows
    if f0_range:
        ok = [r for r in ok if f0_range[0] <= r["f0"] <= f0_range[1]] or ok
    keys = [("hnr", -1), ("flat", 1), ("floor_db", 1), ("fry", 1), ("wer", 1)]
    ranks = np.zeros(len(ok))
    for k, sgn in keys:
        ranks += np.argsort(np.argsort([sgn * r[k] for r in ok]))
    return ok[int(np.argmin(ranks))]


def main():
    asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
    if sys.argv[1] == "pick":
        chars, takes, out = json.load(open(sys.argv[2], encoding="utf-8")), Path(sys.argv[3]), Path(sys.argv[4])
        res = json.load(open(out, encoding="utf-8")) if out.exists() else {}
        for c in chars:
            if c.get("skip"):
                continue
            files = sorted((takes / c["name"]).glob("take*.wav"))
            rows = score_files([{"file": f, "text": c["ref_text"]} for f in files], asr)
            best = pick(rows, c.get("f0_range"))
            res[c["name"]] = {"best": best["file"], "rows": rows}
            print(f"PICK {c['name']} -> {Path(best['file']).name}", flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    else:
        items = json.load(open(sys.argv[2], encoding="utf-8"))
        json.dump(score_files(items, asr), open(sys.argv[3], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
