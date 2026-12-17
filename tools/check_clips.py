"""Check generated clips without listening: Whisper transcript + WER, median F0, wpm, LUFS.

Run with the tts_local venv (has faster-whisper + librosa):
  ..\\..\\tts_local\\.venv\\Scripts\\python.exe tools\\check_clips.py clips.json
clips.json = [{"file": "...wav", "text": "..."}]
"""
import json
import re
import sys

import torch  # noqa: F401  (loads the CUDA DLLs faster-whisper needs)
import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from faster_whisper import WhisperModel


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower().replace("-", " "))


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


def main():
    clips = json.load(open(sys.argv[1], encoding="utf-8"))
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    out = []
    for c in clips:
        y, sr = sf.read(c["file"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        segs, _ = model.transcribe(c["file"], language="en", beam_size=5)
        hyp = " ".join(s.text.strip() for s in segs)
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        f0, vf, _ = librosa.pyin(y16, fmin=60, fmax=400, sr=16000)
        f0 = f0[vf] if vf.any() else np.array([np.nan])
        dur = len(y) / sr
        ref = re.sub(r"<p:\d+>", " ", c["text"])
        r = {"file": c["file"].split("\\")[-1].split("/")[-1], "dur_s": round(dur, 2),
             "wer": round(wer(ref, hyp), 3), "wpm": round(len(words(ref)) / dur * 60),
             "f0_med": round(float(np.nanmedian(f0)), 1),
             "lufs": round(float(pyln.Meter(sr).integrated_loudness(y)), 1), "heard": hyp}
        print(json.dumps(r, ensure_ascii=False), flush=True)
        out.append(r)
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
