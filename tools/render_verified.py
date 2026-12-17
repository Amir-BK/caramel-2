"""Voice lines with caramel_torch and keep, per line, the take Whisper hears best.

  .venv\\Scripts\\python.exe tools\\render_verified.py lines.json out_dir voice tone [tries] [gap_s]

lines.json = [{"id": "hook", "text": "..."}]  (text already respelled for the voice)
Each try is one best-of-4 generate with a new seed; stops early on a perfect transcript.
Writes out_dir/<voice>_<tone>/<id>.wav, a joined <voice>_<tone>.wav and report.json.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caramel_torch import SAMPLE_RATE, CaramelEngine  # noqa: E402  (imports torch first: CUDA DLLs)
from faster_whisper import WhisperModel  # noqa: E402

DIGITS = "zero one two three four five six seven eight nine".split()


def norm(s):
    s = s.lower().replace("-", " ").replace("%", " percent")
    s = re.sub(r"\b([a-h])([1-8])\b", lambda m: f"{m.group(1)} {DIGITS[int(m.group(2))]}", s)
    s = re.sub(r"\b(\d)\b", lambda m: DIGITS[int(m.group(1))], s)
    return re.findall(r"[a-z']+", s)


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


def main():
    lines = json.load(open(sys.argv[1], encoding="utf-8"))
    out_dir, voice, tone = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    tries = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    gap = float(sys.argv[6]) if len(sys.argv) > 6 else 0.4
    ref_text = lambda l: l.get("check", l["text"])
    tag = f"{voice.replace('caramel-2-', '')}_{tone}"
    d = out_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    eng = CaramelEngine()
    asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
    parts, report, t0 = [], [], time.perf_counter()
    for l in lines:
        best = None
        for t in range(tries):
            seed = 697 + 1000 * t
            p = (d / f"{l['id']}_s{seed}.wav").resolve()
            eng.generate(l["text"], voice=voice, style=tone, seed=seed, output=p)
            y16 = resample_poly(sf.read(str(p), dtype="float32")[0], 1, 3).astype(np.float32)  # 48k -> 16k
            heard = " ".join(s.text.strip() for s in asr.transcribe(y16, language="en", beam_size=5)[0])
            w = wer(ref_text(l), heard)
            print(f"{tag} {l['id']} seed {seed} wer {w:.3f} | {heard}", flush=True)
            if best is None or w < best[0]:
                best = (w, p, seed, heard)
            if w == 0:
                break
        y, _ = sf.read(str(best[1]), dtype="float32")
        sf.write(str(d / f"{l['id']}.wav"), y, SAMPLE_RATE, subtype="PCM_24")
        parts += [y, np.zeros(int(gap * SAMPLE_RATE), np.float32)]
        report.append({"id": l["id"], "seed": best[2], "wer": round(best[0], 3), "heard": best[3]})
    sf.write(str(out_dir / f"{tag}.wav"), np.concatenate(parts[:-1]), SAMPLE_RATE, subtype="PCM_24")
    json.dump(report, open(d / "report.json", "w", encoding="utf-8"), indent=1)
    print(f"done {tag} in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
