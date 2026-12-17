"""Render a two-voice dialogue with Whisper-checked takes.

  .venv\\Scripts\\python.exe tools\\render_dialogue.py dialogue.json out.wav who=voice [who=voice ...] [--tries 3]

dialogue.json = [{"who": "girl", "text": "...", "tone": "normal", "check": "(optional text for the Whisper check)",
                  "gap": 0.35}]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caramel_torch import SAMPLE_RATE, CaramelEngine  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from render_verified import wer  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tries = int(sys.argv[sys.argv.index("--tries") + 1]) if "--tries" in sys.argv else 3
    if "--tries" in sys.argv:
        args.remove(str(tries))
    lines, out = json.load(open(args[0], encoding="utf-8")), Path(args[1])
    cast = dict(a.split("=", 1) for a in args[2:])
    eng = CaramelEngine()
    asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
    work = out.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    parts, report = [], []
    for i, l in enumerate(lines):
        best = None
        for t in range(tries):
            p = (work / f"{i:02d}_{l['who']}_t{t}.wav").resolve()
            eng.generate(l["text"], voice=cast[l["who"]], style=l.get("tone", "normal"), seed=697 + 1000 * t, output=p)
            y = sf.read(str(p), dtype="float32")[0]
            heard = " ".join(s.text.strip() for s in asr.transcribe(resample_poly(y, 1, 3).astype(np.float32),
                                                                     language="en", beam_size=5)[0])
            w = wer(l.get("check", l["text"]), heard)
            if best is None or w < best[0]:
                best = (w, y, heard)
            if w == 0:
                break
        parts += [best[1], np.zeros(int(l.get("gap", 0.35) * SAMPLE_RATE), np.float32)]
        report.append({"i": i, "who": l["who"], "wer": round(best[0], 3), "heard": best[2]})
        print(f"{i:02d} {l['who']:5s} wer {best[0]:.2f} | {best[2]}", flush=True)
    sf.write(str(out), np.concatenate(parts[:-1]), SAMPLE_RATE, subtype="PCM_24")
    json.dump(report, open(work / "report.json", "w", encoding="utf-8"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
