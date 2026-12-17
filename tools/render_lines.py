"""Voice a script one line per take with caramel_torch, then join the lines with short gaps.

  .venv\\Scripts\\python.exe tools\\render_lines.py lines.txt out_dir voice tone [gap_s] [best_of]

Writes out_dir/<voice>_<tone>/NN.wav, out_dir/<voice>_<tone>.wav (joined) and a clips.json for check_clips.py.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caramel_torch import SAMPLE_RATE, CaramelEngine  # noqa: E402


def main():
    lines_file, out_dir, voice, tone = sys.argv[1:5]
    gap = float(sys.argv[5]) if len(sys.argv) > 5 else 0.35
    best_of = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    lines = [l.strip() for l in Path(lines_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    tag = f"{voice.replace('caramel-2-', '')}_{tone}"
    d = Path(out_dir) / tag
    d.mkdir(parents=True, exist_ok=True)
    eng = CaramelEngine()
    parts, clips, t_all = [], [], time.perf_counter()
    for i, text in enumerate(lines):
        p, dur, took = eng.generate(text, voice=voice, style=tone, output=(d / f"{i:02d}.wav").resolve(),
                                    best_of=best_of)
        print(f"{tag} {i:02d} {dur:5.2f}s audio in {took:5.2f}s {eng.last_info}", flush=True)
        y, _ = sf.read(str(p), dtype="float32")
        parts += [y, np.zeros(int(gap * SAMPLE_RATE), np.float32)]
        clips.append({"file": str(p), "text": text})
    joined = Path(out_dir) / f"{tag}.wav"
    sf.write(str(joined), np.concatenate(parts[:-1]), SAMPLE_RATE, subtype="PCM_24")
    json.dump(clips, open(d / "clips.json", "w", encoding="utf-8"), indent=1)
    print(f"joined -> {joined} total {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
