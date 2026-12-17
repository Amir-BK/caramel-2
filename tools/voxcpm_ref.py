"""VoxCPM2 helpers for making Caramel-2 voices. Run with the tts_eval venv (has voxcpm):

  ..\\.venv\\Scripts\\python.exe tools\\voxcpm_ref.py design out.wav "<voice description>" "<text to read>" [seed]
  ..\\.venv\\Scripts\\python.exe tools\\voxcpm_ref.py encode ref.wav ref_feat.npy

design: VoxCPM2 "voice design" (no reference audio, the voice comes from the description).
encode: VoxCPM2's AudioVAE encoder -> latent patches [T, 4, 64] (Caramel's vocoder is this VAE's decoder).
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM


def load():
    return VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)


def main():
    cmd = sys.argv[1]
    m = load()
    if cmd == "design":
        out, desc, text = sys.argv[2:5]
        if len(sys.argv) > 5:
            torch.manual_seed(int(sys.argv[5]))
        wav = m.generate(text=f"({desc}){text}", cfg_value=2.0, inference_timesteps=10)
        sf.write(out, wav, m.tts_model.sample_rate)
        print(f"designed {out} {len(wav) / m.tts_model.sample_rate:.2f}s")
    elif cmd == "encode":
        src, out = sys.argv[2:4]
        with torch.inference_mode():
            feat = m.tts_model._encode_wav(src, trim_silence_vad=True)
        np.save(out, feat.float().numpy())
        print(f"encoded {src} -> {out} {tuple(feat.shape)}")
    elif cmd == "design-many":
        # design-many chars.json out_dir n_takes steps : every character x n seeds
        chars, out_dir, n, steps = json.load(open(sys.argv[2], encoding="utf-8")), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        for c in chars:
            d = out_dir / c["name"]
            d.mkdir(parents=True, exist_ok=True)
            for k in range(n):
                f = d / f"take{k}.wav"
                if f.exists():
                    continue
                torch.manual_seed(1000 + k)
                wav = m.generate(text=f"({c['desc']}){c['ref_text']}", cfg_value=2.0, inference_timesteps=steps)
                sf.write(str(f), wav, m.tts_model.sample_rate)
                print(f"{c['name']} take{k} {len(wav) / m.tts_model.sample_rate:.2f}s", flush=True)
    elif cmd == "encode-many":
        # encode-many file_list.txt : each line "in.wav<TAB>out.npy"
        for line in open(sys.argv[2], encoding="utf-8").read().splitlines():
            src, out = line.split("\t")
            with torch.inference_mode():
                feat = m.tts_model._encode_wav(src, trim_silence_vad=True)
            np.save(out, feat.float().numpy())
            print(f"encoded {src} {tuple(feat.shape)}", flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
