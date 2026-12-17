"""VoxCPM2 helpers for making Caramel-2 voices. Run with the tts_eval venv (has voxcpm):

  ..\\.venv\\Scripts\\python.exe tools\\voxcpm_ref.py design out.wav "<voice description>" "<text to read>" [seed]
  ..\\.venv\\Scripts\\python.exe tools\\voxcpm_ref.py encode ref.wav ref_feat.npy

design: VoxCPM2 "voice design" (no reference audio, the voice comes from the description).
encode: VoxCPM2's AudioVAE encoder -> latent patches [T, 4, 64] (Caramel's vocoder is this VAE's decoder).
"""
import sys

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
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
