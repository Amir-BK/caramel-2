"""Turn VoxCPM2 latent patches of a reference clip into a Caramel-2 voice (a cached KV prefix).

  .venv\\Scripts\\python.exe tools\\make_voice.py ref_feat.npy <voice-name>

Adds <voice-name>.bk/.bv/.rk/.rv/.vec to weights/voices_custom.safetensors (caramel_torch loads it).
The prefix is VoxCPM2's reference mode: [ref_audio_start=103, ref latent patches, ref_audio_end=104].
Only use a reference you own or have a licence for.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caramel_torch import WEIGHTS, CaramelEngine  # noqa: E402

CUSTOM = WEIGHTS / "voices_custom.safetensors"


@torch.inference_mode()
def build(eng: CaramelEngine, feat: np.ndarray):
    m, dev, dt = eng.model, eng.device, eng.dtype
    T = feat.shape[0]
    z = np.zeros((1,) + feat.shape[1:], np.float32)
    feats = torch.tensor(np.concatenate([z, feat, z]), device=dev, dtype=dt)[None]  # 1,T+2,4,64
    tokens = torch.tensor([[103] + [0] * T + [104]], device=dev)
    tm = torch.tensor([1] + [0] * T + [1], device=dev, dtype=dt)[None, :, None]
    fm = 1 - tm
    feat_emb = m.enc_to_lm_proj(m.feat_encoder(feats))
    comb = tm * m.base_lm.embed_tokens(tokens) + fm * feat_emb
    enc, kvs = m.base_lm(comb, causal=True)
    enc_q = m.fsq_layer(enc) * fm + enc * tm
    res_in = m.fusion_concat_proj(torch.cat([enc_q, fm * feat_emb], dim=-1))
    _, rkvs = m.residual_lm(res_in, causal=True)
    st = lambda kv, i: torch.stack([x[i] for x in kv]).to(torch.bfloat16).cpu().contiguous()
    flat = feat.reshape(-1, feat.shape[-1])
    n = np.linalg.norm(flat, axis=1)
    vec = flat[n >= np.percentile(n, 25)].mean(0)
    return {"bk": st(kvs, 0), "bv": st(kvs, 1), "rk": st(rkvs, 0), "rv": st(rkvs, 1),
            "vec": torch.tensor(vec / (np.linalg.norm(vec) + 1e-8), dtype=torch.float32)}


def main():
    feat_path, name = sys.argv[1], sys.argv[2]
    feat = np.load(feat_path).astype(np.float32)
    eng = CaramelEngine()
    v = build(eng, feat)
    store = load_file(str(CUSTOM)) if CUSTOM.exists() else {}
    store.update({f"{name}.{k}": t for k, t in v.items()})
    save_file(store, str(CUSTOM))
    print(f"voice {name}: {feat.shape[0]} patches ({feat.shape[0] * 0.16:.1f}s), prefix len {v['bk'].shape[3]} -> {CUSTOM}")


if __name__ == "__main__":
    main()
