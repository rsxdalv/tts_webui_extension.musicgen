#!/usr/bin/env python
"""Check that a model generates identical audio whether its checkpoints come from the .bin files or from safetensors.

    python scripts/verify_generation.py facebook/musicgen-small
        compares audiocraft's own .bin loading with the extension's loader, which takes rsxdalv/musicgen-small-safetensors
        from the Hub (so run it after uploading, or it just compares .bin with .bin and says so)
    python scripts/verify_generation.py facebook/musicgen-small --local-repo converted/musicgen-small-safetensors
        serves that local folder as the safetensors repo, to test before uploading

Runs on the CPU with a fixed seed and a short duration; exits non-zero if the audio or the tokens differ.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from tts_webui_extension.musicgen import safetensors_loading as sl  # noqa: E402
from tts_webui_extension.musicgen.torch_attention import use_torch_attention_if_xformers_missing  # noqa: E402


def generate(model_id, prompt, seconds, seed):
    from audiocraft.models.audiogen import AudioGen
    from audiocraft.models.musicgen import MusicGen

    cls = AudioGen if "audiogen" in model_id else MusicGen
    model = cls.get_pretrained(model_id, device="cpu")
    model.set_generation_params(use_sampling=True, top_k=250, duration=seconds)
    torch.manual_seed(seed)
    out = model.generate([prompt], progress=False, **({} if cls is AudioGen else {"return_tokens": True}))
    wav, tokens = out if isinstance(out, tuple) else (out, None)
    return wav.detach().cpu(), None if tokens is None else tokens.detach().cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="e.g. facebook/musicgen-small")
    ap.add_argument("--local-repo", type=Path, help="folder served as the safetensors repo instead of the Hub")
    ap.add_argument("--prompt", default="calm piano melody")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    use_torch_attention_if_xformers_missing()
    sl.install()
    used = []
    real_load = sl.load_safetensors_ckpt

    def spy(*a, **kw):
        pkg = real_load(*a, **kw)
        used.append(pkg is not None)
        return pkg

    sl.load_safetensors_ckpt = spy
    if args.local_repo:
        sl._hf_hub_download = lambda repo_id, filename, **kw: str(args.local_repo / filename)

    os.environ[sl.DISABLE_ENV_VAR] = "1"
    wav_bin, tok_bin = generate(args.model, args.prompt, args.seconds, args.seed)
    assert used == [] or not any(used)
    os.environ.pop(sl.DISABLE_ENV_VAR)
    used.clear()
    wav_st, tok_st = generate(args.model, args.prompt, args.seconds, args.seed)

    print(f"checkpoints read from safetensors: {used} (LM, compression)")
    if not any(used):
        print("WARNING: no safetensors checkpoint was found, so this compared the .bin path with itself")
    same_wav = wav_bin.shape == wav_st.shape and torch.equal(wav_bin, wav_st)
    same_tok = (tok_bin is None and tok_st is None) or torch.equal(tok_bin, tok_st)
    print(f"audio {tuple(wav_bin.shape)}: identical={same_wav}   tokens: identical={same_tok}")
    sys.exit(0 if same_wav and same_tok and any(used) else 1)


if __name__ == "__main__":
    main()
