#!/usr/bin/env python
"""Convert audiocraft checkpoints (MusicGen, AudioGen, ...) from pickle `.bin` to safetensors + JSON, and optionally upload.

For every source it writes, in <out-dir>/<name>-safetensors/:
    state_dict.safetensors + state_dict.json                        (the language model)
    compression_state_dict.safetensors + compression_state_dict.json  (the audio codec)
    README.md                                                       (CC-BY-NC-4.0, attribution, link to the original repo)
and then re-reads each converted file and checks that every tensor is bit-identical to the original.

SOURCE is a Hugging Face repo id (`facebook/musicgen-small`, `facebook/audiogen-medium`, ...) or a local directory that holds
`state_dict.bin` and `compression_state_dict.bin`.

Examples
    python scripts/convert_to_safetensors.py facebook/musicgen-small facebook/audiogen-medium
    HF_TOKEN=hf_... python scripts/convert_to_safetensors.py facebook/musicgen-small --upload auto

--upload REPO_ID uploads to that repo (exactly one SOURCE); `--upload auto` uploads each SOURCE to its default repo,
rsxdalv/<name>-safetensors (the names the extension's loader looks for). The token is read from the HF_TOKEN environment
variable only. Nothing is uploaded unless --upload is given.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from tts_webui_extension.musicgen import safetensors_ckpt as ckpt  # noqa: E402
from tts_webui_extension.musicgen.safetensors_loading import (  # noqa: E402
    COMPRESSION_STEM,
    LM_STEM,
    SAFETENSORS_OWNER,
    SAFETENSORS_SUFFIX,
    SOURCE_OWNER,
    safetensors_repo_for,
)

STEMS = (LM_STEM, COMPRESSION_STEM)
LICENSE = "cc-by-nc-4.0"


def load_original(path: Path, trust_pickle: bool):
    """Read a .bin. weights_only=True first: it executes no pickled code, and audiocraft's checkpoints are plain dicts."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not trust_pickle:
            raise SystemExit(
                f"{path} cannot be read with weights_only=True ({type(e).__name__}: {e}).\n"
                "It needs full unpickling, which can run arbitrary code. If you trust the file, pass --trust-pickle."
            )
        return torch.load(path, map_location="cpu", weights_only=False)


def make_readme(source: str, repo_id: str, files: dict) -> str:
    name = source.split("/")[-1]
    listing = "\n".join(f"- `{k}`: {v}" for k, v in files.items())
    return f"""---
license: {LICENSE}
library_name: audiocraft
base_model: {source}
tags:
- safetensors
- audiocraft
- text-to-audio
---

# {name} (safetensors)

The weights of [{source}](https://huggingface.co/{source}) converted from audiocraft's pickle checkpoints
(`state_dict.bin`, `compression_state_dict.bin`) to [safetensors](https://github.com/huggingface/safetensors), so they can be
loaded without unpickling.

## Licence and attribution

- **Licence:** [Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)](https://creativecommons.org/licenses/by-nc/4.0/), the licence of the original model. No further restrictions are added.
- **Credit:** the model was created by Meta (FAIR) and released as [{source}](https://huggingface.co/{source}); see that page and <https://github.com/facebookresearch/audiocraft> for the paper, model card and training details.
- **This is an ADAPTATION:** converted from pickle (`state_dict.bin` / `compression_state_dict.bin`) to safetensors plus a JSON config; weights not retrained. Every tensor was reloaded after conversion and compared byte for byte with the original (same dtype, shape and bytes).
- **Non-commercial use only:** these weights may not be used for commercial purposes.
- **No warranty:** the files are provided "as is", without warranty of any kind, express or implied. The conversion author accepts no liability for their use.

## Files

{listing}

Each `.safetensors` file holds the tensors of the original checkpoint's `best_state`. Each `.json` file holds everything else the
original checkpoint carried (`xp.cfg`, the training configuration, as the original YAML string) and the original key order.

## Use

The [MusicGen extension for TTS WebUI](https://github.com/rsxdalv/tts_webui_extension.musicgen) loads these automatically
(and falls back to `{source}` when this repo is unavailable). By hand:

```python
from huggingface_hub import hf_hub_download
from tts_webui_extension.musicgen.safetensors_ckpt import load_checkpoint

get = lambda f: hf_hub_download("{repo_id}", f)
pkg = load_checkpoint(get("state_dict.safetensors"), get("state_dict.json"))  # {{'best_state': ..., 'xp.cfg': ...}}
```
"""


def resolve_source(source: str, stem: str) -> Path:
    local = Path(source)
    if local.is_dir():
        return local / f"{stem}.bin"
    from huggingface_hub import hf_hub_download  # picks up HF_TOKEN from the environment, if set

    print(f"  downloading {source}/{stem}.bin")
    return Path(hf_hub_download(repo_id=source, filename=f"{stem}.bin"))


def convert(source: str, out_dir: Path, trust_pickle: bool, repo_id: str) -> Path:
    name = Path(source).name if Path(source).is_dir() else source.split("/")[-1]
    target = out_dir / f"{name}-safetensors"
    target.mkdir(parents=True, exist_ok=True)
    described = {}
    for stem in STEMS:
        print(f"[{source}] {stem}")
        original = load_original(resolve_source(source, stem), trust_pickle)
        st, js = target / f"{stem}.safetensors", target / f"{stem}.json"
        ckpt.save_checkpoint(original, st, js)
        reloaded = ckpt.load_checkpoint(st, js)
        n = ckpt.assert_identical(original, reloaded)
        print(f"  ok: {n} tensors bit-identical after reload; {st.stat().st_size / 1e6:.1f} MB")
        del original, reloaded
        described[f"{stem}.safetensors"] = f"{'language model' if stem == LM_STEM else 'audio codec (compression model)'} weights"
        described[f"{stem}.json"] = f"{'language model' if stem == LM_STEM else 'audio codec'} configuration and key order"
    (target / "README.md").write_text(make_readme(source, repo_id, described), encoding="utf-8")
    return target


def upload(folder: Path, repo_id: str, private: bool) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("--upload needs the HF_TOKEN environment variable (a Hugging Face token with write access).")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder),
        allow_patterns=["*.safetensors", "*.json", "README.md"],
        commit_message="Add safetensors conversion of the audiocraft checkpoints",
    )
    print(f"  uploaded to https://huggingface.co/{repo_id}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", metavar="SOURCE", help="HF repo id (facebook/musicgen-small) or local directory")
    ap.add_argument("--out-dir", type=Path, default=Path("converted"), help="where <name>-safetensors/ folders go")
    ap.add_argument("--upload", metavar="HF_REPO_ID", help="upload to this repo (one SOURCE), or 'auto' for rsxdalv/<name>-safetensors")
    ap.add_argument("--private", action="store_true", help="create the repo as private when uploading")
    ap.add_argument("--trust-pickle", action="store_true", help="allow full unpickling for a checkpoint weights_only cannot read")
    args = ap.parse_args(argv)

    if args.upload and args.upload != "auto" and len(args.sources) != 1:
        ap.error("--upload REPO_ID takes exactly one SOURCE; use --upload auto for several")
    if args.upload == "auto" and any(safetensors_repo_for(s) is None for s in args.sources):
        ap.error(f"--upload auto needs SOURCEs of the form {SOURCE_OWNER}/<name>; give an explicit repo id")
    if args.upload and not os.environ.get("HF_TOKEN"):
        ap.error("--upload needs the HF_TOKEN environment variable")

    for source in args.sources:
        default_repo = safetensors_repo_for(source) or f"{SAFETENSORS_OWNER}/{Path(source).name}{SAFETENSORS_SUFFIX}"
        repo_id = args.upload if args.upload and args.upload != "auto" else default_repo
        folder = convert(source, args.out_dir, args.trust_pickle, repo_id)
        if args.upload:
            upload(folder, repo_id, args.private)
        else:
            print(f"  written to {folder} (not uploaded)")


if __name__ == "__main__":
    main()
