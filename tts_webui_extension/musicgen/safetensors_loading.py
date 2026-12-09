"""Prefer safetensors checkpoints when audiocraft loads a MusicGen / AudioGen model.

audiocraft reads `state_dict.bin` and `compression_state_dict.bin` with `torch.load`, i.e. through pickle. `install()` wraps
`audiocraft.models.loaders.load_lm_model_ckpt` / `load_compression_model_ckpt` so that they first look for the same checkpoint
as safetensors (see `safetensors_ckpt`) and only call audiocraft's own loader when there is none. The object handed back is
the one `torch.load` would have returned, so everything after it in audiocraft is untouched.

Where it looks, for `file_or_url_or_id`:
  * a Hugging Face id `facebook/<name>` -> the repo `rsxdalv/<name>-safetensors` (constants below);
  * a local directory -> `<dir>/<stem>.safetensors` + `<stem>.json`; a local `<file>.bin` -> its `.safetensors` + `.json` siblings;
  * anything else (an https URL, another owner's repo) -> no safetensors, audiocraft's loader runs as before.
A missing or unreachable repo, an offline machine or a damaged file means the original `.bin` path is used instead, so
nothing that worked before stops working. Set TTS_WEBUI_DISABLE_SAFETENSORS=1 to skip safetensors altogether.
"""

import functools
import os
from pathlib import Path
from typing import Any, Dict, Optional

# --- where the converted checkpoints live (the only place these are defined) -------------------------------------------
SOURCE_OWNER = "facebook"
SAFETENSORS_OWNER = "rsxdalv"
SAFETENSORS_SUFFIX = "-safetensors"
DISABLE_ENV_VAR = "TTS_WEBUI_DISABLE_SAFETENSORS"
# audiocraft's file names inside a repo; the safetensors repo uses the same stems
LM_STEM = "state_dict"
COMPRESSION_STEM = "compression_state_dict"
# -----------------------------------------------------------------------------------------------------------------------


def safetensors_repo_for(repo_id: str) -> Optional[str]:
    """`facebook/musicgen-small` -> `rsxdalv/musicgen-small-safetensors`; None for anything not under SOURCE_OWNER."""
    owner, sep, name = repo_id.partition("/")
    if not sep or owner != SOURCE_OWNER or not name or "/" in name:
        return None
    return f"{SAFETENSORS_OWNER}/{name}{SAFETENSORS_SUFFIX}"


def _hf_hub_download(**kwargs) -> str:  # a seam for tests
    from huggingface_hub import hf_hub_download

    return hf_hub_download(**kwargs)


def _find_files(source: str, stem: str, cache_dir: Optional[str]):
    """(safetensors path, json path) for `source`, or None when there is no safetensors version of it."""
    if os.path.isfile(source):
        st, js = Path(source).with_suffix(".safetensors"), Path(source).with_suffix(".json")
    elif os.path.isdir(source):
        st, js = Path(source) / f"{stem}.safetensors", Path(source) / f"{stem}.json"
    elif source.startswith("https://") or source.startswith("http://"):
        return None
    else:
        repo = safetensors_repo_for(source)
        if repo is None:
            return None
        try:
            kwargs = dict(repo_id=repo, cache_dir=cache_dir, library_name="tts_webui_extension.musicgen")
            return (
                Path(_hf_hub_download(filename=f"{stem}.safetensors", **kwargs)),
                Path(_hf_hub_download(filename=f"{stem}.json", **kwargs)),
            )
        except Exception as e:  # not published yet, offline, no network, ...
            print(f"NOTICE: no safetensors checkpoint from {repo} ({type(e).__name__}); using {source}/{stem}.bin")
            return None
    return (st, js) if st.is_file() and js.is_file() else None


def load_safetensors_ckpt(source: Any, stem: str, cache_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The checkpoint dict from safetensors, or None if the caller should use the original loader."""
    if os.environ.get(DISABLE_ENV_VAR, "").lower() in ("1", "true", "yes"):
        return None
    source = str(source)
    files = _find_files(source, stem, cache_dir)
    if files is None:
        return None
    try:
        from .safetensors_ckpt import load_checkpoint

        return load_checkpoint(*files)
    except Exception as e:  # damaged or incompatible files, safetensors not installed, ...
        print(f"NOTICE: could not read safetensors checkpoint {files[0]} ({type(e).__name__}: {e}); using the .bin file")
        return None


def install(loaders=None) -> bool:
    """Wrap audiocraft's checkpoint loaders. Idempotent. Returns True when newly installed.
    `loaders` is `audiocraft.models.loaders` unless a stand-in is given (tests)."""
    if loaders is None:
        from audiocraft.models import loaders
    if getattr(loaders, "_tts_webui_safetensors", False):
        return False

    def wrap(original, stem):
        @functools.wraps(original)
        def load(file_or_url_or_id, cache_dir=None):
            if cache_dir is None:
                cache_dir = loaders.get_audiocraft_cache_dir()
            pkg = load_safetensors_ckpt(file_or_url_or_id, stem, cache_dir)
            return pkg if pkg is not None else original(file_or_url_or_id, cache_dir=cache_dir)

        return load

    loaders.load_lm_model_ckpt = wrap(loaders.load_lm_model_ckpt, LM_STEM)
    loaders.load_compression_model_ckpt = wrap(loaders.load_compression_model_ckpt, COMPRESSION_STEM)
    loaders._tts_webui_safetensors = True
    return True
