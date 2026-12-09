"""Lossless conversion of audiocraft checkpoints (`state_dict.bin`, `compression_state_dict.bin`) to safetensors + JSON.

An audiocraft checkpoint is a `torch.save`d dict of the form `{"best_state": {name: tensor}, "xp.cfg": "<yaml string>"}`
(a compression checkpoint may instead carry `"pretrained": "<id>"`). Loading it goes through pickle. The same content is
stored here as

    <stem>.safetensors   every tensor of `best_state`, with its dtype, shape and bytes unchanged
    <stem>.json          everything else (`xp.cfg` as the original string, any other plain entry), plus the key orders

so that `load_checkpoint` rebuilds the dict audiocraft expects without any unpickling.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

FORMAT_NAME = "audiocraft-safetensors"
FORMAT_VERSION = 1
TENSORS_ENTRY = "best_state"  # the checkpoint entry that holds the weights


def sibling_paths(ckpt_file: str) -> Tuple[Path, Path]:
    """`dir/state_dict.bin` -> (`dir/state_dict.safetensors`, `dir/state_dict.json`)."""
    p = Path(ckpt_file)
    return p.with_suffix(".safetensors"), p.with_suffix(".json")


def _unshared(tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Contiguous tensors that do not share storage (safetensors refuses shared tensors); values are unchanged."""
    out: Dict[str, torch.Tensor] = {}
    seen = set()
    for name, t in tensors.items():
        t = t.detach().contiguous()
        ptr = t.untyped_storage().data_ptr()
        if t.numel() and ptr in seen:
            t = t.clone()
        seen.add(ptr)
        out[name] = t
    return out


def split_checkpoint(pkg: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Split a loaded checkpoint into (tensors, JSON document). Raises ValueError if it cannot be stored losslessly."""
    if not isinstance(pkg, dict):
        raise ValueError(f"checkpoint is a {type(pkg).__name__}, expected a dict")
    tensors = pkg.get(TENSORS_ENTRY, {})
    if not isinstance(tensors, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in tensors.items()
    ):
        raise ValueError(f"'{TENSORS_ENTRY}' must be a flat dict of str -> tensor")
    entries = {k: v for k, v in pkg.items() if k != TENSORS_ENTRY}
    try:
        if json.loads(json.dumps(entries)) != entries:
            raise ValueError("does not survive a JSON round trip")
    except (TypeError, ValueError) as e:
        raise ValueError(f"non-tensor checkpoint entries cannot be stored as JSON losslessly: {e}") from e
    doc = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "entry_order": list(pkg.keys()),  # top-level keys, 'best_state' included
        "has_tensors": TENSORS_ENTRY in pkg,
        "tensor_order": list(tensors.keys()),
        "entries": entries,
    }
    return tensors, doc


def save_checkpoint(pkg: Dict[str, Any], safetensors_path: Path, json_path: Path) -> None:
    from safetensors.torch import save_file

    tensors, doc = split_checkpoint(pkg)
    metadata = {"format": "pt", "audiocraft_format": FORMAT_NAME, "audiocraft_format_version": str(FORMAT_VERSION)}
    save_file(_unshared(tensors), str(safetensors_path), metadata=metadata)
    Path(json_path).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_checkpoint(safetensors_path: Path, json_path: Path) -> Dict[str, Any]:
    """Rebuild the dict `torch.load` returned for the original checkpoint (tensors on the CPU). No pickle is involved."""
    from safetensors.torch import load_file

    doc = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT_NAME or doc.get("version") != FORMAT_VERSION:
        raise ValueError(f"{json_path}: not a {FORMAT_NAME} v{FORMAT_VERSION} file")
    loaded = load_file(str(safetensors_path), device="cpu")
    order: List[str] = doc["tensor_order"]
    if set(order) != set(loaded):
        raise ValueError(f"{safetensors_path}: tensor names do not match {json_path}")
    pkg: Dict[str, Any] = {}
    for key in doc["entry_order"]:
        if key == TENSORS_ENTRY and doc["has_tensors"]:
            pkg[key] = {name: loaded[name] for name in order}
        else:
            pkg[key] = doc["entries"][key]
    return pkg


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def assert_identical(original: Dict[str, Any], reloaded: Dict[str, Any]) -> int:
    """Raise AssertionError unless both checkpoints hold the same keys, order, non-tensor entries and tensor bytes.
    Returns the number of tensors compared."""
    assert list(original) == list(reloaded), f"top-level keys differ: {list(original)} vs {list(reloaded)}"
    count = 0
    for key, a in original.items():
        b = reloaded[key]
        if key != TENSORS_ENTRY:
            assert a == b and type(a) is type(b), f"entry {key!r} differs"
            continue
        assert list(a) == list(b), "tensor names or order differ"
        for name in a:
            ta, tb = a[name], b[name]
            assert ta.dtype == tb.dtype and ta.shape == tb.shape, f"{name}: dtype/shape differ"
            assert torch.equal(_bytes(ta), _bytes(tb)), f"{name}: bytes differ"
            count += 1
    return count
