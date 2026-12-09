"""Tests for the safetensors conversion and the loader's fallback logic (synthetic checkpoints, no network, no audiocraft)."""

import importlib.util
import types
from pathlib import Path

import pytest
import torch

from tts_webui_extension.musicgen import safetensors_ckpt as ckpt
from tts_webui_extension.musicgen import safetensors_loading as sl

ROOT = Path(__file__).resolve().parent.parent


def make_pkg():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(4, 4, generator=g)
    return {
        "best_state": {
            "z.weight": torch.randn(3, 5, generator=g).half(),
            "a.bias": torch.randn(7, generator=g),
            "scalar": torch.tensor(1.5),
            "bf16": torch.randn(2, 2, generator=g).bfloat16(),
            "view_a": base,  # shares storage with view_b
            "view_b": base.t(),  # non-contiguous
            "empty": torch.zeros(0),
            "nan": torch.tensor([float("nan"), -0.0, float("inf")]),
        },
        "xp.cfg": "device: cuda\nmodel:\n  dim: 8\n",
    }


class FakeLoaders:
    """Stands in for audiocraft.models.loaders: the 'original' loaders return a marker dict and count their calls."""

    def __init__(self):
        self.calls = []
        self.load_lm_model_ckpt = lambda f, cache_dir=None: self._orig("lm", f, cache_dir)
        self.load_compression_model_ckpt = lambda f, cache_dir=None: self._orig("compression", f, cache_dir)

    def _orig(self, kind, f, cache_dir):
        self.calls.append((kind, str(f), cache_dir))
        return {"from": "bin", "kind": kind}

    def get_audiocraft_cache_dir(self):
        return "CACHE"


@pytest.fixture
def loaders(monkeypatch):
    monkeypatch.delenv(sl.DISABLE_ENV_VAR, raising=False)
    fake = FakeLoaders()
    assert sl.install(fake) is True
    return fake


def test_roundtrip_is_lossless(tmp_path):
    pkg = make_pkg()
    ckpt.save_checkpoint(pkg, tmp_path / "s.safetensors", tmp_path / "s.json")
    out = ckpt.load_checkpoint(tmp_path / "s.safetensors", tmp_path / "s.json")
    assert ckpt.assert_identical(pkg, out) == len(pkg["best_state"])
    assert list(out["best_state"]) == list(pkg["best_state"])  # original order, not safetensors' sorted order
    assert out["xp.cfg"] == pkg["xp.cfg"]


def test_assert_identical_detects_a_changed_bit(tmp_path):
    pkg = make_pkg()
    ckpt.save_checkpoint(pkg, tmp_path / "s.safetensors", tmp_path / "s.json")
    out = ckpt.load_checkpoint(tmp_path / "s.safetensors", tmp_path / "s.json")
    out["best_state"]["a.bias"][0] = torch.nextafter(out["best_state"]["a.bias"][0], torch.tensor(1e9))
    with pytest.raises(AssertionError):
        ckpt.assert_identical(pkg, out)


def test_checkpoint_without_best_state(tmp_path):  # e.g. a compression checkpoint that only points at a pretrained model
    pkg = {"pretrained": "facebook/encodec_32khz"}
    ckpt.save_checkpoint(pkg, tmp_path / "c.safetensors", tmp_path / "c.json")
    assert ckpt.load_checkpoint(tmp_path / "c.safetensors", tmp_path / "c.json") == pkg


def test_non_json_entries_are_refused(tmp_path):
    with pytest.raises(ValueError):
        ckpt.save_checkpoint({"best_state": {}, "xp.cfg": ("tuple",)}, tmp_path / "s.safetensors", tmp_path / "s.json")
    with pytest.raises(ValueError):
        ckpt.save_checkpoint({"best_state": {"a": {"nested": torch.zeros(1)}}}, tmp_path / "s.safetensors", tmp_path / "s.json")


def test_repo_name_derivation():
    assert sl.safetensors_repo_for("facebook/musicgen-small") == "rsxdalv/musicgen-small-safetensors"
    assert sl.safetensors_repo_for("facebook/audiogen-medium") == "rsxdalv/audiogen-medium-safetensors"
    assert sl.safetensors_repo_for("someone/else") is None
    assert sl.safetensors_repo_for("/some/local/dir") is None
    assert sl.safetensors_repo_for("musicgen-small") is None


def test_install_is_idempotent(loaders):
    assert sl.install(loaders) is False


def test_hub_repo_preferred(loaders, tmp_path, monkeypatch):
    pkg = make_pkg()
    for stem in (sl.LM_STEM, sl.COMPRESSION_STEM):
        ckpt.save_checkpoint(pkg, tmp_path / f"{stem}.safetensors", tmp_path / f"{stem}.json")
    asked = []

    def fake_download(repo_id, filename, cache_dir, library_name):
        asked.append((repo_id, filename, cache_dir))
        return str(tmp_path / filename)

    monkeypatch.setattr(sl, "_hf_hub_download", fake_download)
    out = loaders.load_lm_model_ckpt("facebook/musicgen-small")
    ckpt.assert_identical(pkg, out)
    assert asked == [
        ("rsxdalv/musicgen-small-safetensors", "state_dict.safetensors", "CACHE"),
        ("rsxdalv/musicgen-small-safetensors", "state_dict.json", "CACHE"),
    ]
    ckpt.assert_identical(pkg, loaders.load_compression_model_ckpt("facebook/musicgen-small"))
    assert loaders.calls == []  # the original loader was never needed


@pytest.mark.parametrize("error", [ConnectionError("offline"), FileNotFoundError("repo missing"), OSError("cache miss")])
def test_falls_back_when_repo_missing_or_unreachable(loaders, monkeypatch, error):
    def boom(**kwargs):
        raise error

    monkeypatch.setattr(sl, "_hf_hub_download", boom)
    assert loaders.load_lm_model_ckpt("facebook/audiogen-medium") == {"from": "bin", "kind": "lm"}
    assert loaders.load_compression_model_ckpt("facebook/audiogen-medium") == {"from": "bin", "kind": "compression"}
    assert loaders.calls == [("lm", "facebook/audiogen-medium", "CACHE"), ("compression", "facebook/audiogen-medium", "CACHE")]


def test_falls_back_when_only_one_of_the_two_files_downloads(loaders, tmp_path, monkeypatch):
    ckpt.save_checkpoint(make_pkg(), tmp_path / "state_dict.safetensors", tmp_path / "state_dict.json")

    def partial(repo_id, filename, cache_dir, library_name):
        if filename.endswith(".json"):
            raise ConnectionError("dropped")
        return str(tmp_path / filename)

    monkeypatch.setattr(sl, "_hf_hub_download", partial)
    assert loaders.load_lm_model_ckpt("facebook/musicgen-small")["from"] == "bin"


def test_falls_back_on_damaged_safetensors(loaders, tmp_path, monkeypatch):
    ckpt.save_checkpoint(make_pkg(), tmp_path / "state_dict.safetensors", tmp_path / "state_dict.json")
    (tmp_path / "state_dict.safetensors").write_bytes(b"not a safetensors file")
    monkeypatch.setattr(sl, "_hf_hub_download", lambda repo_id, filename, **kw: str(tmp_path / filename))
    assert loaders.load_lm_model_ckpt("facebook/musicgen-small")["from"] == "bin"


def test_other_ids_and_urls_never_touch_the_hub(loaders, monkeypatch):
    def forbidden(**kwargs):
        raise AssertionError("hub must not be contacted")

    monkeypatch.setattr(sl, "_hf_hub_download", forbidden)
    for src in ("someone/else", "https://example.com/state_dict.bin"):
        assert loaders.load_lm_model_ckpt(src)["from"] == "bin"


def test_local_directory_and_file(loaders, tmp_path):
    pkg = make_pkg()
    d = tmp_path / "model"
    d.mkdir()
    assert loaders.load_lm_model_ckpt(str(d))["from"] == "bin"  # nothing converted yet: original path
    ckpt.save_checkpoint(pkg, d / "state_dict.safetensors", d / "state_dict.json")
    ckpt.assert_identical(pkg, loaders.load_lm_model_ckpt(str(d)))
    assert loaders.load_compression_model_ckpt(str(d))["from"] == "bin"  # only the LM was converted
    (d / "state_dict.bin").write_bytes(b"x")
    ckpt.assert_identical(pkg, loaders.load_lm_model_ckpt(str(d / "state_dict.bin")))


def test_disable_env_var(loaders, tmp_path, monkeypatch):
    ckpt.save_checkpoint(make_pkg(), tmp_path / "state_dict.safetensors", tmp_path / "state_dict.json")
    monkeypatch.setenv(sl.DISABLE_ENV_VAR, "1")
    assert loaders.load_lm_model_ckpt(str(tmp_path))["from"] == "bin"


def test_explicit_cache_dir_is_passed_through(loaders):
    loaders.load_lm_model_ckpt("someone/else", cache_dir="MINE")
    assert loaders.calls[-1][2] == "MINE"


def _script():
    spec = importlib.util.spec_from_file_location("convert_to_safetensors", ROOT / "scripts" / "convert_to_safetensors.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_converts_local_dir_without_uploading(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    src = tmp_path / "mymodel"
    src.mkdir()
    pkg = make_pkg()
    for stem in ("state_dict", "compression_state_dict"):
        torch.save(pkg, src / f"{stem}.bin")
    script = _script()
    script.main([str(src), "--out-dir", str(tmp_path / "out")])
    out = tmp_path / "out" / "mymodel-safetensors"
    assert sorted(p.name for p in out.iterdir()) == [
        "README.md", "compression_state_dict.json", "compression_state_dict.safetensors", "state_dict.json", "state_dict.safetensors",
    ]
    readme = (out / "README.md").read_text()
    assert "license: cc-by-nc-4.0" in readme and "rsxdalv/mymodel-safetensors" in readme
    for needle in ("https://creativecommons.org/licenses/by-nc/4.0/", "ADAPTATION", "weights not retrained", "Non-commercial", "No warranty"):
        assert needle in readme
    ckpt.assert_identical(pkg, ckpt.load_checkpoint(out / "state_dict.safetensors", out / "state_dict.json"))


def test_script_upload_needs_token_and_uses_it_only_from_env(tmp_path, monkeypatch):
    script = _script()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        script.main(["facebook/musicgen-small", "--upload", "auto"])  # refused before anything is downloaded
    with pytest.raises(SystemExit):
        script.main(["a/b", "c/d", "--upload", "x/y"])  # one explicit repo id cannot serve two sources

    calls = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("token", token))

        def create_repo(self, *a, **kw):
            calls.append(("create_repo", a, kw))

        def upload_folder(self, **kw):
            calls.append(("upload_folder", kw))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    src = tmp_path / "m"
    src.mkdir()
    for stem in ("state_dict", "compression_state_dict"):
        torch.save(make_pkg(), src / f"{stem}.bin")
    script.main([str(src), "--out-dir", str(tmp_path / "out"), "--upload", "rsxdalv/m-safetensors"])
    assert calls[0] == ("token", "hf_dummy")
    assert calls[1][1] == ("rsxdalv/m-safetensors",)
    assert calls[2][1]["repo_id"] == "rsxdalv/m-safetensors"
    assert set(calls[2][1]["allow_patterns"]) == {"*.safetensors", "*.json", "README.md"}
