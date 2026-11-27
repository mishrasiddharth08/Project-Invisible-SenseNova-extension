"""Opt-in SenseNova model catalog. Importing this module never uses the network."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import json
from pathlib import Path


CATALOG = {
    "Official SenseNova U1.6 8B MoT": {
        "repo": "sensenova/SenseNova-U1.6-8B-MoT", "kind": "folder",
        "target": "SenseNova-U1.6-8B-MoT", "version": "1.6",
    },
    "Official SenseNova U1 8B MoT": {
        "repo": "sensenova/SenseNova-U1-8B-MoT", "kind": "folder",
        "target": "SenseNova-U1-8B-MoT", "version": "1",
    },
    "Looped-DiT B16 · finer detail": {
        "repo": "sensenova/Looped-DiT-B16", "kind": "looped",
        "file": "looped-dit-b16.pt", "target": "looped-dit-b16.pt",
    },
    "Looped-DiT B32 · fewer image tokens": {
        "repo": "sensenova/Looped-DiT-B32", "kind": "looped",
        "file": "looped-dit-b32.pt", "target": "looped-dit-b32.pt",
    },
    "Official SenseNova U1.5 8B MoT": {
        "repo": "sensenova/SenseNova-U1.5-8B-MoT",
        "kind": "folder",
        "target": "SenseNova-U1.5-8B-MoT",
        "version": "1.5",
    },
    "SenseNova U1.5 8B MoT Q8 GGUF": {
        "repo": "realrebelai/SenseNova-U1.5-8B_GGUFs",
        "kind": "gguf",
        "file": "SenseNova-U1.5-8B-MoT-Q8_0.gguf",
        "target": "SenseNova-U1.5-8B-MoT-Q8_0.gguf",
        "version": "1.5",
    },
}

# These official 8B checkpoints share the supported dense NEO/Qwen3 layout.
# Download availability does not establish live generation validation.
for _release, _suffix in (("1.5", "Preview"), ("1.5", "TailSteer"),
                          ("1", "Infographic"), ("1", "Infographic-V2"),
                          ("1", "Infographic-V3"), ("1", "Interleaved"),
                          ("1", "8step-preview")):
    _target = f"SenseNova-U{_release}-8B-MoT-{_suffix}"
    CATALOG[f"Official SenseNova U{_release} 8B MoT {_suffix} (experimental)"] = {
        "repo": f"sensenova/{_target}", "target": _target,
        "kind": "folder", "version": _release,
    }

for _suffix in ("", "-SFT"):
    _target = f"SenseNova-U1-A3B-MoT{_suffix}"
    CATALOG[f"Official SenseNova U1 A3B MoT{_suffix} (experimental; large RAM requirement)"] = {
        "repo": f"sensenova/{_target}", "target": _target,
        "kind": "folder", "version": "1", "architecture": "qwen3_moe",
    }

UNSUPPORTED_MODELS = {}  # Quantized A3B artifacts are not catalogued or validated.

for _quant in ("Q4_0", "Q6_K", "Q8_0", "BF16", "FP8-E4M3FN-W8A8", "INT8-ConvRot-W8A8"):
    _gguf = _quant.startswith("Q")
    _filename = (f"SenseNova-U1.6-8B-MoT-{_quant}.gguf" if _gguf
                 else f"SenseNova-U1.6-{_quant}.safetensors")
    CATALOG[f"Official SenseNova U1.6 {_quant} (generation unverified)"] = {
        "repo": "sensenova/SenseNova-U1.6-8B-MoT-" + ("GGUF" if _gguf else "Native"),
        "kind": "artifact", "file": _filename, "target": Path(_filename).stem,
        "version": "1.6", "generation_verified": False,
    }

OFFICIAL_REPO = "sensenova/SenseNova-U1.5-8B-MoT"
RESOURCE_TARGET = "SenseNova-resources"
MODEL_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "*.tiktoken"]
RESOURCE_PATTERNS = ["*.json", "*.txt", "*.model", "*.tiktoken"]
_DOWNLOAD_LOCK = threading.Lock()


def _models_dir() -> Path:
    from modules import paths
    return Path(paths.models_path) / "Stable-diffusion"


def _entry(name: str) -> dict:
    try:
        return CATALOG[name]
    except KeyError as error:
        raise ValueError(f"Unknown SenseNova model: {name}") from error


def _revision(api, repo: str) -> str:
    revision = str(api.model_info(repo_id=repo).sha or "")
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", revision):
        raise RuntimeError(f"Hugging Face did not return an immutable revision for {repo}.")
    return revision


def instructions(name: str) -> str:
    item = _entry(name)
    root = _models_dir()
    if item["kind"] == "looped":
        return (f"Download **https://huggingface.co/{item['repo']}/blob/main/{item['file']}** to "
                f"`{root / item['target']}`. Download the complete **google/flan-t5-large** "
                f"model/tokenizer into `{root / 'flan-t5-large'}` (or choose that local folder in Advanced). "
                "Refresh checkpoints. Use 512×512, 100 steps, CFG 6, loop depth 4. Text-to-image only.")
    if item["kind"] == "folder":
        target = root / item["target"]
        return (f"Download **https://huggingface.co/{item['repo']}** and place the complete model in "
                f"`{target}`. Keep its own config/tokenizer together with the weights; "
                "do not mix resources or adapters from another release. Python files are not needed.")
    if item["kind"] == "artifact":
        target = root / item["target"]
        return (f"Download only **{item['file']}** plus config/tokenizer files from "
                f"**https://huggingface.co/{item['repo']}** into `{target}`. "
                "Each option has its own folder. Generation with this exact conversion is unverified.")
    target = root / item["target"]
    resources = root / RESOURCE_TARGET
    return (f"Download **https://huggingface.co/{item['repo']}/blob/main/{item['file']}** to `{target}`. "
            f"Also download config/tokenizer files from **https://huggingface.co/{OFFICIAL_REPO}** into "
            f"`{resources}`. Python files are not needed.")


def _install_snapshot(snapshot_download, repo: str, revision: str, target: Path,
                      patterns: list[str], staging: Path, validator) -> None:
    if target.exists():
        raise FileExistsError(f"Already exists; kept unchanged: {target}")
    staged = staging / target.name
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(staged),
                      allow_patterns=patterns)
    validator(staged)
    # Config architecture alone cannot distinguish U1.5 from U1.6.
    if repo.startswith("sensenova/SenseNova-U1"):
        (staged / "sensenova-source.json").write_text(
            json.dumps({"repo": repo, "revision": revision}), encoding="utf-8")
    os.rename(staged, target)


def _validate_model(folder: Path) -> None:
    if not (folder / "config.json").is_file():
        raise RuntimeError("Downloaded model is missing config.json.")
    weights = list(folder.rglob("*.safetensors"))
    if not weights:
        raise RuntimeError("Downloaded model has no safetensors weights.")
    for index in folder.rglob("*.safetensors.index.json"):
        try:
            names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid safetensors index: {index.name}") from error
        missing = [name for name in names if not (index.parent / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing safetensors shard: {missing[0]}")
    _validate_resources(folder)


def _validate_artifact(folder: Path, filename: str) -> None:
    _validate_resources(folder)
    from .detect import is_ours, resolve
    path = folder / filename
    if not path.is_file() or not is_ours(path):
        raise RuntimeError("Downloaded checkpoint has no valid SenseNova tensor signature.")
    resolve(path, str(folder))


def _validate_resources(folder: Path) -> None:
    required = (folder / "config.json", folder / "tokenizer_config.json")
    if not all(path.is_file() for path in required):
        raise RuntimeError("SenseNova resources need config.json and tokenizer_config.json.")
    if not ((folder / "tokenizer.json").is_file() or
            ((folder / "vocab.json").is_file() and (folder / "merges.txt").is_file())):
        raise RuntimeError("SenseNova resources are missing tokenizer vocabulary files.")


def _validate_t5(folder: Path) -> None:
    if not (folder / "config.json").is_file() or not (folder / "tokenizer_config.json").is_file():
        raise RuntimeError("FLAN-T5 is missing model/tokenizer configuration.")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "t5" or cfg.get("d_model") != 1024:
        raise RuntimeError("Looped-DiT requires the matching FLAN-T5-Large text encoder.")
    if not any((folder / n).is_file() for n in ("spiece.model", "tokenizer.json")):
        raise RuntimeError("FLAN-T5 is missing tokenizer vocabulary.")
    if not (folder / "model.safetensors").is_file():
        raise RuntimeError("FLAN-T5 is missing its safetensors weights.")


def _refresh() -> None:
    try:
        from modules import sd_models
        sd_models.list_models()
    except (ImportError, AttributeError):
        pass


def download(name: str):
    """Download one explicitly selected catalog item; yields UI-friendly status text."""
    item = _entry(name)
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    with _DOWNLOAD_LOCK:
        root = _models_dir()
        root.mkdir(parents=True, exist_ok=True)
        yield f"Checking immutable revision for {name}…"
        api = HfApi()
        revision = _revision(api, item["repo"])
        staging = Path(tempfile.mkdtemp(prefix=".sensenova-download-", dir=root))
        try:
            if item["kind"] == "looped":
                target = root / item["target"]
                if target.exists():
                    raise FileExistsError(f"Already exists; kept unchanged: {target}")
                encoder = root / "flan-t5-large"
                if encoder.exists():
                    _validate_t5(encoder)
                else:
                    yield "Downloading matching FLAN-T5-Large text encoder…"
                    _install_snapshot(snapshot_download, "google/flan-t5-large",
                                      _revision(api, "google/flan-t5-large"), encoder,
                                      MODEL_PATTERNS, staging, _validate_t5)
                yield "Downloading selected Looped-DiT checkpoint…"
                staged_file = Path(hf_hub_download(repo_id=item["repo"], filename=item["file"],
                                                  revision=revision, local_dir=str(staging)))
                from .detect import is_looped
                if not is_looped(staged_file):
                    raise RuntimeError("Downloaded checkpoint does not match Looped-DiT EMA/config signatures.")
                os.rename(staged_file, target)
            elif item["kind"] == "artifact":
                yield "Downloading selected weight and matching resources; generation remains unverified…"
                _install_snapshot(snapshot_download, item["repo"], revision,
                                  root / item["target"], [item["file"], *RESOURCE_PATTERNS], staging,
                                  lambda folder: _validate_artifact(folder, item["file"]))
            elif item["kind"] == "folder":
                yield "Downloading selected model…"
                _install_snapshot(snapshot_download, item["repo"], revision,
                                  root / item["target"], MODEL_PATTERNS, staging,
                                  _validate_model)
            else:
                target = root / item["target"]
                if target.exists():
                    raise FileExistsError(f"Already exists; kept unchanged: {target}")
                resources = root / RESOURCE_TARGET
                if resources.exists():
                    _validate_resources(resources)
                else:
                    yield "Downloading official config/tokenizer resources…"
                    official_revision = _revision(api, OFFICIAL_REPO)
                    _install_snapshot(snapshot_download, OFFICIAL_REPO, official_revision,
                                      resources, RESOURCE_PATTERNS, staging,
                                      _validate_resources)
                yield "Downloading selected GGUF…"
                staged_file = Path(hf_hub_download(
                    repo_id=item["repo"], filename=item["file"], revision=revision,
                    local_dir=str(staging)))
                if not staged_file.is_file() or staged_file.stat().st_size < 4:
                    raise RuntimeError("Downloaded GGUF is empty or incomplete.")
                os.rename(staged_file, target)
            _refresh()
            yield f"Ready: {root / item['target']}"
        finally:
            shutil.rmtree(staging, ignore_errors=True)
