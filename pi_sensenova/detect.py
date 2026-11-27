"""Local checkpoint truth and cheap identities; never download on Generate."""
import json
import re
import struct
from functools import lru_cache
from pathlib import Path


def identity(path, *, resources_only=False):
    p = Path(path).expanduser().resolve()
    if p.is_file():
        files = [p]
    elif resources_only:
        files = sorted(f for f in p.iterdir() if f.suffix in (".json", ".txt", ".model", ".tiktoken") and f.is_file())
    else:
        files = sorted(f for f in p.rglob("*") if f.suffix in (".json", ".txt", ".model", ".tiktoken", ".safetensors", ".gguf") and f.is_file())
    return str(p), tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files)


def header(path):
    p = Path(path)
    st = p.stat()
    return _header(str(p.resolve()), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=64)
def _header(path, size, mtime):
    with open(path, "rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Incomplete checkpoint header.")
        length = struct.unpack("<Q", raw)[0]
        if length > 64 * 1024 * 1024 or length + 8 > size:
            raise ValueError("Invalid safetensors header length.")
        data = json.loads(stream.read(length))
    return data


@lru_cache(maxsize=64)
def _gguf_identity(path, size, mtime):
    from gguf import GGUFReader
    reader = GGUFReader(path, "r")
    names = [t.name for t in reader.tensors]
    return any("fm_modules" in n or "fm_head" in n for n in names) and any("language_model" in n or "blk." in n for n in names)


def is_ours(path):
    p = Path(path)
    try:
        if p.suffix.lower() == ".pt":
            return is_looped(p)
        if p.is_dir() or p.name == "config.json":
            cfg = json.loads((p / "config.json" if p.is_dir() else p).read_text(encoding="utf-8"))
            return cfg.get("model_type") == "neo_chat"
        if p.suffix in (".safetensors", ".sft"):
            keys = header(p)
            return any(k.startswith("fm_modules.") or "fm_head." in k for k in keys) and any("language_model.model.layers." in k for k in keys)
        if p.suffix == ".gguf":
            # GGUF identity is read from metadata; the filename is not proof.
            st = p.stat()
            return _gguf_identity(str(p.resolve()), st.st_size, st.st_mtime_ns)
    except (OSError, ValueError, ImportError, KeyError, TypeError):
        return False
    return False


def is_looped(path):
    """Inspect tensor/config signatures without trusting filenames or pickle code."""
    p = Path(path)
    if p.suffix.lower() != ".pt" or not p.is_file():
        return False
    st = p.stat()
    return _looped_identity(str(p.resolve()), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=16)
def _looped_identity(path, size, mtime):
    try:
        import torch
        # Meta mapping reads tensor descriptions, without allocating their storage.
        checkpoint = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        cfg = checkpoint.get("config", {})
        weights = checkpoint.get("ema", {})
        return (isinstance(cfg, dict) and isinstance(weights, dict)
                and cfg.get("image_size", 512) == 512
                and cfg.get("patch_size", 32) in (16, 32)
                and isinstance(cfg.get("loop_split"), (list, tuple))
                and len(cfg["loop_split"]) == 3
                and all(k in weights and isinstance(weights[k], torch.Tensor)
                        for k in ("img_embed.proj1.weight", "txt_embed.weight", "mask_token", "final.weight")))
    except Exception:
        return False


def _release_sources(path):
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    sources = [p.name]
    if p.name == "config.json":
        sources.append(folder.name)
    marker = folder / "sensenova-source.json"
    if marker.is_file():
        sources.append(str(json.loads(marker.read_text(encoding="utf-8")).get("repo", "")))
    if p.is_file() and p.suffix.lower() in (".safetensors", ".sft"):
        sources.append(str(header(p).get("__metadata__", {}).get("source_repo", "")))
    return sources


def model_version(path):
    """Release hint for compatibility, never proof that a file is a model.

    U1.5/U1.6 share config architecture. Prefer our pinned download provenance;
    use standard release names for manually installed models.
    """
    pattern = r"sensenova[-_/ ]*u(1(?:\.[56])?)(?=[-_/ .]|$)"
    versions = {match.group(1) for name in _release_sources(path)
                if (match := re.search(pattern, name, re.I))}
    if len(versions) > 1:
        raise ValueError("SenseNova release name conflicts with its source manifest or checkpoint metadata.")
    return next(iter(versions), None)


release_version = model_version


def native_quant_format(tensors):
    """Read the official single-file format identity without importing CUDA."""
    metadata = tensors.get("__metadata__", {})
    try:
        spec = json.loads(metadata.get("quantization", "{}"))
    except (TypeError, ValueError):
        return None  # Other exporters use free-form quantization metadata.
    if isinstance(spec, dict) and spec.get("schema") == "sensenova-w8a8-v2":
        fmt = spec.get("format")
        if fmt in ("int8-convrot", "fp8") and isinstance(spec.get("layers"), dict) and spec["layers"]:
            return fmt
        raise ValueError("Unknown or incomplete SenseNova W8A8 checkpoint.")
    return None


def resolve(path, resources=""):
    p = Path(path).expanduser().resolve()
    if p.name == "config.json":
        p = p.parent
    if not p.exists():
        raise ValueError(f"Checkpoint does not exist: {p}")
    r = Path(resources).expanduser().resolve() if resources else (p if p.is_dir() else p.parent)
    version = model_version(p)
    if not resources and not (r / "config.json").is_file():
        a3b = any("a3b" in source.lower() for source in _release_sources(p))
        family = "A3B" if a3b else "8B"
        candidates = ([r / f"SenseNova-U{version}-{family}-resources",
                       r / f"SenseNova-U{version}-{family}-MoT",
                       r / f"SenseNova-U{version}-resources"] if version else [])
        # This historical unversioned resource folder belongs to U1.5.
        if version in (None, "1.5"):
            candidates.append(r / "SenseNova-resources")
        r = next((candidate for candidate in candidates if (candidate / "config.json").is_file()), r)
    if not (r / "config.json").is_file() or not is_ours(r):
        raise ValueError("Select the local SenseNova config/tokenizer folder in Advanced. No resources are downloaded during generation.")
    resource_version = model_version(r)
    if r.name == "SenseNova-resources" and resource_version is None:
        resource_version = "1.5"
    if version and resource_version and version != resource_version:
        raise ValueError(f"SenseNova U{version} needs matching resources; selected resources are U{resource_version}.")
    resource_cfg = json.loads((r / "config.json").read_text(encoding="utf-8"))
    llm = resource_cfg.get("llm_config", {})
    if llm:
        moe = "moe" in llm.get("model_type", "").lower()
        sources = _release_sources(p)
        if any("a3b" in source.lower() for source in sources) and not moe:
            raise ValueError("A3B checkpoints need their own matching MoE resources.")
        if any("8b-mot" in source.lower() for source in sources) and moe:
            raise ValueError("Dense 8B checkpoints cannot use A3B MoE resources.")
        if moe and not p.is_dir():
            raise ValueError("Experimental A3B support requires the complete official BF16 snapshot folder; single-file and quantized A3B models are unvalidated.")
        if p.is_dir() and p != r:
            own_llm = json.loads((p / "config.json").read_text(encoding="utf-8")).get("llm_config", {})
            if any(own_llm.get(key) != llm.get(key) for key in ("model_type", "hidden_size", "num_hidden_layers")):
                raise ValueError("Checkpoint architecture does not match the selected resource configuration.")
    if not ((r / "tokenizer.json").is_file() or ((r / "vocab.json").is_file() and (r / "merges.txt").is_file())):
        raise ValueError(f"Missing tokenizer files in {r}; finish Model Setup first.")
    if p.is_dir():
        index = p / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            files = sorted({(p / f).resolve() for f in mapping.values()})
            if any(not f.is_relative_to(p) for f in files):
                raise ValueError("Checkpoint shard paths must stay inside their model folder.")
        else:
            files = [p / "model.safetensors"]
        if not files or any(not f.is_file() for f in files):
            raise ValueError("The SenseNova snapshot has missing weight shards.")
    else:
        files = [p]
    if p.suffix != ".gguf":
        for f in files:
            h = header(f)
            if native_quant_format(h):
                if p.is_dir() or r != p.parent:
                    raise ValueError("Native W8A8 requires one file beside its own config/tokenizer.")
                continue
            # The upstream single-file loader casts raw FP8 without scales; refuse it.
            dtypes = {v.get("dtype") for k, v in h.items() if k != "__metadata__" and k.endswith("weight")}
            marked_int8 = "I8" in dtypes and all(d in {"BF16", "F16", "F32", "I8"} for d in dtypes) and any(k.endswith(".comfy_quant") for k in h)
            if dtypes - {"BF16", "F16", "F32"} and not marked_int8:
                raise ValueError("This quantized safetensors layout has no validated SenseNova loader. Use dense BF16/FP16 or a supported GGUF plus matching resources.")
    return p, r, sum(f.stat().st_size for f in files)
