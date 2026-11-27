"""Official pipeline lifetime, safe offload, scoped progress and cancellation."""
import contextlib
import gc
import inspect
import sys
import threading
import time
import weakref
from pathlib import Path

import torch

from .adapters import RuntimeAdapter
from .detect import identity, resolve, header, native_quant_format
from .settings import memory_mode

LOCK = threading.RLock()
UPSTREAM_REVISION = "d2d9bd1426670bc46b5a344b7da4b9a888b8d6df"


class Cancelled(RuntimeError):
    pass


def upstream():
    src = Path(__file__).resolve().parents[1] / "vendor" / "SenseNova-U1" / "src"
    if not src.is_dir():
        raise RuntimeError("Bundled SenseNova runtime is missing. Restore the extension package.")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import sensenova_u1
    if not Path(sensenova_u1.__file__).resolve().is_relative_to(src):
        raise RuntimeError("Another SenseNova runtime was imported first. Restart with only one SenseNova extension enabled.")
    from sensenova_u1 import utils
    return utils


@contextlib.contextmanager
def progress(model, total, callback, preview_callback=None, check_text=False):
    """The pinned official sampler unpatchifies once per completed flow step."""
    missing = object()
    previous = model.__dict__.get("unpatchify", missing)
    original = model.unpatchify
    completed = 0
    def wrapped(*args, **kwargs):
        nonlocal completed
        # Cancel before allocating even the cheap pixel reshape.
        if callback(completed, total):
            raise Cancelled("Generation stopped; incomplete image discarded.")
        result = original(*args, **kwargs)
        completed += 1
        if callback(completed, total):
            raise Cancelled("Generation stopped; incomplete image discarded.")
        if preview_callback is not None:
            def frame():
                # Real evolving pixels: noise to the exact final sample.
                return result
            preview_callback(frame, completed, total)
        return result

    model.unpatchify = wrapped
    def before_text(module, args):
        if callback(completed, total):
            raise Cancelled("Generation stopped during text review.")
    text_handle = model.language_model.register_forward_pre_hook(before_text) if check_text else None
    try:
        if callback(0, total):
            raise Cancelled("Generation stopped before sampling.")
        yield
    finally:
        if text_handle is not None:
            text_handle.remove()
        if previous is missing:
            del model.unpatchify
        else:
            model.unpatchify = previous


def to_images(tensor):
    from PIL import Image
    tensor = tensor.detach().float().add(1).mul(127.5).clamp(0, 255).to(torch.uint8).cpu()
    if tensor.ndim != 4 or tensor.shape[1] != 3:
        raise RuntimeError(f"Unexpected official image tensor shape: {tuple(tensor.shape)}")
    return [Image.fromarray(t.permute(1, 2, 0).numpy()) for t in tensor]


class Engine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.key = None
        self.mode = None
        self.adapter_key = None
        self.adapter = RuntimeAdapter()
        self.metrics = {}
        self.release_requested = threading.Event()
        self.release_epoch = 0

    def request_unload(self):
        self.release_epoch += 1
        self.release_requested.set()
        if self.model is None:
            return
        target = weakref.ref(self.model)
        self.release_requested.set()
        def release():
            with LOCK:
                if self.model is target():
                    self.unload()
        if LOCK.acquire(blocking=False):
            try:
                release()
            finally:
                LOCK.release()
        else:
            threading.Thread(target=release, name="SenseNova-unload", daemon=True).start()

    def unload(self):
        with LOCK:
            self.adapter.remove()
            self.model = self.tokenizer = self.key = self.adapter_key = None
            self.mode = None
            self.metrics = {}
            self.release_requested.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load(self, path, settings):
        release_epoch = self.release_epoch
        utils = upstream()
        p, resources, weight_bytes = resolve(path, settings.resources)
        if not torch.cuda.is_available():
            raise RuntimeError("SenseNova generation needs a compatible CUDA GPU.")
        checkpoint_key = identity(p)
        resource_key = checkpoint_key if p == resources else identity(resources, resources_only=True)
        key = (checkpoint_key, resource_key, settings.memory)
        if self.model is not None and self.key == key:
            return
        self.unload()
        free_bytes, _ = torch.cuda.mem_get_info()
        self.mode = memory_mode(free_bytes, weight_bytes, settings.memory)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            tensors = header(p) if p.suffix.lower() in (".safetensors", ".sft") else {}
            native_format = native_quant_format(tensors)
            quantized = any(k.endswith(".comfy_quant") for k in tensors)
            if native_format:
                if self.mode != "full":
                    raise ValueError("Native W8A8 needs full GPU residency. Use a smaller GGUF for offloading.")
                self.model, self.tokenizer = utils.load_model_and_tokenizer_for_format(
                    str(p), model_format=native_format, dtype=torch.bfloat16, device="cuda")
            elif p.suffix == ".gguf":
                from .gguf import load
                self.model, self.tokenizer = load(p, resources, "cuda" if self.mode == "full" else "cpu")
            elif quantized:
                from .quantized import load
                self.model, self.tokenizer = load(p, resources, "cuda" if self.mode == "full" else "cpu")
            else:
                self.model, self.tokenizer = utils.load_model_and_tokenizer(
                    str(p), model_resources=str(resources), dtype=torch.bfloat16,
                    device="cuda", for_offload=self.mode != "full",
                )
            self.model.eval()
            self.model.requires_grad_(False)
            if self.release_epoch != release_epoch:
                raise Cancelled("Checkpoint selection changed during loading.")
            if p.suffix == ".gguf":
                from .compat import repair_gguf_dtype_sentinels
                repaired = repair_gguf_dtype_sentinels(self.model)
                print(f"[Invisible-SenseNova] Repaired GGUF activation dtype sentinels: {repaired}")
            self.key = key
        except Exception:
            self.unload()
            raise
        torch.cuda.synchronize()
        self.metrics = {"load_seconds": time.perf_counter() - start,
                        "load_peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        print(f"[Invisible-SenseNova] Loaded {p.name}: {self.mode}, {self.metrics}")

    def configure_adapter(self, settings):
        from .paths import default_adapter
        adapter_path = settings.adapter or (default_adapter() if settings.fast else "")
        wanted = identity(adapter_path) if settings.fast and adapter_path else None
        if settings.fast and not wanted:
            raise ValueError("Fast mode requires the local official 8-step adapter path.")
        if wanted == self.adapter_key:
            return
        self.adapter.remove()
        self.adapter_key = None
        if wanted:
            from safetensors.torch import load_file
            count = self.adapter.attach(self.model, load_file(str(Path(adapter_path).resolve())))
            if self.mode == "full":
                for factors in self.adapter.factors:
                    factors[:] = [f.to(device="cuda", dtype=torch.bfloat16) for f in factors]
            self.adapter_key = wanted
            print(f"[Invisible-SenseNova] Fast adapter attached to {count} modules; base weights unchanged.")

    def offload(self):
        if self.mode == "full":
            return contextlib.nullcontext(self.model)
        if any(hasattr(m, "quant_format") or type(m).__name__ == "GGUFLinear" for m in self.model.modules()):
            from .streaming import BlockStream
            print("[Invisible-SenseNova] Packed weights: safe synchronous block streaming; full precision and steps retained.")
            return BlockStream(self.model)
        utils = upstream()
        kwargs = dict(layers_attr="language_model.model.layers", target_device=torch.device("cuda"),
                      keep_generation_resident=self.mode == "fast", fast_vram_fraction=0.90,
                      fast_vram_headroom_gib=2.0, fast_activation_reserve_gib=6.0)
        if self.mode == "low":
            return utils.offload_layers_sync(self.model, **kwargs)
        return utils.offload_layers_async(self.model, prefetch_count=2, **kwargs)

    def generate(self, *, prompt, width, height, steps, cfg, seed, settings, source=None, callback=lambda *_: False, preview_callback=None):
        original_callback = callback
        callback = lambda *args: self.release_requested.is_set() or original_callback(*args)
        with LOCK:
            if self.model is None:
                raise RuntimeError("Load a SenseNova checkpoint before generating.")
            if source is not None and settings.fast:
                raise ValueError("The official 8-step adapter is text-to-image only; disable Fast for editing.")
            self.configure_adapter(settings)
            self_correct = bool(getattr(settings, "self_correct", False))
            total_steps = steps * (2 if self_correct else 1)
            if self_correct:
                from .detect import release_version
                if release_version(self.key[0][0]) != "1.6" or settings.fast:
                    raise ValueError("Self-correction requires a U1.6 base checkpoint with Fast disabled.")
                head = getattr(getattr(self.model.language_model, "lm_head", None), "weight", None)
                if head is None or any(hasattr(m, "quant_format") or type(m).__name__ in {"GGUFLinear", "QuantLinear"} for m in self.model.modules()):
                    raise ValueError("Self-correction requires the complete dense U1.6 language head.")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            try:
                # Rotary tables survive requests. Offloading and reusing them requires
                # normal tensor version counters, even under a caller's inference scope.
                # The offload wrapper delegates bound methods to the underlying model.
                # Hook that owner so every sampled step reaches Forge in streaming modes.
                self.metrics.pop("self_correction_images", None)
                with (
                    torch.inference_mode(False),
                    torch.no_grad(),
                    self.offload() as model,
                    progress(self.model, total_steps, callback, preview_callback, check_text=self_correct),
                ):
                    kwargs = dict(image_size=(width, height), num_steps=steps, cfg_scale=cfg,
                                  timestep_shift=float(settings.shift), cfg_norm="none", cfg_interval=(0, 1),
                                  batch_size=1, seed=seed, think_mode=settings.think)
                    if self_correct:
                        from sensenova_u1.models.neo_unify.utils import SYSTEM_MESSAGE_FOR_GEN
                        kwargs.pop("batch_size")
                        kwargs["think_mode"] = False
                        _, revisions = model.interleave_gen(
                            self.tokenizer, prompt, images=[source.convert("RGB")] if source is not None else [],
                            max_images=2, system_message=SYSTEM_MESSAGE_FOR_GEN, verbose=False, **kwargs)
                        if not revisions:
                            raise RuntimeError("Self-correction returned no complete image.")
                        self.metrics["self_correction_images"] = len(revisions)
                        result = revisions[-1]
                    elif source is None:
                        if settings.think and getattr(getattr(model.language_model, "lm_head", None), "weight", None) is None:
                            raise ValueError("Think mode requires a complete language-model head; this checkpoint is pruned.")
                        packed = any(hasattr(m, "quant_format") or type(m).__name__ in {"GGUFLinear", "QuantLinear"} for m in model.modules())
                        batch_cfg = self.mode == "full" and not settings.fast and not self.adapter.handles and not packed
                        result = model.t2i_generate(self.tokenizer, prompt, cfg_batching=batch_cfg, **kwargs)
                    else:
                        result = model.it2i_generate(self.tokenizer, prompt, [source.convert("RGB")], **kwargs)
                    if callback(total_steps, total_steps):
                        raise Cancelled("Generation stopped; incomplete image discarded.")
                    if isinstance(result, tuple):
                        result = result[0]
                    images = to_images(result)
                torch.cuda.synchronize()
                self.metrics.update(generation_seconds=time.perf_counter() - started,
                                    generation_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                                    memory_mode=self.mode)
                print(f"[Invisible-SenseNova] Completed: {self.metrics}")
                return images
            except Exception:
                # Upstream may retain offload/KV state after an interrupted forward.
                # Discard the affected pipeline instead of reusing uncertain state.
                self.unload()
                raise


ENGINE = Engine()
