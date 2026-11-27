import ast
import contextlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_sensenova.engine import Engine, Cancelled


class FakeModel(torch.nn.Module):
    def __init__(self, empty=False):
        super().__init__()
        self.language_model = torch.nn.Linear(1, 1)
        self.language_model.lm_head = torch.nn.Linear(1, 1)
        self.empty = empty
        self.received = None

    def unpatchify(self, pixels):
        return pixels

    def interleave_gen(self, tokenizer, prompt, **kwargs):
        self.received = kwargs
        for image in range(2):
            self.language_model(torch.ones(1, 1))
            for _ in range(kwargs["num_steps"]):
                self.unpatchify(torch.zeros(1, 3, 32, 32))
        return "review", [] if self.empty else [
            torch.zeros(1, 3, 32, 32),
            torch.ones(1, 3, 32, 32),
        ]


class U16EngineTests(unittest.TestCase):
    def test_official_interleave_signature_and_bound(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "vendor/SenseNova-U1/src/sensenova_u1/models/neo_unify/modeling_neo_chat.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"))
        method = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "interleave_gen"
        )
        names = {a.arg for a in method.args.args}
        self.assertTrue(
            {
                "max_images",
                "images",
                "system_message",
                "think_mode",
                "seed",
                "num_steps",
            }
            <= names
        )
        self.assertFalse(
            any(
                isinstance(n, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "max_images" for t in n.targets
                )
                for n in ast.walk(method)
            )
        )

    def run_self_correct(self, empty=False):
        engine = Engine()
        engine.model = FakeModel(empty)
        engine.key = (("SenseNova-U1.6", ()), (), "Full")
        engine.mode = "full"
        opts = types.SimpleNamespace(self_correct=True, fast=False, shift=3, think=True)
        updates = []
        module = types.ModuleType("sensenova_u1.models.neo_unify.utils")
        module.SYSTEM_MESSAGE_FOR_GEN = "official system message"
        with (
            patch("pi_sensenova.detect.release_version", return_value="1.6"),
            patch.object(engine, "configure_adapter"),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=0),
            patch.dict(sys.modules, {"sensenova_u1.models.neo_unify.utils": module}),
        ):
            result = engine.generate(
                prompt="poster",
                width=32,
                height=32,
                steps=2,
                cfg=4,
                seed=7,
                settings=opts,
                callback=lambda n, t: updates.append((n, t)) or False,
            )
        return engine, result, updates

    def test_self_correct_uses_official_defaults_and_last_image(self):
        engine, result, updates = self.run_self_correct()
        self.assertEqual(engine.model.received["max_images"], 2)
        self.assertFalse(engine.model.received["think_mode"])
        self.assertEqual(engine.model.received["seed"], 7)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].getpixel((0, 0)), (255, 255, 255))
        self.assertIn((4, 4), updates)
        self.assertFalse(engine.model.language_model._forward_pre_hooks)

    def test_empty_output_errors(self):
        with self.assertRaisesRegex(RuntimeError, "no complete image"):
            self.run_self_correct(empty=True)

    def test_offloaded_preview_hook_runs_on_bound_sampler_owner(self):
        model = FakeModel()
        engine = Engine()
        engine.model, engine.mode = model, "fast"

        class OffloadWrapper:
            def __getattr__(self, name):
                return getattr(model, name)

        def sample(*args, **kwargs):
            pixels = torch.zeros(1, 3, 32, 32)
            for _ in range(kwargs["num_steps"]):
                model.unpatchify(pixels)
            return pixels

        model.t2i_generate = sample
        frames = []
        settings = types.SimpleNamespace(self_correct=False, fast=False, think=False, shift=3)
        with (
            patch.object(engine, "configure_adapter"),
            patch.object(engine, "offload", return_value=contextlib.nullcontext(OffloadWrapper())),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=0),
        ):
            engine.generate(prompt="mug", width=32, height=32, steps=3, cfg=4,
                            seed=7, settings=settings,
                            preview_callback=lambda frame, step, total: frames.append(step))
        self.assertEqual(frames, [1, 2, 3])

    def test_cfg_batching_only_dense_full_unadapted(self):
        for mode, fast, packed, adapted, expected in [
            ("full", False, False, False, True),
            ("low", False, False, False, False),
            ("full", True, False, False, False),
            ("full", False, True, False, False),
            ("full", False, False, True, False),
        ]:
            with self.subTest(mode=mode, fast=fast, packed=packed, adapted=adapted):
                engine = Engine()
                model = FakeModel()
                if packed:
                    model.packed = type("QuantLinear", (torch.nn.Module,), {})()
                calls = []
                model.t2i_generate = lambda *args, **kw: (
                    calls.append(kw) or torch.zeros(1, 3, 32, 32)
                )
                engine.model = model
                engine.mode = mode
                if adapted:
                    engine.adapter.handles = [object()]
                settings = types.SimpleNamespace(
                    self_correct=False, fast=fast, think=False, shift=3
                )
                with (
                    patch.object(engine, "configure_adapter"),
                    patch.object(
                        engine, "offload", return_value=contextlib.nullcontext(model)
                    ),
                    patch("torch.cuda.synchronize"),
                    patch("torch.cuda.reset_peak_memory_stats"),
                    patch("torch.cuda.max_memory_allocated", return_value=0),
                ):
                    engine.generate(
                        prompt="poster",
                        width=32,
                        height=32,
                        steps=2,
                        cfg=4,
                        seed=7,
                        settings=settings,
                    )
                self.assertEqual(calls[0]["cfg_batching"], expected)

    def test_second_generation_can_reuse_versioned_rotary_cache(self):
        engine = Engine()
        model = engine.model = FakeModel()
        engine.mode = "full"

        def sample(*args, **kwargs):
            if hasattr(model, "rotary_table"):
                self.assertGreaterEqual(model.rotary_table._version, 0)
            else:
                model.register_buffer("rotary_table", torch.ones(4))
            self.assertFalse(torch.is_grad_enabled())
            return torch.zeros(1, 3, 32, 32)

        model.t2i_generate = sample
        settings = types.SimpleNamespace(self_correct=False, fast=False, shift=3, think=False)
        with (
            torch.inference_mode(),
            patch.object(engine, "configure_adapter"),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=0),
        ):
            for _ in range(2):
                engine.generate(prompt="poster", width=32, height=32, steps=2,
                                cfg=4, seed=7, settings=settings)
            self.assertTrue(torch.is_inference_mode_enabled())

    def test_selection_change_during_initial_load_cancels(self):
        engine = Engine()

        def loading(*args, **kwargs):
            self.assertIsNone(engine.model)
            engine.request_unload()
            return FakeModel(), object()

        utils = types.SimpleNamespace(load_model_and_tokenizer=loading)
        with (
            patch("pi_sensenova.engine.upstream", return_value=utils),
            patch(
                "pi_sensenova.engine.resolve",
                return_value=(Path("model.safetensors"), Path("."), 10),
            ),
            patch("pi_sensenova.engine.identity", return_value=("test", ())),
            patch("pi_sensenova.engine.header", return_value={}),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(100000000000, 100000000000)),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
        ):
            with self.assertRaises(Cancelled):
                engine.load(
                    "model.safetensors",
                    types.SimpleNamespace(resources="", memory="Full"),
                )
        self.assertIsNone(engine.model)


if __name__ == "__main__":
    unittest.main()
