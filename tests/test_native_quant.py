import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from pi_sensenova.detect import header, native_quant_format
from pi_sensenova.engine import upstream


class NativeQuantTests(unittest.TestCase):
    def test_official_loader_keeps_weights_packed(self):
        upstream()
        from sensenova_u1.utils import quant_runtime

        for fmt, dtype in (("int8-convrot", torch.int8), ("fp8", torch.float8_e4m3fn)):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "checkpoint.safetensors"
                spec = {
                    "schema": "sensenova-w8a8-v2",
                    "format": fmt,
                    "layers": {"block.linear": {}},
                }
                state = {
                    "block.linear.weight": torch.eye(32).to(dtype),
                    "block.linear.weight_scale": torch.ones(32, 1),
                }
                save_file(state, str(path), metadata={"quantization": json.dumps(spec)})
                self.assertEqual(native_quant_format(header(path)), fmt)
                model = torch.nn.Module()
                model.block = torch.nn.Module()
                model.block.linear = torch.nn.Linear(32, 32, bias=False)
                with (
                    patch.object(quant_runtime.AutoConfig, "from_pretrained"),
                    patch.object(
                        quant_runtime.AutoModel, "from_config", return_value=model
                    ),
                    patch.object(quant_runtime.AutoTokenizer, "from_pretrained"),
                ):
                    model, _ = quant_runtime.load_quant(str(path), "cpu")
                self.assertIsInstance(model.block.linear, quant_runtime.QuantLinear)
                self.assertEqual(model.block.linear.weight.dtype, dtype)

    def test_unrelated_exporter_metadata_falls_through(self):
        self.assertIsNone(
            native_quant_format({"__metadata__": {"quantization": "custom"}})
        )
