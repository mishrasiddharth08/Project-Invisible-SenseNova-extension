"""Reduced official A3B configs: real bundled MoE construction and reload on CPU.

Fixtures: official base 7844edafe0db19556aa55f7d658f4f71e7973a95;
SFT 9903bbe7423ceb8bbe160ad15f16c26094504f9a. No checkpoint weights downloaded.
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/SenseNova-U1/src"))


class A3BCPUTests(unittest.TestCase):
    def test_base_and_sft_sharded_snapshot_moe_roundtrip(self):
        import torch
        import sensenova_u1
        from transformers import AutoModel
        from sensenova_u1.models.neo_unify.configuration_neo_chat import (
            NEOChatConfig,
            NEOMoELLMConfig,
        )
        from sensenova_u1.models.neo_unify.modeling_qwen3_moe import Qwen3MoeForCausalLM

        torch.set_num_threads(1)
        for name in ("a3b-config.json", "a3b-sft-config.json"):
            with self.subTest(name=name):
                data = json.loads((ROOT / "tests/fixtures" / name).read_text())
                self.assertEqual(data["llm_config"]["num_experts"], 128)
                self.assertEqual(data["llm_config"]["gen_num_experts"], 32)
                data["llm_config"].update(
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    vocab_size=64,
                    num_experts=2,
                    gen_num_experts=2,
                    num_experts_per_tok=1,
                    gen_num_experts_per_tok=1,
                    moe_intermediate_size=16,
                    gen_moe_intermediate_size=16,
                )
                data["vision_config"].update(
                    hidden_size=16,
                    llm_hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=32,
                    patch_size=2,
                )
                data["patch_size"] = 2
                config = NEOChatConfig(**data)
                self.assertIsInstance(config.llm_config, NEOMoELLMConfig)
                model = AutoModel.from_config(config).float().eval()
                self.assertIsInstance(model.language_model, Qwen3MoeForCausalLM)
                self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))
                layer = model.language_model.model.layers[0]
                hidden = torch.randn(1, 3, 16)
                with torch.no_grad():
                    understood = layer.mlp(hidden)
                    generated = layer.mlp_mot_gen(hidden)
                self.assertEqual(understood.shape, hidden.shape)
                self.assertTrue(torch.isfinite(generated).all())
                with tempfile.TemporaryDirectory() as tmp:
                    model.save_pretrained(tmp, max_shard_size="100KB")
                    self.assertTrue(
                        (Path(tmp) / "model.safetensors.index.json").is_file()
                    )
                    # Use the original official-style scalar config, as the real
                    # snapshot loader does; the upstream config serializer wraps
                    # vision.downsample_ratio in a list on save.
                    loaded = AutoModel.from_pretrained(
                        tmp, config=NEOChatConfig(**data), dtype=torch.float32
                    ).eval()
                    with torch.no_grad():
                        actual = loaded.language_model.model.layers[0].mlp_mot_gen(
                            hidden
                        )
                    torch.testing.assert_close(actual, generated)


if __name__ == "__main__":
    unittest.main()
