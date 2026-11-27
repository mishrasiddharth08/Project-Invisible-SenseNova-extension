"""CPU mechanics only: shrunk official config, random weights, stub tokenizer."""

import unittest


class TinyU16RuntimeTest(unittest.TestCase):
    def test_real_interleave_preview_parity(self):
        import json, pathlib, sys, torch

        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        p = pathlib.Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(p / "vendor/SenseNova-U1/src"))
        sys.path.insert(0, str(p))
        from sensenova_u1.models.neo_unify.configuration_neo_chat import NEOChatConfig
        from sensenova_u1.models.neo_unify.modeling_neo_chat import NEOChatModel
        from sensenova_u1.models.neo_unify.utils import SYSTEM_MESSAGE_FOR_GEN
        from pi_sensenova.engine import progress

        d = json.loads((p / "tests/fixtures/u16_official_config.json").read_text())
        d["llm_config"].update(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=32,
            max_position_embeddings=256,
            max_position_embeddings_hw=256,
            use_cache=True,
            bos_token_id=1,
            eos_token_id=3,
        )
        d["vision_config"].update(hidden_size=32, llm_hidden_size=32)
        d.update(use_pixel_head=False, fm_head_dim=32, eos_token_id=3, pad_token_id=0)
        torch.manual_seed(7)
        model = NEOChatModel(NEOChatConfig(**d)).eval().to(torch.bfloat16)

        class Tokenizer:
            def convert_tokens_to_ids(self, s):
                return {"<img>": 2, "</img>": 4, "<IMG_CONTEXT>": 5}.get(s, 3)

            def __call__(self, s, return_tensors=None):
                return {"input_ids": torch.tensor([[1, 1, 1]])}

            def decode(self, ids, **kwargs):
                return "text"

        tok = Tokenizer()

        def force_image(module, args, result):
            result.logits.fill_(-100)
            result.logits[..., 2] = 100
            return result

        handle = model.language_model.register_forward_hook(force_image)

        def run(preview):
            updates = []
            with (
                torch.inference_mode(),
                progress(
                    model, 4, lambda a, b: updates.append((a, b)) or False, preview
                ),
            ):
                text, images = model.interleave_gen(
                    tok,
                    "poster",
                    images=[],
                    max_images=2,
                    system_message=SYSTEM_MESSAGE_FOR_GEN,
                    think_mode=False,
                    image_size=(32, 32),
                    num_steps=2,
                    cfg_scale=1,
                    seed=7,
                )
            return text, images, updates

        text, images, updates = run(None)
        frames = []
        _, again, _ = run(lambda frame, *args: frames.append(frame().clone()))
        assert len(images) == 2 and len(frames) == 4
        assert all(torch.equal(a, b) for a, b in zip(images, again))
        assert updates[-1] == (4, 4)
        assert all(torch.isfinite(x).all() for x in images)
        handle.remove()
        print(
            "PASS real tiny dense U1.6 interleave: 2 images, 4 steps, finite pixels, preview tensor parity; CPU random weights and stub tokenizer only"
        )


if __name__ == "__main__":
    unittest.main()
