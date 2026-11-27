`u16_official_config.json` is the configuration from
https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT/blob/8f582699bac7f1e5362df2a776397d0e1a963b6c/config.json
(Apache 2.0; license retained at `vendor/SenseNova-U1/LICENSE`).

`test_u16_runtime_cpu.py` shrinks dimensions and replaces the pixel head for a
small deterministic random-weight model. A stub tokenizer and forced image
token exercise the real vendored two-image interleave path and preview tensor
parity. This offline CPU test verifies runtime mechanics; it does not validate
released model weights, tokenizer quality, GPU performance or image quality.
