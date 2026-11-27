# Vendored SenseNova runtime

Source: https://github.com/OpenSenseNova/SenseNova-U1

Revision: `d2d9bd1426670bc46b5a344b7da4b9a888b8d6df` (retrieved 2026-11-27).

The `src/sensenova_u1` package is copied from this revision without source changes.
The upstream Apache License 2.0 is retained in `LICENSE`. Extension integration
lives outside this package in `pi_sensenova`.

The official self-correction example uses `interleave_gen`, `think_mode=False`
and `SYSTEM_MESSAGE_FOR_GEN`. This extension limits the model to two images and
returns the last complete image. The model may return one image without a
revision. This integration has CPU orchestration tests; U1.6 GPU generation and
image quality have not been validated here.
