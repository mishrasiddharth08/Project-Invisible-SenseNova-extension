import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pi_sensenova.speed import U16_STEPS, validate_speed


class SpeedAdapterTests(unittest.TestCase):
    def test_verified_adapters_require_matching_recipe_and_release(self):
        with tempfile.TemporaryDirectory() as folder:
            adapter = Path(folder) / "adapter.safetensors"
            adapter.touch()
            for digest, steps in U16_STEPS.items():
                with (
                    self.subTest(steps=steps),
                    patch("pi_sensenova.speed._digest", return_value=digest),
                ):
                    validate_speed("1.6", adapter, steps, 1)
                    for version, count, cfg in (
                        ("1.6", 12 - steps, 1),
                        ("1.6", steps, 4),
                        ("1.5", steps, 1),
                    ):
                        with self.assertRaises(ValueError):
                            validate_speed(version, adapter, count, cfg)

    def test_u16_requires_explicit_adapter(self):
        with self.assertRaises(ValueError):
            validate_speed("1.6", "", 8, 1)
        validate_speed("1.5", "", 8, 1)
