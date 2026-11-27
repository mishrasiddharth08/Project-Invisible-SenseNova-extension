"""Match official distilled U1.6 adapters to their step count before GPU work."""

import hashlib
from functools import lru_cache
from pathlib import Path

U16_STEPS = {
    "81bb35c2be3ac58ef68ba3583487e9c1be43cf0b75678fb1dcc7538a4453343d": 4,
    "b93018ce4e9fb45388eb5117009f1c33031d6de8ddc254b00e60ba5ed74f2eb9": 8,
}


@lru_cache(maxsize=8)
def _digest(path, size, mtime):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def validate_speed(version, adapter, steps, cfg):
    expected = None
    if adapter:
        path = Path(adapter).expanduser().resolve()
        stat = path.stat()
        expected = U16_STEPS.get(_digest(path, stat.st_size, stat.st_mtime_ns))
    if version == "1.6":
        if expected is None or steps != expected or cfg != 1:
            raise ValueError(
                "U1.6 Fast needs its official Python LoRA, matching 4 or 8 steps, and CFG 1."
            )
    elif expected or version == "1":
        raise ValueError(
            "Speed adapter and base checkpoint must belong to the same supported release."
        )
    elif steps != 8 or not 1 <= cfg <= 3:
        raise ValueError("The U1.5 fast adapter requires 8 steps and CFG 1–3.")
