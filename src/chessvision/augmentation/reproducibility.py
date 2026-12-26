"""Independent of task order, worker count and global NumPy state."""

import json
from hashlib import blake2b


def derive(seed: int, version: str, sample_id: str, epoch: int, view: int = 0) -> int:
    if (
        any(type(n) is not int or n < 0 for n in (seed, epoch, view))
        or not isinstance(version, str)
        or not version
        or not isinstance(sample_id, str)
        or not sample_id
    ):
        raise ValueError("Invalid seed, version, sample, epoch or view")
    key = json.dumps([seed, version, sample_id, epoch, view], separators=(",", ":"))
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest())
