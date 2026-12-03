from rigload._rigload import (
    EpochIterator,
    Loader,
    augment_sample,
    decode_depth,
    decode_rgb,
    hello,
    load_sample,
)

from importlib.metadata import version as _version

__version__ = _version("rigload")
__all__ = ["EpochIterator", "Loader", "augment_sample", "decode_depth", "decode_rgb", "hello",
           "load_sample", "to_torch", "__version__"]


def to_torch(batch: dict, pin_memory: bool = False) -> dict:
    """A batch's arrays as torch tensors (other values unchanged).

    Without pin_memory nothing is copied: torch.from_numpy shares the buffers Rust filled.
    pin_memory=True copies each array once into page-locked memory, so that
    `.to("cuda", non_blocking=True)` can overlap the transfer with compute. Measured on an
    RTX 3050 laptop (docs/DESIGN.md), that copy costs more in the calling thread than it saves
    (pin + transfer ~27 ms vs. a plain transfer ~15 ms per 80 MB batch), so leave it off unless
    you measure otherwise. Normalize on the GPU, where it is cheap, e.g.
    `x = t["rgb"].to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)`.
    """
    import numpy as np
    import torch  # only needed here; rigload itself doesn't depend on torch

    out = {}
    for key, value in batch.items():
        if isinstance(value, np.ndarray):
            value = torch.from_numpy(value)
            if pin_memory:
                value = value.pin_memory()
        out[key] = value
    return out
