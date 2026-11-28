"""Step 7: batches reach torch without copies (docs/DESIGN.md lists every copy that remains)."""

from pathlib import Path

import numpy as np
import pytest

import rigload

torch = pytest.importorskip("torch")
MANIFEST = Path(__file__).resolve().parent / "fixtures" / "synthetic" / "manifest.jsonl"


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "augment"])
def batch(request):
    loader = rigload.Loader(MANIFEST, batch_size=4, num_threads=2, augment=request.param,
                            lidar=True)
    return next(iter(loader))


def owner(a: np.ndarray):
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a.base


def test_numpy_arrays_are_rusts_buffers(batch):
    """from_vec hands the Rust Vec to NumPy: no array owns a copy, the owner is rust-numpy's
    container for a moved Vec, and the reshape to (B, H, W, C) is a view."""
    for key in ("rgb", "depth", "depth_sparse", "points", "K"):
        a = batch[key]
        assert not a.flags.owndata and a.flags.c_contiguous, key
        assert type(owner(a)).__name__ == "PySliceContainer", (key, type(owner(a)))


def test_to_torch_shares_memory(batch):
    t = rigload.to_torch(batch)
    for key, a in batch.items():
        if isinstance(a, np.ndarray):
            assert t[key].data_ptr() == a.ctypes.data, key
    assert t["ids"] is batch["ids"]
    t["rgb"][0, 0, 0, 0] ^= 1  # a write through the tensor shows up in the NumPy array
    assert t["rgb"][0, 0, 0, 0] == batch["rgb"][0, 0, 0, 0]
    t["rgb"][0, 0, 0, 0] ^= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pinned_copy_and_gpu_normalize(batch):
    t = rigload.to_torch(batch, pin_memory=True)
    assert t["rgb"].is_pinned() and t["points"].is_pinned()
    assert t["rgb"].data_ptr() != batch["rgb"].ctypes.data  # the one documented copy
    x = t["rgb"].to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    ref = batch["rgb"].transpose(0, 3, 1, 2).astype(np.float32) / 255
    np.testing.assert_allclose(x.cpu().numpy(), ref, rtol=0, atol=1e-6)  # GPU div: 1 ulp
    d = t["depth"].to("cuda", non_blocking=True).float()  # uint16 converts on the GPU
    np.testing.assert_array_equal(d.cpu().numpy(), batch["depth"].astype(np.float32))
