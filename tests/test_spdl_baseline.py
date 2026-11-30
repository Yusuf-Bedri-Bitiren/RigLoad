"""The SPDL baseline delivers every sample once per epoch, deterministically."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("spdl.pipeline")
pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from baseline_spdl import SpdlLoader  # noqa: E402


class Indices:
    def __len__(self):
        return 100

    def __getitem__(self, i):
        return i


def test_every_sample_once_per_epoch():
    loader = SpdlLoader(Indices(), threads=4, batch_size=10, seed=0)
    # 4 threads finish out of order, so compare sorted epochs
    e0, e1 = (sorted(int(x) for b in loader for x in b) for _ in range(2))
    assert e0 == e1 == list(range(100))


def test_epochs_reshuffle_and_seed_fixes_the_order():
    a, b = SpdlLoader(Indices(), 1, 10, seed=3), SpdlLoader(Indices(), 1, 10, seed=3)
    first = [int(x) for batch in a for x in batch]
    assert first == [int(x) for batch in b for x in batch]  # 1 thread: order is the shuffle
    assert first != [int(x) for batch in a for x in batch]  # next epoch differs
    assert first != list(range(100))
