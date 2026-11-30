"""SPDL baseline: the torchvision baseline's exact per-sample work (decode, transforms.v2,
K update, NumPy LiDAR), run on SPDL's thread pipeline instead of DataLoader processes.

This isolates SPDL's claim (threads instead of processes) on our workload. SPDL's own
FFmpeg-based image decoders are not used: they would change the decode, not the scheduling.
"""

import numpy as np
from spdl.pipeline import PipelineBuilder
from torch.utils.data import default_collate


class SpdlLoader:
    """Re-iterable: each `iter()` is one epoch, shuffled from (seed, epoch) like DataLoader."""

    def __init__(self, dataset, threads: int, batch_size: int, seed: int, buffer: int = 2):
        self.dataset, self.threads, self.batch_size = dataset, max(threads, 1), batch_size
        self.seed, self.buffer, self.epoch = seed, buffer, 0
        if getattr(dataset, "lidar", False):
            from baseline_torch import collate_lidar as collate
        else:
            collate = default_collate
        self.collate = collate

    def __iter__(self):
        order = np.random.default_rng((self.seed, self.epoch)).permutation(len(self.dataset))
        self.epoch += 1
        pipeline = (
            PipelineBuilder()
            .add_source(order.tolist())
            .pipe(self.dataset.__getitem__, concurrency=self.threads)
            .aggregate(self.batch_size, drop_last=True)
            .pipe(self.collate)
            .add_sink(self.buffer)
            .build(num_threads=self.threads)
        )
        with pipeline.auto_stop():
            yield from pipeline.get_iterator(timeout=300)
