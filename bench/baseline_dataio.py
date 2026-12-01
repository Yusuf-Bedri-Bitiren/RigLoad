"""dataio-rs baseline (Linux only): RGB through dataio's native Rust pipeline.

dataio has no 16-bit image mode, so depth can't go through it: this baseline does RGB only
(decode, crop, resize, flip, color jitter), less work per sample than rigload's RGB + depth.
Crop window and flip come from `draw_params` as per-record columns, so K is updated the same
way as in the other baselines (computed in the record factory).

dataio's CPU pool is process-wide (DATAIO_CPU_WORKERS, read at import), so bench.py runs one
thread count per process for this loader.
"""

import numpy as np
from common import draw_params, read_manifest, update_k


class DataioLoader:
    def __init__(self, manifest: str, batch_size: int, seed: int, out_size: tuple[int, int],
                 prefetch: int = 2):
        import dataio

        self.rows, self.seed, self.epoch = read_manifest(manifest), seed, 0
        self.out_w, self.out_h = out_size
        col, cond = dataio.col, dataio.Cond.col
        self.pipe = dataio.pipeline(
            dataio.slot("rgb").decode_image(mode="rgb")
            .apply(dataio.Transform.crop(y=col("y0"), x=col("x0"), h=col("h"), w=col("w")),
                   dataio.Transform.resize(h=self.out_h, w=self.out_w, interp="bilinear"))
            .when(cond("flip").eq(1)).then(dataio.Transform.hflip(prob=1.0))
            .apply(dataio.Transform.color_jitter(brightness=0.2, contrast=0.2, saturation=0.2)),
            dataio.batch(batch_size, drop_last=True, prefetch=prefetch),
        )

    def _records(self):
        epoch = self.epoch
        self.epoch += 1
        for i in np.random.default_rng((self.seed, epoch)).permutation(len(self.rows)):
            r = self.rows[i]
            p = draw_params(self.seed, epoch, int(i), r["width"], r["height"],
                            self.out_w, self.out_h)
            update_k(r["K"], p, self.out_w, self.out_h)
            yield {"rgb": r["rgb"], "x0": p["x0"], "y0": p["y0"], "w": p["w"], "h": p["h"],
                   "flip": int(p["flip"])}

    def __iter__(self):
        with self.pipe.bind(self._records).run("numpy") as loader:
            yield from loader
