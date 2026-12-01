"""DALI baseline (Linux only): camera path on the GPU. JPEG decode + crop fused on the GPU
(`decoders.image_slice`, DALI's own optimization), 16-bit depth PNG decoded and cropped on the
CPU, then resize (RGB linear antialiased, depth nearest), flip and color jitter on the GPU.

Same per-sample parameters as the other baselines (`draw_params`), so K is updated the same way
(computed in the source callback, like the others' per-sample K). No LiDAR: DALI has no point
cloud ops. Batches stay on the GPU as DALI TensorLists (no torch conversion: CPU torch here).
"""

import numpy as np
from common import draw_params, read_manifest, update_k
from nvidia.dali import fn, pipeline_def, types


class DaliLoader:
    """Re-iterable; each `iter()` yields one epoch of batches. The source cycles epochs, so
    DALI keeps prefetching across epoch boundaries."""

    def __init__(self, manifest: str, threads: int, batch_size: int, seed: int,
                 out_size: tuple[int, int], prefetch: int = 2):
        self.rows, self.batch_size, self.seed = read_manifest(manifest), batch_size, seed
        self.out_w, self.out_h = out_size
        self._samples = self._sample_stream()
        self.pipe = self._build(batch_size=batch_size, num_threads=max(threads, 1), device_id=0,
                                prefetch_queue_depth=prefetch)
        self.pipe.build()

    def _sample_stream(self):
        epoch = 0
        while True:
            order = np.random.default_rng((self.seed, epoch)).permutation(len(self.rows))
            for i in order:
                r = self.rows[i]
                p = draw_params(self.seed, epoch, int(i), r["width"], r["height"],
                                self.out_w, self.out_h)
                update_k(r["K"], p, self.out_w, self.out_h)
                yield r, p
            epoch += 1

    def _source(self):
        cols = [[] for _ in range(8)]
        for _ in range(self.batch_size):
            r, p = next(self._samples)
            values = (np.fromfile(r["rgb"], dtype=np.uint8), np.fromfile(r["depth"], dtype=np.uint8),
                      np.array([p["x0"], p["y0"]], np.float32), np.array([p["w"], p["h"]], np.float32),
                      np.array(int(p["flip"]), np.int32), np.array(p["brightness"], np.float32),
                      np.array(p["contrast"], np.float32), np.array(p["saturation"], np.float32))
            for c, v in zip(cols, values):
                c.append(v)
        return cols

    @pipeline_def
    def _build(self):
        jpg, png, anchor, shape, flip, b, c, s = fn.external_source(
            source=self._source, num_outputs=8, batch=True)
        px = {"axis_names": "WH", "normalized_anchor": False, "normalized_shape": False}
        rgb = fn.decoders.image_slice(jpg, anchor, shape, device="mixed", output_type=types.RGB,
                                      **px)
        depth = fn.decoders.image(png, device="cpu", output_type=types.ANY_DATA,
                                  dtype=types.UINT16)
        depth = fn.slice(depth, anchor, shape, **px).gpu()
        rgb = fn.resize(rgb, resize_x=self.out_w, resize_y=self.out_h,
                        interp_type=types.INTERP_LINEAR, antialias=True)
        depth = fn.resize(depth, resize_x=self.out_w, resize_y=self.out_h,
                          interp_type=types.INTERP_NN, antialias=False)
        rgb, depth = fn.flip(rgb, horizontal=flip), fn.flip(depth, horizontal=flip)
        rgb = fn.color_twist(rgb, brightness=b, contrast=c, saturation=s)
        return rgb, depth

    def __iter__(self):
        for _ in range(len(self.rows) // self.batch_size):
            yield self.pipe.run()
