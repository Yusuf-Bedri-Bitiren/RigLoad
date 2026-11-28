"""Sanity check: host->GPU bandwidth with CUDA events, pinned vs pageable, 53 MB tensor."""
import torch

print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0))
x = torch.randint(0, 255, (53_000_000,), dtype=torch.uint8)
p = x.pin_memory()
dev = torch.device("cuda")
for name, src, nb in (("pinned", p, True), ("pageable", x, False)):
    times = []
    for _ in range(12):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        y = src.to(dev, non_blocking=nb)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times = sorted(times[2:])
    print(f"{name}: median {times[len(times)//2]:.2f} ms = {53 / times[len(times)//2]:.1f} GB/s, min {times[0]:.2f} ms")
    assert torch.equal(y.cpu(), x)
