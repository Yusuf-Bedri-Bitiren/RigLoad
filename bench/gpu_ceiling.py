"""GPU-only training speed of bench/train.py's model (random tensors, no loader): the ceiling
every loader is measured against in Step 10. CL=0 for NCHW (used by train.py), default
channels_last. Logs: bench/results/step10_gpu_ceiling_*.log."""
import sys, time, torch
sys.path.insert(0, "bench")
from train import DepthNet
import torch.nn.functional as F
torch.backends.cudnn.benchmark = True
import os; cl = os.environ.get("CL", "1") == "1"; m = DepthNet().cuda(); m = m.to(memory_format=torch.channels_last) if cl else m
opt = torch.optim.AdamW(m.parameters(), 1e-4); sc = torch.amp.GradScaler()
for size, bs in (((256, 704), 16), ((128, 352), 16)):
    x = torch.randn(bs, 3, *size, device="cuda"); x = x.contiguous(memory_format=torch.channels_last) if cl else x
    t = torch.rand(bs, 1, *size, device="cuda") * 50
    for i in range(25):
        if i == 5: torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.l1_loss(m(x).float(), t)
        opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 20
    print(f"{size[1]}x{size[0]} batch {bs}: {dt*1e3:.0f} ms/step, {bs/dt:.0f} samples/s (GPU only, channels_last={cl})")

