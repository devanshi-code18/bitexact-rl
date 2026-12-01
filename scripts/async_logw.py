# async_logw.py RES_DIR: facts from the per-token dumps (<run>.logw.pt) quoted in RESULTS.md:
#   - default arm, k=0: per-response token-mean ratio (kernel term only) and |log w| shares
#   - default arm, k>0: correlation between the kernel and weight-lag terms
# needs torch (run in the experiment venv).
import sys

import torch

RES = sys.argv[1]


def dump(n):
    return torch.load(f"{RES}/{n}.logw.pt")


for n in ["default_lag0_unclipped_s0", "default_lag0_unclipped_s1"]:
    D = dump(n)
    k = torch.cat([d["kern"].float() for d in D])
    rm = torch.tensor([float(p.double().exp().mean()) for d in D for p in d["kern"].float().split(d["lens"])])
    print(f"{n}: tokens {k.numel():,}, mean |log w| {k.abs().mean():.4f} nats, |log w| > 0.1 on "
          f"{100 * (k.abs() > 0.1).float().mean():.2f}% of tokens; per-response mean w: p1 {rm.quantile(0.01):.4f}, "
          f"p99 {rm.quantile(0.99):.4f}, min {rm.min():.4f}, max {rm.max():.4f} ({rm.numel():,} responses)")
for n in ["default_lag1_unclipped_s0", "default_lag1_unclipped_s1", "default_lag4_unclipped_s0_lr5e-7", "default_lag4_unclipped_s0"]:
    D = [d for d in dump(n) if d["step"] >= 4]
    t = torch.cat([d["logw"].float() for d in D])
    k = torch.cat([d["kern"].float() for d in D])
    lag = t - k
    print(f"{n}: corr(kernel term, lag term) {float(torch.corrcoef(torch.stack([k, lag]))[0, 1]):.3f} over {t.numel():,} tokens")
