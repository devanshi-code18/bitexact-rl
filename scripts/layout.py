# which TTGIR layout does _topk_log_softmax_kernel get for bf16 vs fp32 logits?
import re, torch, triton
from vllm.v1.worker.gpu.sample import logprob as L
for dt in (torch.bfloat16, torch.float32):
    x = torch.randn(4, 151936, device="cuda").to(dt); ids = torch.zeros(4, 1, dtype=torch.int64, device="cuda")
    out = torch.empty(4, 1, device="cuda")
    k = L._topk_log_softmax_kernel[(4,)](out, x, x.stride(0), ids, ids.stride(0), 1, x.shape[1], BLOCK_SIZE=1024, TOPK_BLOCK_SIZE=1)
    ttgir = k.asm["ttgir"]
    lay = sorted(set(re.findall(r"#blocked\d* = #ttg\.blocked<\{sizePerThread = \[[^\]]*\][^>]*>", ttgir)))
    print(dt, "num_warps", k.metadata.num_warps, *lay, sep="\n  ")
