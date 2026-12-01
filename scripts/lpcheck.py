# Which logprob implementations agree bitwise with vLLM's returned (raw, bf16-input) logprobs?
import os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.environ.get("F", "."), "batch_invariant_ops"))
from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs
from vllm.model_executor.determinism import batch_invariant as vbi
import batch_invariant_ops as tm
p3 = torch.load(sys.argv[1], weights_only=False)
lg = torch.cat([r["logits"] for r in p3]).cuda()          # bf16 [M, V], vLLM's own logits
ids = lg.float().argmax(-1, keepdim=True)
ids[::2] = torch.randint(0, lg.shape[1], (ids[::2].shape[0], 1), device="cuda")
ref = compute_token_logprobs(lg, ids)[:, 0]                # what vLLM returns (raw mode)
cands = {
  "vllm kernel, fp32 input (processed path / #68569)": compute_token_logprobs(lg.float(), ids)[:, 0],
  "vLLM BI log_softmax(logits.float())": vbi.log_softmax(lg.float(), -1).gather(1, ids)[:, 0],
  "torch.log_softmax(logits.float()) (cuDNN/ATen)": torch.log_softmax(lg.float(), -1).gather(1, ids)[:, 0],
}
with tm.set_batch_invariant_mode():
    cands["TM batch_invariant_ops log_softmax(logits.float())"] = torch.log_softmax(lg.float(), -1).gather(1, ids)[:, 0]
    cands["TM mode -F.cross_entropy(logits.float()) (torchtitan)"] = -F.cross_entropy(lg.float(), ids[:, 0], reduction="none")
fp32 = cands["vllm kernel, fp32 input (processed path / #68569)"]
print(f"rows {lg.shape[0]}")
for k, v in cands.items():
    ne = int((v.view(torch.int32) != ref.view(torch.int32)).sum()); ne32 = int((v.view(torch.int32) != fp32.view(torch.int32)).sum())
    print(f"{k:58s} vs vLLM raw: {ne:4d} rows differ | vs fp32 kernel: {ne32:4d}")
