# probe4: are returned logprobs batch invariant w.r.t. OTHER requests' sampling params?
# A = (T=1.0, seed 7). Run A alone, then A next to B = (T=0.7, seed 8).
import json
import os
import sys

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODE = sys.argv[1]  # raw_logprobs | processed_logprobs
llm = LLM(model="Qwen/Qwen3-1.7B", dtype="bfloat16", gpu_memory_utilization=0.3,
          max_model_len=2048, seed=0, logprobs_mode=MODE)
prompts = [f"Question {i}: what is {17 * i + 3} times {29 + i}? Show your work."
           for i in range(8)]
A = [SamplingParams(temperature=1.0, seed=100 + i, max_tokens=96, logprobs=0)
     for i in range(8)]
B = SamplingParams(temperature=0.7, seed=999, max_tokens=96, logprobs=0)


def run(extra):
    ps = prompts + (["Write a haiku about GPUs."] if extra else [])
    sps = A + ([B] if extra else [])
    outs = llm.generate(ps, sps, use_tqdm=False)[:8]
    toks = [list(o.outputs[0].token_ids) for o in outs]
    lps = [torch.tensor([lp[t].logprob for t, lp in zip(o.outputs[0].token_ids,
                                                          o.outputs[0].logprobs)])
           for o in outs]
    return toks, lps


t_alone, l_alone = run(False)
t_mixed, l_mixed = run(True)
same_tok = sum(a == b for a, b in zip(t_alone, t_mixed))
n_ne = n_tot = 0
for a, b, ta, tb in zip(l_alone, l_mixed, t_alone, t_mixed):
    k = min(len(ta), len(tb))
    m = next((i for i in range(k) if ta[i] != tb[i]), k)
    n_ne += int((a[:m].view(torch.int32) != b[:m].view(torch.int32)).sum())
    n_tot += m
print(json.dumps({"logprobs_mode": MODE, "same_tokens_seqs": f"{same_tok}/8",
                  "logprob_bits_differ": f"{n_ne}/{n_tot}"}))
