# probe5: in processed_logprobs mode, do sampled-token logprobs equal prompt logprobs of the
# same sequence? (BI on, T=1.0). Run per tree: main / main+#68569 / main+this PR.
import json, os, sys
os.environ.setdefault("VLLM_BATCH_INVARIANT", "1"); os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
mode = sys.argv[1]
llm = LLM(model="Qwen/Qwen3-1.7B", dtype="bfloat16", gpu_memory_utilization=0.3, max_model_len=2048, seed=0,
          logprobs_mode=mode, enable_prefix_caching=False)
prompts = [f"Question {i}: what is {17 * i + 3} times {29 + i}? Show your work." for i in range(8)]
outs = llm.generate(prompts, [SamplingParams(temperature=1.0, seed=100 + i, max_tokens=96, logprobs=0) for i in range(8)], use_tqdm=False)
ne = tot = 0
for o in outs:
    c = o.outputs[0]; ids = list(o.prompt_token_ids) + list(c.token_ids); P = len(o.prompt_token_ids)
    dec = torch.tensor([d[t].logprob for t, d in zip(c.token_ids, c.logprobs)])
    p = llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=1.0), use_tqdm=False)[0]
    pre = torch.tensor([p.prompt_logprobs[i][ids[i]].logprob for i in range(P, len(ids))])
    ne += int((dec.view(torch.int32) != pre.view(torch.int32)).sum()); tot += dec.numel()
print(json.dumps({"tree": os.environ.get("TREE", "?"), "logprobs_mode": mode, "sampled_vs_prompt_logprob_bits_differ": f"{ne}/{tot}"}))
