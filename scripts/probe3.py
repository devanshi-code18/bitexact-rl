# probe3: capture vLLM final-norm output + logits (eager) for 2 sequences; compare with trainer
import os, sys, json
os.environ.setdefault("VLLM_BATCH_INVARIANT", "1"); os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
sys.path.insert(0, os.path.dirname(__file__))
d = torch.load(sys.argv[1], weights_only=False); seqs = d["seqs"][:2]
llm = LLM(model=d["info"]["model"], dtype="bfloat16", gpu_memory_utilization=0.3, max_model_len=2048, seed=0, enforce_eager=True, enable_prefix_caching=False)
cap = {}
def install(model):
    model.model.norm.register_forward_hook(lambda m, i, o: cap.__setitem__("norm", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    model.logits_processor.register_forward_hook(lambda m, i, o: cap.__setitem__("logits", o.detach().clone()))
    model.logits_processor.register_forward_pre_hook(lambda m, i: cap.__setitem__("lp_in", i[1].detach().clone()))
    lw = model.lm_head.weight
    return {"lm_head_is_embed": lw.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "lm_head_shape": list(lw.shape), "lm_head_stride": list(lw.stride()), "lm_head_dtype": str(lw.dtype), "lm_head_cls": type(model.lm_head).__name__, "quant": type(model.lm_head.quant_method).__name__}
print(llm.apply_model(install)[0])
sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=1.0)
res = []
for s in seqs:
    cap.clear()
    ids = s["prompt_ids"] + s["out_ids"]
    llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
    res.append({k: v.cpu() for k, v in cap.items()})
    print({k: (tuple(v.shape), str(v.dtype)) for k, v in cap.items()})
torch.save(res, sys.argv[2])
