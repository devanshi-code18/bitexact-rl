# probe1: what does vLLM (BI on/off) run for Qwen3-1.7B on H100, and dump sampled
# sequences + returned logprobs + the model's own weights for the trainer.
import json
import os
import sys
import time

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

MODEL = os.environ.get("MODEL", "Qwen/Qwen3-1.7B")
OUT = sys.argv[1]
N_PROMPTS = int(os.environ.get("N_PROMPTS", "16"))
EAGER = os.environ.get("EAGER", "0") == "1"

llm = LLM(
    model=MODEL,
    dtype="bfloat16",
    gpu_memory_utilization=float(os.environ.get("UTIL", "0.35")),
    max_model_len=2048,
    seed=0,
    enforce_eager=EAGER,
    logprobs_mode=os.environ.get("LOGPROBS_MODE", "raw_logprobs"),
)
cfg = llm.llm_engine.vllm_config
cc = cfg.compilation_config


def inspect(model):
    impls, ops = set(), {}
    for n, m in model.named_modules():
        if hasattr(m, "impl") and hasattr(m, "attn_backend"):
            impls.add(f"{type(m.impl).__name__}/{m.attn_backend.get_name()}")
        cls = type(m).__name__
        if hasattr(m, "_forward_method") and cls not in ops:
            fm = m._forward_method
            ops[cls] = getattr(fm, "__name__", str(fm))
    return {"attn": sorted(impls), "customop_forward": ops}


info = {
    "model": MODEL,
    "VLLM_BATCH_INVARIANT": os.environ["VLLM_BATCH_INVARIANT"],
    "compilation_mode": str(cc.mode),
    "cudagraph_mode": str(cc.cudagraph_mode),
    "custom_ops": list(cc.custom_ops),
    "enforce_eager": EAGER,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(),
}
info.update(llm.apply_model(inspect)[0])
try:
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

    info["fa_version"] = get_flash_attn_version()
except Exception as e:  # noqa: BLE001
    info["fa_version"] = repr(e)
print(json.dumps(info, indent=1))

tok = llm.get_tokenizer()
rows = [json.loads(line) for line in open(os.path.join(os.environ.get("F", "."), "gsm8k_train.jsonl"))][:N_PROMPTS]
prompts = []
for r in rows:
    msgs = [
        {
            "role": "user",
            "content": r["question"]
            + "\nThink step by step, then give the final answer after '####'.",
        }
    ]
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True
    )
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    prompts.append(TokensPrompt(prompt_token_ids=list(ids)))

TEMP = float(os.environ.get("TEMP", "1.0"))
sp = SamplingParams(n=4, temperature=TEMP, max_tokens=256, logprobs=0, seed=1234)
info["temperature"] = TEMP
info["logprobs_mode"] = os.environ.get("LOGPROBS_MODE", "raw_logprobs")
t0 = time.time()
outs = llm.generate(prompts, sp)
info["gen_s"] = time.time() - t0
seqs = []
for o in outs:
    for c in o.outputs:
        lps = [lp[t].logprob for t, lp in zip(c.token_ids, c.logprobs)]
        seqs.append(
            {
                "prompt_ids": list(o.prompt_token_ids),
                "out_ids": list(c.token_ids),
                "logprobs": torch.tensor(lps, dtype=torch.float32),
            }
        )


def grab(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


sd = llm.apply_model(grab)[0]
rope = llm.apply_model(
    lambda m: m.model.layers[0].self_attn.rotary_emb.cos_sin_cache.detach().clone()
)[0]
torch.save(
    {"info": info, "seqs": seqs, "sd": {k: v.cpu() for k, v in sd.items()},
     "cos_sin_cache": rope.cpu()},
    OUT,
)
print("saved", OUT, len(seqs), "seqs", "gen_s", round(info["gen_s"], 2))
