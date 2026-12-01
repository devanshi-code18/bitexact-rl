# GRPO on GSM8K with vLLM sampling and an in-process PyTorch trainer, weights synced
# into vLLM every step.
#   MODE=exact   : VLLM_BATCH_INVARIANT=1 + ExactQwen3 (vLLM's kernels in the forward)
#   MODE=default : vLLM defaults + a textbook PyTorch trainer (HF-style ops)
# Logs per-step reward and sampler-vs-trainer logprob gap to a JSONL file.
import json
import math
import os
import random
import re
import sys
import time

MODE = os.environ.get("MODE", "exact")
# exact: BI vLLM + exact trainer | default: default vLLM + HF-style trainer
# bi_naive: BI vLLM + HF-style trainer | default_exact: default vLLM + exact trainer
VLLM_BI = MODE in ("exact", "bi_naive")
EXACT_TRAINER = MODE in ("exact", "default_exact")
os.environ["VLLM_BATCH_INVARIANT"] = "1" if VLLM_BI else "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from bitexact import ExactQwen3, ExactQwen3LoRA  # noqa: E402

OUT = sys.argv[1]
STEPS = int(os.environ.get("STEPS", "200"))
P_PER_STEP = int(os.environ.get("PROMPTS", "16"))
GROUP = int(os.environ.get("GROUP", "8"))
MAX_TOK = int(os.environ.get("MAX_TOK", "512"))
LR = float(os.environ.get("LR", "2e-6"))
MB_TOKENS = int(os.environ.get("MB_TOKENS", "4096"))
SEED = int(os.environ.get("SEED", "0"))
MODEL = "Qwen/Qwen3-1.7B"
NAIVE = [] if EXACT_TRAINER else ["rmsnorm", "rope", "attn", "linear", "logprob"]
if os.environ.get("NAIVE") is not None:
    NAIVE = [x for x in os.environ["NAIVE"].split("+") if x]

LORA_RANK = int(os.environ.get("LORA_RANK", "0"))
random.seed(SEED)
torch.manual_seed(SEED)
lora_kw = dict(enable_lora=True, max_loras=1, max_lora_rank=LORA_RANK) if LORA_RANK else {}
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, seed=SEED,
          kv_cache_memory_bytes=int(os.environ.get("KV_GB", "12")) * 2**30,
          gpu_memory_utilization=float(os.environ.get("UTIL", "0.92")), **lora_kw)
tok = llm.get_tokenizer()
vparams = llm.apply_model(
    lambda m: {k.replace(".base_layer", ""): v for k, v in m.named_parameters()
               if "lora" not in k})[0]
sd = {k: v.detach().clone() for k, v in vparams.items()}
cos_sin = llm.apply_model(
    lambda m: m.model.layers[0].self_attn.rotary_emb.cos_sin_cache.detach().clone())[0]
from huggingface_hub import snapshot_download  # noqa: E402

cfg = json.load(open(os.path.join(snapshot_download(MODEL), "config.json")))
if LORA_RANK:
    from probe_lora import save_adapter, vllm_lora_slots
    from vllm.lora.request import LoRARequest

    model = ExactQwen3LoRA(sd, cfg, cos_sin, LORA_RANK, naive=NAIVE, seed=SEED, b_std=0.0)
    ADIR = OUT + ".adapter_init"
    save_adapter(model.lora, ADIR)
    LORA_REQ = LoRARequest("policy", 1, ADIR)
else:
    model = ExactQwen3(sd, cfg, cos_sin, naive=NAIVE)
    LORA_REQ = None
del sd
# trainer param -> vLLM param
pairs = [(model.embed, vparams["model.embed_tokens.weight"]),
         (model.norm, vparams["model.norm.weight"])]
for i, m in enumerate(model.layers):
    pre = f"model.layers.{i}."
    for name, key in [("qkv", "self_attn.qkv_proj.weight"), ("o", "self_attn.o_proj.weight"),
                      ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight"),
                      ("gu", "mlp.gate_up_proj.weight"), ("down", "mlp.down_proj.weight"),
                      ("ln1", "input_layernorm.weight"),
                      ("ln2", "post_attention_layernorm.weight")]:
        pairs.append((getattr(m, name), vparams[pre + key]))
if LORA_RANK:
    # warm the adapter into vLLM's slot, then train only the LoRA tensors
    llm.generate([TokensPrompt(prompt_token_ids=[1, 2, 3])], SamplingParams(max_tokens=1),
                 lora_request=LORA_REQ, use_tqdm=False)
    slots = llm.apply_model(vllm_lora_slots)[0]
    pairs = [(model.lora[k], slots[k][:, :, : model.lora[k].shape[2], : model.lora[k].shape[3]])
             for k in model.lora.keys()]
params = [p for p, _ in pairs]
master = [p.detach().float().clone().requires_grad_() for p in params]
opt = torch.optim.AdamW(master, lr=LR, betas=(0.9, 0.99), weight_decay=0.0, eps=1e-8)


def sync():
    with torch.no_grad():
        for (p, v), m in zip(pairs, master):
            p.copy_(m)
            v.copy_(p)
    llm.reset_prefix_cache()


sync()  # vLLM now holds exactly bf16(master)

rows = [json.loads(line) for line in open(os.path.join(os.environ.get("F", "."), "gsm8k_train.jsonl"))]
random.shuffle(rows)
SUFFIX = "\nSolve step by step. End with a line of the form '#### <number>'."
NUM = re.compile(r"####\s*\$?\s*(-?[\d,]*\.?\d+)")


def reward(text, gt):
    m = NUM.findall(text)
    if not m:
        return 0.0
    try:
        return float(abs(float(m[-1].replace(",", "")) - float(gt)) < 1e-6)
    except ValueError:
        return 0.0


test_rows = [json.loads(line) for line in open(os.path.join(os.environ.get("F", "."), "gsm8k_test.jsonl"))]
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "0"))
EVAL_N = int(os.environ.get("EVAL_N", "256"))


def chat(q):
    ids = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}],
                                  add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


def evaluate(step):
    ps = [TokensPrompt(prompt_token_ids=chat(r["question"])) for r in test_rows[:EVAL_N]]
    outs = llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=MAX_TOK),
                        use_tqdm=False, lora_request=LORA_REQ)
    acc = sum(reward(o.outputs[0].text, r["answer"].split("####")[-1].strip().replace(",", ""))
              for o, r in zip(outs, test_rows)) / len(ps)
    rec = {"eval_step": step, "mode": MODE, "gsm8k_test_greedy_acc": acc, "n": len(ps)}
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(json.dumps(rec), flush=True)


log = open(OUT, "a")
cursor = 0
for step in range(STEPS):
    if EVAL_EVERY and step % EVAL_EVERY == 0:
        evaluate(step)
    t0 = time.time()
    if cursor + P_PER_STEP > len(rows):
        random.shuffle(rows)
        cursor = 0
    batch = rows[cursor: cursor + P_PER_STEP]
    cursor += P_PER_STEP
    prompts, gts = [], []
    for r in batch:
        ids = tok.apply_chat_template([{"role": "user", "content": r["question"] + SUFFIX}],
                                      add_generation_prompt=True, enable_thinking=False,
                                      tokenize=True)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        prompts.append(TokensPrompt(prompt_token_ids=list(ids)))
        gts.append(r["answer"].split("####")[-1].strip().replace(",", ""))
    sps = [SamplingParams(n=GROUP, temperature=1.0, top_p=1.0, max_tokens=MAX_TOK,
                          logprobs=0, seed=SEED * 1_000_003 + step * 1000 + i)
           for i in range(len(prompts))]
    outs = llm.generate(prompts, sps, use_tqdm=False, lora_request=LORA_REQ)
    t_roll = time.time() - t0

    samples = []  # (prompt_ids, out_ids, sampler_lp, adv)
    rewards = []
    for o, gt in zip(outs, gts):
        rs = [reward(c.text, gt) for c in o.outputs]
        rewards += rs
        mu = sum(rs) / len(rs)
        sd_ = math.sqrt(sum((x - mu) ** 2 for x in rs) / len(rs))
        for c, r_ in zip(o.outputs, rs):
            lp = torch.tensor([d[t].logprob for t, d in zip(c.token_ids, c.logprobs)])
            samples.append((list(o.prompt_token_ids), list(c.token_ids), lp,
                            (r_ - mu) / (sd_ + 1e-4)))
    n_resp = sum(len(s[1]) for s in samples)

    # trainer forward/backward in micro-batches; every sample is scored (for metrics),
    # zero-advantage samples just contribute no gradient.
    t1 = time.time()
    for m in master:
        m.grad = torch.zeros_like(m)
    lp_t_all, lp_s_all = [], []
    mb, mb_tok = [], 0
    order = sorted(range(len(samples)), key=lambda i: -len(samples[i][0]) - len(samples[i][1]))

    def run_mb(mb):
        seqs = [samples[i][0] + samples[i][1] for i in mb]
        lp_t = model(seqs, [len(samples[i][0]) for i in mb])
        adv = torch.cat([torch.full((len(samples[i][1]),), samples[i][3]) for i in mb]).cuda()
        loss = -(adv * lp_t).sum() / n_resp
        loss.backward()
        with torch.no_grad():
            for p, m in zip(params, master):
                if p.grad is not None:
                    m.grad += p.grad.float()
                    p.grad = None
        lp_t_all.append(lp_t.detach())
        lp_s_all.append(torch.cat([samples[i][2] for i in mb]).cuda())

    for i in order:
        n = len(samples[i][0]) + len(samples[i][1])
        if mb and mb_tok + n > MB_TOKENS:
            run_mb(mb)
            mb, mb_tok = [], 0
        mb.append(i)
        mb_tok += n
    if mb:
        run_mb(mb)
    lt, ls = torch.cat(lp_t_all), torch.cat(lp_s_all)
    d = lt - ls
    if float(d.abs().max()) > float(os.environ.get("DUMP_GAP", "5")):
        # flat order follows `order`; find the sample holding the worst token
        k = int(d.abs().argmax())
        flat = [i for mb_ in [order] for i in mb_]
        acc = 0
        for i in flat:
            n = len(samples[i][1])
            if k < acc + n:
                torch.save({"step": step, "pos": k - acc, "prompt_ids": samples[i][0],
                            "out_ids": samples[i][1], "lp_sampler": samples[i][2],
                            "lp_trainer": lt[acc:acc + n].cpu(),
                            # bf16 weights the sampler used for this rollout
                            "weights": {f"p{j}": v.detach().cpu().clone()
                                        for j, (_, v) in enumerate(pairs)}
                            if os.environ.get("DUMP_WEIGHTS") == "1" else None},
                           f"{OUT}.outlier_step{step}.pt")
                break
            acc += n
    gnorm = float(torch.nn.utils.clip_grad_norm_(master, 1.0))
    opt.step()
    opt.zero_grad(set_to_none=True)
    sync()
    t_train = time.time() - t1

    ratio = torch.exp(d)
    rec = {
        "step": step, "mode": MODE,
        "reward": sum(rewards) / len(rewards),
        "resp_len": n_resp / len(samples),
        "tokens": int(d.numel()),
        "bitwise_equal_frac": float((lt.view(torch.int32) == ls.view(torch.int32)).float().mean()),
        "max_abs_dlogprob": float(d.abs().max()),
        "mean_abs_dlogprob": float(d.abs().mean()),
        "kl_k3": float((ratio - 1 - d).mean()),
        "ratio_max": float(ratio.max()), "ratio_min": float(ratio.min()),
        "ratio_mean": float(ratio.mean()),
        "frac_ratio_outside_0.8_1.2": float(((ratio < 0.8) | (ratio > 1.2)).float().mean()),
        "grad_norm": gnorm, "t_rollout": round(t_roll, 2), "t_train": round(t_train, 2),
    }
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(json.dumps(rec), flush=True)
if EVAL_EVERY:
    evaluate(STEPS)
