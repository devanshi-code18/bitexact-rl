# Asynchronous (lagged) GRPO on GSM8K with vLLM rollouts and an in-process PyTorch
# trainer. Built on grpo.py; the objective follows REINFORCE Zero (Hu et al., 2026,
# eq. 2): group-mean advantage, token mean per response then mean over responses,
# token-level importance ratio w = pi_trainer / mu_sampler.
#   MODE=exact   : VLLM_BATCH_INVARIANT=1 + ExactQwen3 (vLLM's kernels in the trainer forward)
#   MODE=default : vLLM defaults + textbook PyTorch trainer (HF-style ops)
#   LAG=k        : the batch trained at update t was sampled with the weights of update t-k
#                  (fixed lag; the first k updates train on batches sampled at update 0)
#   IS=unclipped : loss = -mean_i mean_t A_i w_it                  (REINFORCE Zero)
#   IS=clipped   : loss = -mean_i mean_t min(A w, A clip(w, 1-eps, 1+eps))  (PPO/GRPO control)
#   IS=none      : loss = -mean_i mean_t A_i log pi                 (no correction)
# Every batch is also scored by the trainer at the weights that sampled it (DECOMP=1),
# which splits log(pi_k / mu_v) into a kernel term log(pi_v / mu_v) and a weight-lag
# term log(pi_k / pi_v) (REINFORCE Zero eq. 1). Writes one JSON line per update.
import json
import math
import os
import random
import re
import sys
import time
from collections import deque

MODE = os.environ.get("MODE", "exact")
VLLM_BI = MODE in ("exact", "bi_naive")
EXACT_TRAINER = MODE in ("exact", "default_exact")
os.environ["VLLM_BATCH_INVARIANT"] = "1" if VLLM_BI else "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bitexact import ExactQwen3  # noqa: E402

OUT = sys.argv[1]
STEPS = int(os.environ.get("STEPS", "300"))
P_PER_STEP = int(os.environ.get("PROMPTS", "16"))
GROUP = int(os.environ.get("GROUP", "8"))
MAX_TOK = int(os.environ.get("MAX_TOK", "512"))
LR = float(os.environ.get("LR", "2e-6"))
MB_TOKENS = int(os.environ.get("MB_TOKENS", "4096"))
SEED = int(os.environ.get("SEED", "0"))
LAG = int(os.environ.get("LAG", "0"))
IS = os.environ.get("IS", "unclipped")
CLIP_EPS = float(os.environ.get("CLIP_EPS", "0.2"))
GRAD_CLIP = float(os.environ.get("GRAD_CLIP", "1.0"))
ADV = os.environ.get("ADV", "mean")  # mean: R - group mean (REINFORCE Zero) | std: GRPO
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "25"))
EVAL_N = int(os.environ.get("EVAL_N", "0"))  # 0: whole GSM8K test split
DECOMP = int(os.environ.get("DECOMP", "1"))
SAVE_LOGW = int(os.environ.get("SAVE_LOGW", "1"))
GATE = 1e-2  # sequence-gate threshold, used only as a diagnostic (REINFORCE Zero A.3)
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-1.7B")
NAIVE = [] if EXACT_TRAINER else ["rmsnorm", "rope", "attn", "linear", "logprob"]
if os.environ.get("NAIVE") is not None:
    NAIVE = [x for x in os.environ["NAIVE"].split("+") if x]
assert IS in ("unclipped", "clipped", "none"), IS

random.seed(SEED)
torch.manual_seed(SEED)
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, seed=SEED,
          kv_cache_memory_bytes=int(os.environ.get("KV_GB", "12")) * 2**30,
          gpu_memory_utilization=float(os.environ.get("UTIL", "0.92")))
tok = llm.get_tokenizer()
vparams = llm.apply_model(
    lambda m: {k.replace(".base_layer", ""): v for k, v in m.named_parameters()
               if "lora" not in k})[0]
sd = {k: v.detach().clone() for k, v in vparams.items()}
cos_sin = llm.apply_model(
    lambda m: m.model.layers[0].self_attn.rotary_emb.cos_sin_cache.detach().clone())[0]
from huggingface_hub import snapshot_download  # noqa: E402

cfg = json.load(open(os.path.join(snapshot_download(MODEL), "config.json")))
model = ExactQwen3(sd, cfg, cos_sin, naive=NAIVE)
del sd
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
params = [p for p, _ in pairs]
master = [p.detach().float().clone().requires_grad_() for p in params]
opt = torch.optim.AdamW(master, lr=LR, betas=(0.9, 0.99), weight_decay=0.0, eps=1e-8)

# capture the lm_head logits (detached) for the entropy metric; the logprob path is unchanged
_cap = {}
_linear = model.linear


def _linear_cap(x, w, tag=""):
    y = _linear(x, w, tag)
    if tag == "lm_head":
        _cap["logits"] = y.detach()
    return y


model.linear = _linear_cap


def sync():
    with torch.no_grad():
        for (p, v), m in zip(pairs, master):
            p.copy_(m)
            v.copy_(p)
    llm.reset_prefix_cache()


sync()  # vLLM now holds exactly bf16(master)

F_DIR = os.environ.get("F", ".")
rows = [json.loads(line) for line in open(os.path.join(F_DIR, "gsm8k_train.jsonl"))]
random.shuffle(rows)
test_rows = [json.loads(line) for line in open(os.path.join(F_DIR, "gsm8k_test.jsonl"))]
if EVAL_N:
    test_rows = test_rows[:EVAL_N]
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


def chat(q):
    ids = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}],
                                  add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)


def gt_of(r):
    return r["answer"].split("####")[-1].strip().replace(",", "")


log = open(OUT, "w")


def emit(rec):
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(json.dumps(rec), flush=True)


emit({"config": dict(mode=MODE, vllm_bi=VLLM_BI, naive=NAIVE, lag=LAG, IS=IS,
                     clip_eps=CLIP_EPS, steps=STEPS, prompts=P_PER_STEP, group=GROUP,
                     max_tok=MAX_TOK, lr=LR, grad_clip=GRAD_CLIP, adv=ADV, seed=SEED,
                     mb_tokens=MB_TOKENS, model=MODEL, eval_n=len(test_rows),
                     torch=torch.__version__, vllm=__import__("vllm").__version__)})


def evaluate(step):
    t0 = time.time()
    ps = [TokensPrompt(prompt_token_ids=chat(r["question"])) for r in test_rows]
    outs = llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=MAX_TOK), use_tqdm=False)
    acc = sum(reward(o.outputs[0].text, gt_of(r)) for o, r in zip(outs, test_rows)) / len(ps)
    emit({"eval_step": step, "mode": MODE, "lag": LAG, "IS": IS, "seed": SEED,
          "gsm8k_test_greedy_acc": acc, "n": len(ps), "t_eval": round(time.time() - t0, 2)})


def microbatches(samples):
    order = sorted(range(len(samples)), key=lambda i: -len(samples[i]["p"]) - len(samples[i]["o"]))
    mbs, mb, mb_tok = [], [], 0
    for i in order:
        n = len(samples[i]["p"]) + len(samples[i]["o"])
        if mb and mb_tok + n > MB_TOKENS:
            mbs.append(mb)
            mb, mb_tok = [], 0
        mb.append(i)
        mb_tok += n
    if mb:
        mbs.append(mb)
    return mbs


def split(flat, mb, samples):
    out, s = {}, 0
    for i in mb:
        n = len(samples[i]["o"])
        out[i] = flat[s:s + n]
        s += n
    return out


@torch.no_grad()
def score(samples):
    """Trainer logprobs of every sampled token at the current weights (no grad)."""
    lp = [None] * len(samples)
    for mb in microbatches(samples):
        flat = model([samples[i]["p"] + samples[i]["o"] for i in mb],
                     [len(samples[i]["p"]) for i in mb])
        _cap.clear()
        for i, v in split(flat, mb, samples).items():
            lp[i] = v.float().cpu()
    return lp


def generate(b, version):
    """Sample prompt batch b with the weights vLLM holds now (policy version `version`)."""
    t0 = time.time()
    batch = [rows[(b * P_PER_STEP + j) % len(rows)] for j in range(P_PER_STEP)]
    prompts = [TokensPrompt(prompt_token_ids=chat(r["question"])) for r in batch]
    sps = [SamplingParams(n=GROUP, temperature=1.0, top_p=1.0, max_tokens=MAX_TOK,
                          logprobs=0, seed=SEED * 1_000_003 + b * 1000 + i)
           for i in range(len(prompts))]
    outs = llm.generate(prompts, sps, use_tqdm=False)
    samples, rewards, n_empty, n_trunc = [], [], 0, 0
    for o, r in zip(outs, batch):
        rs = [reward(c.text, gt_of(r)) for c in o.outputs]
        rewards += rs
        mu = sum(rs) / len(rs)
        sd_ = math.sqrt(sum((x - mu) ** 2 for x in rs) / len(rs))
        for c, r_ in zip(o.outputs, rs):
            n_trunc += c.finish_reason == "length"
            if len(c.token_ids) == 0:
                n_empty += 1
                continue
            lp = torch.tensor([d[t].logprob for t, d in zip(c.token_ids, c.logprobs)],
                              dtype=torch.float32)
            adv = r_ - mu if ADV == "mean" else (r_ - mu) / (sd_ + 1e-4)
            samples.append({"p": list(o.prompt_token_ids), "o": list(c.token_ids),
                            "lp_mu": lp, "adv": adv})
    t_roll = time.time() - t0
    t1 = time.time()
    # DECOMP=2 also rescores at LAG=0 (a no-grad pass at identical weights)
    lp_v = score(samples) if ((DECOMP and LAG > 0) or DECOMP == 2) else None
    return {"b": b, "version": version, "samples": samples, "lp_v": lp_v,
            "reward": sum(rewards) / len(rewards),
            "resp_len": sum(len(s["o"]) for s in samples) / max(1, len(samples)),
            "trunc_frac": n_trunc / len(rewards), "n_empty": n_empty,
            "t_rollout": round(t_roll, 2), "t_decomp": round(time.time() - t1, 2)}


def token_entropy(lg):
    out = []
    for c in range(0, lg.shape[0], 1024):
        x = lg[c:c + 1024].float()
        lse = torch.logsumexp(x, -1)
        out.append(lse - (torch.softmax(x, -1) * x).sum(-1))
    return torch.cat(out)


def wstats(a, b, pre):
    """Stats of w = exp(a - b) over tokens; a, b fp32 logprobs of the same tokens."""
    logw = (a.double() - b.double())
    w = logw.exp()
    med = float(w.median())
    q = torch.quantile(w, torch.tensor([0.01, 0.99, 0.999], dtype=torch.float64))
    return {
        pre + "w_median": med, pre + "w_p01": float(q[0]), pre + "w_p99": float(q[1]),
        pre + "w_p999": float(q[2]), pre + "w_max": float(w.max()), pre + "w_min": float(w.min()),
        pre + "w_max_over_median": float(w.max()) / med,
        pre + "frac_w_gt10": float((w > 10).double().mean()),
        pre + "frac_w_lt0p1": float((w < 0.1).double().mean()),
        pre + "frac_w_outside_clip": float(((w < 1 - CLIP_EPS) | (w > 1 + CLIP_EPS)).double().mean()),
        pre + "d3": float((w - 1 - logw).mean()),           # REINFORCE Zero D3
        pre + "kl_est": float((-logw).mean()),               # mean(log b - log a)
        pre + "max_abs_dlogprob": float(logw.abs().max()),
        pre + "bitwise_equal_frac": float((a.view(torch.int32) == b.view(torch.int32)).double().mean()),
    }


def bern_kl(lp_mu, lp_t, lens):
    u = lp_mu.double().exp().clamp(1e-6, 1 - 1e-6)
    z = lp_t.double().exp().clamp(1e-6, 1 - 1e-6)
    d = u * (u / z).log() + (1 - u) * ((1 - u) / (1 - z)).log()
    per_resp = torch.stack([x.mean() for x in d.split(lens)])
    return float(per_resp.mean()), float((per_resp > GATE).double().mean())


queue = deque()
for j in range(LAG):  # prefill: the first LAG batches are sampled at update 0
    queue.append(generate(j, 0))
if EVAL_EVERY:
    evaluate(0)
logw_dump = []
diverged = None
for step in range(STEPS):
    gen = generate(step + LAG, step)  # sampled with the current weights
    queue.append(gen)
    batch = queue.popleft()           # sampled LAG updates ago
    samples = batch["samples"]
    nb = len(samples)
    t1 = time.time()
    for m in master:
        m.grad = torch.zeros_like(m)
    lp_t = [None] * nb
    ent_sum, ent_n, loss_sum, finite = 0.0, 0, 0.0, True
    for mb in microbatches(samples):
        flat = model([samples[i]["p"] + samples[i]["o"] for i in mb],
                     [len(samples[i]["p"]) for i in mb])
        ent = token_entropy(_cap.pop("logits"))
        ent_sum += float(ent.sum())
        ent_n += ent.numel()
        lens = [len(samples[i]["o"]) for i in mb]
        lp_mu = torch.cat([samples[i]["lp_mu"] for i in mb]).cuda()
        adv = torch.cat([torch.full((n,), samples[i]["adv"]) for i, n in zip(mb, lens)]).cuda()
        tokw = torch.cat([torch.full((n,), 1.0 / (n * nb)) for n in lens]).cuda()
        if IS == "none":
            surr = adv * flat
        else:
            w = torch.exp(flat - lp_mu)
            surr = adv * w
            if IS == "clipped":
                surr = torch.minimum(surr, adv * torch.clamp(w, 1 - CLIP_EPS, 1 + CLIP_EPS))
        loss = -(surr * tokw).sum()
        finite &= bool(torch.isfinite(loss))
        loss_sum += float(loss)
        loss.backward()
        with torch.no_grad():
            for p, m in zip(params, master):
                if p.grad is not None:
                    m.grad += p.grad.float()
                    p.grad = None
        for i, v in split(flat.detach(), mb, samples).items():
            lp_t[i] = v.float().cpu()
    gnorm = float(torch.nn.utils.clip_grad_norm_(master, GRAD_CLIP))
    finite &= math.isfinite(gnorm)
    if finite:
        opt.step()
    opt.zero_grad(set_to_none=True)
    if finite:
        sync()
    t_train = time.time() - t1

    lens = [len(s["o"]) for s in samples]
    lt = torch.cat(lp_t)
    ls = torch.cat([s["lp_mu"] for s in samples])
    lv = torch.cat(batch["lp_v"]) if batch["lp_v"] is not None else lt
    bk, gate = bern_kl(ls, lt, lens)
    rec = {"step": step, "mode": MODE, "lag": step - batch["version"], "IS": IS, "seed": SEED,
           "reward": gen["reward"], "reward_trained": batch["reward"],
           "resp_len": gen["resp_len"], "trunc_frac": gen["trunc_frac"], "n_empty": gen["n_empty"],
           "tokens": int(lt.numel()), "entropy": ent_sum / max(1, ent_n), "loss": loss_sum,
           "bern_kl": bk, "gate_reject_frac": gate,
           "grad_norm": gnorm, "finite": finite}
    rec.update(wstats(lt, ls, ""))         # total: log(pi_k / mu_v), what IS corrects
    rec.update(wstats(lv, ls, "kern_"))    # kernel term at identical weights: log(pi_v / mu_v)
    rec.update(wstats(lt, lv, "lag_"))     # weight-lag term: log(pi_k / pi_v)
    rec.update({"t_rollout": gen["t_rollout"], "t_decomp": gen["t_decomp"],
                "t_train": round(t_train, 2)})
    emit(rec)
    if SAVE_LOGW:
        logw_dump.append({"step": step, "logw": (lt - ls).half(), "kern": (lv - ls).half(),
                          "lens": lens})
    if not finite:
        diverged = step
        emit({"diverged_at_step": step, "mode": MODE, "lag": LAG, "IS": IS, "seed": SEED})
        break
    if EVAL_EVERY and (step + 1) % EVAL_EVERY == 0:
        evaluate(step + 1)
if SAVE_LOGW:
    torch.save(logw_dump, OUT.replace(".jsonl", "") + ".logw.pt")
emit({"done": True, "steps_run": step + 1, "diverged_at_step": diverged})
