# bitexact-rl

true on-policy rl with vllm: sampler logprobs == trainer logprobs, bit for bit.

## the problem

on-policy rl assumes the trainer scores each sampled token exactly like the sampler did: p_trainer / p_sampler = 1. but the sampler (vllm) and the trainer (pytorch) are two programs running the same math through different kernels, and each kernel sums in an order it picks from the batch shape. so a token's logprob depends on what else was in the batch, and the ratio leaves 1 from numerics alone. the run is quietly off-policy.

## result

200 grpo steps, qwen3-1.7b on one h100. gsm8k, 16 prompts x 8 samples per step, temperature 1, new weights copied into vllm after every step.

- batch-invariant vllm + exact trainer: 4,306,328/4,306,328 token logprobs bitwise equal. max |Δ| = 0.0 at all 200 steps, ratio exactly 1.
- vllm defaults + textbook pytorch trainer: 65.6% bitwise equal (2,827,166/4,312,325). worst token off by 5.96 nats, ratio from 0.0026 to 11.1.
- one side alone isn't enough: batch-invariant vllm + textbook trainer 58.6%, vllm defaults + exact trainer 59.4% (one token 34.6 nats off at step 68, cause unknown).

![max |logprob_trainer - logprob_sampler| per grpo step](figs/gap_per_step.png)

rewards don't separate at this scale (mean train reward 0.764 to 0.778 over the first 20 steps, 0.889 to 0.901 over the last 20, all four arms). what changes is that sampler == trainer becomes an assertion you can run every step. any nonzero value is a bug (a weight that didn't sync, a stale prefix cache), not noise.

## what it took

1. `VLLM_BATCH_INVARIANT=1` in the sampler. vllm's matmuls, norms and attention then reduce in an order that doesn't depend on the batch. that makes vllm agree with itself, not with the trainer.
2. a trainer that calls vllm's batch-invariant kernels. [`scripts/bitexact.py`](scripts/bitexact.py) is a plain pytorch qwen3: the forward runs the kernels vllm runs under the flag (flashattention-3 with `num_splits=1`), the backward is reference pytorch, which only has to be correct. on 64 sampled completions it matches vllm on 14,609/14,609 logprobs. swap one op for the textbook version and it breaks: hf rmsnorm 7,566, bf16 rope 7,833, sdpa 7,857.
3. the fp32 logprob sum in [vllm#70920](https://github.com/vllm-project/vllm/pull/70920). with every logit equal, a trainer passing `logits.float()` was still off on 808/14,609 logprobs (up to 4.8e-7). vllm's triton logprob kernel picks its layout from the input dtype: each thread sums 8 elements of bf16 logits but 4 of fp32, so the log-sum-exp rounds differently (33 of 387 rows of real logits). vllm's raw-logprob path feeds bf16, while thinking machines' batch_invariant_ops, torchtitan's batch-invariant cross entropy and vllm's own batch-invariant `log_softmax` all match the fp32 result.

the 200-step run above is on vllm main: its trainer sidesteps the dtype split by handing its bf16 logits to vllm's own kernel. #70920 (open) sums over fp32 logits on every path under the flag, so a trainer can end in a plain batch-invariant `log_softmax(logits.float())`: 1,887,452/1,887,452 tokens equal at 100/100 steps on the pr branch, vs 4.529% off at 30/30 steps on main. sampled tokens don't change (64/64 sequences), 808 returned logprobs move, and the trainer matches 14,609/14,609 with vllm's kernel or with batch-invariant `log_softmax`.

## related

- thinking machines, [defeating nondeterminism in llm inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): the batch-invariant approach and a true on-policy rl run (sampler-trainer kl = 0).
- inferact, [zero-mismatch-rl](https://github.com/Inferact/zero-mismatch-rl): recipes for bitwise rollout == training at scale (deepseek-v4-flash and others, megatron + verl).
- this repo is the small version: one gpu, a plain pytorch trainer, every number reproducible from `logs/`, plus the vllm fix (#70920) that lets a stock batch-invariant `log_softmax` match.

## reproduce

1x h100 80gb hbm3, vllm main 97dfd07879 (precompiled), torch 2.14.0+cu130, engine and trainer in one process.

```
git clone https://github.com/devanshi-code18/bitexact-rl && cd bitexact-rl && R=$PWD
bash scripts/setup.sh        # vllm, qwen3-1.7b, gsm8k, batch_invariant_ops into $F (default ~/fl)
source scripts/env.sh        # venv, cd $F/res
MODE=exact   python $R/scripts/grpo.py grpo_exact.jsonl     # VLLM_BATCH_INVARIANT=1 + exact trainer
MODE=default python $R/scripts/grpo.py grpo_default.jsonl   # vllm defaults + textbook trainer
python $R/scripts/rl_summary.py grpo_exact.jsonl grpo_default.jsonl
```

with #70920 (`NAIVE=logprob_bi` = trainer ends in batch-invariant `log_softmax(logits.float())`):

```
gh pr diff 70920 --repo vllm-project/vllm > $F/70920.diff   # head fb3a8a5734
bash $R/scripts/mktree.sh fix $F/70920.diff
(cd $F/wt/fix && PYTHONPATH=$F/wt/fix MODE=exact NAIVE=logprob_bi STEPS=100 python $R/scripts/grpo.py $F/res/grpo_fix_logprob_bi.jsonl)
MODE=exact NAIVE=logprob_bi STEPS=30 python $R/scripts/grpo.py grpo_main_logprob_bi.jsonl
```

per-op equality and the kernel layout:

```
python $R/scripts/probe1.py p1_bi.pt     # 64 seeded rollouts + vllm's logprobs + weights
VLLM_BATCH_INVARIANT=1 python $R/scripts/compare1.py p1_bi.pt "" logprob_fp32 logprob_bi logprob rmsnorm rope attn silu qkv_unfused linear lm_head
python $R/scripts/probe3.py p1_bi.pt p3.pt && python $R/scripts/lpcheck.py p3.pt
python $R/scripts/layout.py
(cd $F/wt/fix && export PYTHONPATH=$F/wt/fix VLLM_BATCH_INVARIANT=1 && python $R/scripts/probe1.py $F/res/p1_bi_fix.pt &&
  python $R/scripts/compare1.py $F/res/p1_bi_fix.pt logprob_bi logprob_fp32 "" logprob)
python $R/scripts/tokcmp.py p1_bi.pt p1_bi_fix.pt
```

figure and numbers from the logs here: `uv run --with matplotlib python scripts/plot.py`.

## files

- `scripts/`: `bitexact.py` (trainer; `naive=` swaps ops), `grpo.py` (`MODE=exact|default|bi_naive|default_exact`), probes, `plot.py`, `rl_summary.py`.
- `logs/`: per-step jsonl for every rl arm, `compare_all.jsonl` (per-op equality, main), `compare_fix.jsonl` (#70920), `lpcheck.txt`, `kernel_layout.txt`, `tokcmp_main_vs_fix.json`, `probe4*.jsonl` and `probe5.jsonl` (vllm#68569 interaction).

## links

- [vllm#70920](https://github.com/vllm-project/vllm/pull/70920): sum logprobs over fp32 logits on every path
- [rfc vllm#70917](https://github.com/vllm-project/vllm/issues/70917): per-request reproducible inference
- [defeating nondeterminism in llm inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), thinking machines

apache-2.0, same as vllm.
