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

## async rl: does the mismatch hurt training?

[REINFORCE Zero](https://github.com/hijkzzz/REINFORCE-Zero) (Hu et al., nvidia + inferact, 2026) reports that in asynchronous rl with standard kernels the importance-weight diagnostic D3 peaks at 442.54x its median, vs 1.50x with aligned kernels, and that aligned kernels let plain unclipped token-level importance sampling correct weight lag. D3 is the mean over an update's sampled tokens of w - 1 - log w, with w = p_trainer / p_sampler; it is 0 when every w is 1. this is a small test on the stack above with their loss and D3: the batch trained at update t is sampled with the weights of update t - k, 300 updates per run, 29 runs ([async/RESULTS.md](async/RESULTS.md)). the kernel term is log w with the trainer at the weights that sampled the batch, so weight lag can't enter it.

- exact arm (batch-invariant vllm + exact trainer): kernel term 0 on all 119,145,783 sampled tokens (14 runs, k = 0, 1, 4). at k = 0 every w is exactly 1.
- vllm defaults + textbook trainer, k = 0, lr 2e-6: median D3 per update 7.4e-4 and 8.1e-4 (2 seeds), peak/median 1.7x and 1.6x. one update of weight lag alone is the same size (exact arm, k = 1: 7.3e-4 and 8.0e-4). the kernel term's D3 peak/median was at most 8.3x in all 15 default runs.
- weight lag made the spikes, in both arms: at k = 4, D3 peak/median 125x and 16.5x exact, 14.9x and 48.8x defaults. ppo clipping (eps 0.2) cut them to 4.9x and 8.0x (one seed each). at lr 5e-7, where one update of lag is about the size of the kernel floor, the exact arm still peaked at 6.6x and 8.4x.
- late gsm8k test accuracy (mean greedy accuracy on all 1,319 problems at updates 200 to 300), defaults minus exact: +0.40 pp, 95% ci -0.27 to +1.07 (7 pairs at lr 2e-6), and -1.23, -0.59 pp at lr 5e-7 (2 pairs). at update 0, with identical weights, the arms' evals already differ by 1.5 pp (0.409 vs 0.393), from vllm's kernel mode alone. at lr 5e-6 both arms lose up to 9 pp from their peak by update 300; the 4 seeds give -5.61, -1.06, +1.35, +4.20 pp (seeds 1-3 ran after seed 0's result), too noisy to tell.

this didn't reproduce the 442x spike, and it doesn't test their setup: they train deepseek-r1-distill-qwen-1.5b on 1,460 math problems with up to 8,192-token answers, lr 1e-6 peak decaying to 1e-7, real lag 2 and 8 (measured ~10.5) on 16 gpus, for up to 20,000 updates. here: qwen3-1.7b on gsm8k, answers up to 512 tokens (210 on average), lr 2e-6 constant, fixed simulated lag, one h100, 300 updates. their standard-kernel run's rollout-to-learner kl rose 83.33x between updates 1-1,000 and 10,001-11,000; 300 updates sit inside its first window. what exact kernels do give here is a clean signal: the kernel term is 0, so w measures weight lag alone and anything else is a bug.

![D3 per update, k = 0, 1, 4](figs/async_d3.png)

## related

- thinking machines, [defeating nondeterminism in llm inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): the batch-invariant approach and a true on-policy rl run (sampler-trainer kl = 0).
- inferact, [zero-mismatch-rl](https://github.com/Inferact/zero-mismatch-rl): recipes for bitwise rollout == training at scale (deepseek-v4-flash and others, megatron + verl).
- nvidia + inferact, [REINFORCE Zero](https://github.com/hijkzzz/REINFORCE-Zero): aligned kernels + unclipped token-level importance sampling for asynchronous rl; the claim tested in "async rl" above.
- this repo is the small version: one gpu, a plain pytorch trainer, every number reproducible from `logs/` (two async numbers need the per-token dumps `async_grpo.py` writes, 1.07 gb, not committed), plus the vllm fix (#70920) that lets a stock batch-invariant `log_softmax` match.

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

async rl with importance sampling, 26-34 min per run on one h100 ([async/RESULTS.md](async/RESULTS.md)):

```
MODE=exact   LAG=4 IS=unclipped SEED=0 python $R/scripts/async_grpo.py exact_lag4_unclipped_s0.jsonl
MODE=default LAG=4 IS=unclipped SEED=0 python $R/scripts/async_grpo.py default_lag4_unclipped_s0.jsonl
cp $R/scripts/async_queue.txt queue.txt     # all 29 runs + one 30-update check, 7.7 h on 2 h100s
bash $R/scripts/runq.sh 0 & bash $R/scripts/runq.sh 1 & wait
python $R/scripts/async_table.py . > TABLE.md
python $R/scripts/async_logw.py .     # per-response ratio + kernel/lag correlation, from the .logw.pt dumps
uv run --with matplotlib python $R/scripts/plot_async.py . figs
```

figure and numbers from the logs here: `uv run --with matplotlib python scripts/plot.py`.

## files

- `scripts/`: `bitexact.py` (trainer; `naive=` swaps ops), `grpo.py` (`MODE=exact|default|bi_naive|default_exact`), `async_grpo.py` (`LAG=k`, `IS=unclipped|clipped|none`), `runq.sh` + `async_queue.txt` (every async run), `async_table.py`, `plot_async.py`, `async_logw.py`, probes, `plot.py`, `rl_summary.py`.
- `logs/async/`: per-update jsonl for every async run; `async/RESULTS.md`, `async/TABLE.md` (from `async_table.py`), `async/LOGW.txt` (from `async_logw.py`).
- `logs/`: per-step jsonl for every rl arm, `compare_all.jsonl` (per-op equality, main), `compare_fix.jsonl` (#70920), `lpcheck.txt`, `kernel_layout.txt`, `tokcmp_main_vs_fix.json`, `probe4*.jsonl` and `probe5.jsonl` (vllm#68569 interaction).

## links

- [vllm#70920](https://github.com/vllm-project/vllm/pull/70920): sum logprobs over fp32 logits on every path
- [rfc vllm#70917](https://github.com/vllm-project/vllm/issues/70917): per-request reproducible inference
- [defeating nondeterminism in llm inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), thinking machines

apache-2.0, same as vllm.
