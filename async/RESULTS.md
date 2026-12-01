# async rl with importance sampling: does sampler/trainer mismatch hurt training?

A small test of a claim from REINFORCE Zero (Hu et al., NVIDIA + Inferact, 2026; https://github.com/hijkzzz/REINFORCE-Zero, recipes in https://github.com/Inferact/zero-mismatch-rl): with standard kernels the importance-weight diagnostic D3 peaks at 442.54x its median vs 1.50x with aligned kernels, and with aligned kernels plain unclipped token-level importance sampling (IS) corrects weight lag. Their loss and diagnostic on bitexact-rl's stack; no new method.

## setup
- Qwen3-1.7B bf16, one H100 80GB per run, vLLM main 97dfd07879, torch 2.14.0+cu130, sampler and trainer in one process.
- GSM8K train, 16 prompts x 8 samples per update (26.9k sampled tokens on average at lr 2e-6), temperature 1, at most 512 new tokens, 300 updates, AdamW lr 2e-6 constant, grad-norm clip 1.0.
- Loss: REINFORCE Zero eq. 2 (advantage = reward minus group mean; token mean per response, then mean over responses), per-token ratio w = exp(logp_trainer - logp_sampler), unclipped. Control: PPO clip, eps 0.2.
- Lag k = 0, 1, 4: the batch trained at update t was sampled with the weights of update t-k (fixed lag, simulated in one process).
- Kernel term = log(pi_v / mu_v): the trainer at the weights that sampled the batch vs the sampler. Lag term = log(pi_k / pi_v): the trainer now vs at those weights (paper eq. 1).
- exact = VLLM_BATCH_INVARIANT=1 + scripts/bitexact.py; default = vLLM defaults + textbook PyTorch trainer. Same data order, sampling seeds and hyperparameters.
- D3 = per-update mean over sampled tokens of w - 1 - log w (paper, appendix A.3). Late acc = mean greedy accuracy on all 1,319 GSM8K test problems at updates 200, 225, 250, 275 and 300.
- 29 runs of 300 updates (TABLE.md): k 0/1/4 x 2 seeds, k=4 clipped, lr 5e-7 (k=4, 2 seeds), lr 5e-6 (k=0, 4 seeds), lr 1e-5 (k=0), default k=0 clipped.

## results
1. Exact arm: the trainer at the sampling weights matched the sampler bitwise on all 119,145,783 sampled tokens of 14 runs; at k=0, w = 1 on 65,538,540/65,538,540 tokens (7 runs).
2. Default arm, k=0, lr 2e-6: D3 median 7.35e-4 and 8.07e-4 per update (seeds 0, 1), peak/median 1.71x and 1.60x, w from 2.7e-5 to 12.9; 40.5% and 48.4% of sampled-token logprobs differ from the sampler's.
3. That floor is the size of one update of weight lag: exact arm, k=1, D3 median 7.95e-4 and 7.33e-4.
4. No 442x spike appeared in 300 updates: the highest kernel-term D3 peak/median in 15 default runs was 8.26x (lr 5e-6, k=0, seed 3), and the worst single token was 25.9 nats off. Total D3 peak/median in default runs was 6.1x and 6.2x at k=1, 14.9x and 48.8x at k=4 (paper: 442.54x for standard-kernel async IS at lag 2, over at least 11,000 updates).
5. At k=0 the kernel term moved a response's token-mean ratio by less than 0.9% for 98% of responses (p1 0.9929 and 0.9933, p99 1.0085 and 1.0078, 2 seeds) and by at most 6.6%.
6. Weight lag made the spikes, in both arms: k=4, D3 peak/median 125x and 16.5x (exact, seeds 0, 1) vs 14.9x and 48.8x (default).
7. Exact, k=4, seed 0 reached w = 1.9e-25 (one token pushed down 57 nats in 4 updates) and grad norm 54.1; its 10-update train reward fell from 0.885 (updates 100-180) to 0.620 (update 196), then recovered.
8. With aligned kernels at lr 5e-7, k=4 (lag only, about the size of the kernel floor), D3 peak/median was still 6.6x and 8.4x (paper: 1.50x, with updates of 128 responses of up to 8,192 tokens, so the noise is not comparable).
9. PPO clipping cut the spikes (k=4, one seed each): D3 peak/median 4.9x (exact) and 8.0x (default), vs 125x and 14.9x unclipped at the same seed; max grad norm 2.31 and 1.98, vs 54.06 and 3.50.
10. Training did not separate at lr 2e-6: late acc default minus exact = +0.40 pp over 7 pairs (k=0, 1, 4 unclipped x 2 seeds, plus k=4 clipped); sd 0.73, se 0.27, 95% CI -0.27 to +1.07 (paired t = 1.46, 6 df). All 15 lr 2e-6 runs landed between 0.819 and 0.847. At update 0, with identical weights, greedy acc is 0.4086 (default) vs 0.3935 (exact): vLLM's kernel mode alone moves the eval by 1.5 pp.
11. lr 5e-7, k=4: late acc default minus exact = -1.23 and -0.59 pp (2 seeds).
12. lr 5e-6, k=0: late acc default minus exact = -5.61, -1.06, +1.35, +4.20 pp (4 seeds; mean -0.28, 95% CI -6.9 to +6.3: too noisy to tell). Seed 0 ran first; seeds 1-3 ran after its result. Drop from peak eval to update 300: 9.2, 5.2, 2.4, 0.5 pp (default) and 0.3, 4.7, 9.3, 7.3 pp (exact).
13. lr 1e-5, k=0: both arms collapse to 512-token truncation (late acc 0.563 exact, 0.631 default; one seed).
14. The kernel term grew little: default arm, k=0, Bernoulli KL of sampled tokens at identical weights (the paper's metric, appendix A.3), updates 250-299 over 0-49: 1.05x and 1.12x at lr 2e-6, 0.88x to 1.57x across 7 runs; 5.0e-4 at update 0 (seeds 0, 1; paper: 2e-4 at the start, median 1.2e-3 over job starts after update 8,000).

## causes
- No separation: unknown; the measured candidate is (5), a kernel-induced change below 1% in most responses' weight, small next to REINFORCE sampling noise.
- Lag spikes: the policy drove some sampled tokens down by tens of nats within 4 updates, so their w is tiny or huge; clipping caps them. Why one seed spikes more than its pair is unknown.
- Higher aligned peak/median than the paper (8): hypothesis, our per-update mean covers about 27k tokens vs their 128 responses of up to 8K tokens, so it is noisier. Second hypothesis: our lr (2e-6 constant) moves the policy more per update than theirs (1e-6 peak); the lr 5e-7 runs still peaked at 6.6x and 8.4x, so lr alone does not explain it.

## caveats
- Setup: theirs is DeepSeek-R1-Distill-Qwen-1.5B on 1,460 MATH problems, 128 responses per update (32 x 4), up to 8,192-token responses, lr 1e-6 peak with cosine decay to 1e-7, real async lag 2 and 8 (measured ~10.5), 16 GPUs, 20,000 updates. Ours is Qwen3-1.7B on GSM8K, 128 responses (16 x 8), up to 512 tokens, lr 2e-6 constant, fixed simulated lag, one H100, 300 updates; greedy acc goes from 0.39-0.41 at update 0 to 0.75-0.80 by update 25. Their standard-kernel Async IS (lag 2) declined late: KL median up 83.33x between updates 1-1,000 and 10,001-11,000, AIME24/25 pass@1 from 34.27%/27.71% to 13.96%/13.02%; at 6,000 updates it scored 45.32% vs 48.80% macro pass@1 for REINFORCE Zero (lag 2).
- Lag is fixed and simulated; real async lag varies (their nominal lag 8 measured about 10.5). One seed for the clipped cells and lr 1e-5; one greedy eval has a binomial SE of about 1.0 pp.
- In the default arm the kernel and lag terms are anti-correlated where lag is small (corr -0.415 and -0.401 at k=1, -0.405 at k=4 lr 5e-7) and nearly uncorrelated at k=4 lr 2e-6 (-0.074): the trainer's rounding error at the sampling weights enters both with opposite signs (its grad and no-grad passes agree bitwise, 30/30 updates), so only the exact arm's split is clean.
- Figures: figs/async_is_ratio.png (max w / median w per update), async_d3.png, async_decomp.png (D3 by term), async_reward.png, async_reward_lr5e-6.png. Item 5 and the correlations come from the per-token dumps (async_logw.py, LOGW.txt); every other number from the jsonl logs (async_table.py, TABLE.md).
