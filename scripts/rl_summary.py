# summarize grpo.py per-step jsonl: sampler (vllm) vs trainer logprob gap over all steps.
# bitwise_equal_frac is an fp32 mean, so an all-equal step can read 0.99999994;
# tokens off per step = round(tokens * (1 - bitwise_equal_frac)).
import json, sys
for p in sys.argv[1:]:
    st = [r for r in map(json.loads, open(p)) if "step" in r]
    tok = sum(r["tokens"] for r in st)
    off = sum(round(r["tokens"] * (1 - r["bitwise_equal_frac"])) for r in st)
    zero = sum(r["max_abs_dlogprob"] == 0 for r in st)
    mx = max(r["max_abs_dlogprob"] for r in st)
    print(f"{p}: {len(st)} steps, {tok} tokens, {off} off ({100 * off / tok:.3f}%), "
          f"steps with max|dlogprob|=0: {zero}/{len(st)}, max|dlogprob| {mx}")
