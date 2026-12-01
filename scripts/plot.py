# plot.py: sampler/trainer logprob gap per grpo step, from logs/grpo_*.jsonl
# uv run --with matplotlib python scripts/plot.py
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ARMS = [
    ("logs/grpo_exact.jsonl", "batch-invariant vllm + exact trainer", "#2b6cb0"),
    ("logs/grpo_default.jsonl", "vllm defaults + textbook trainer", "#c53030"),
    ("logs/grpo_bi_naive.jsonl", "batch-invariant vllm + textbook trainer", "#dd6b20"),
    ("logs/grpo_default_exact.jsonl", "vllm defaults + exact trainer", "#805ad5"),
]


def load(path):
    return [r for r in map(json.loads, open(os.path.join(D, path))) if "step" in r]


runs = [(load(p), lab, c) for p, lab, c in ARMS]
fig, ax = plt.subplots(figsize=(9, 4.2))
for rs, lab, c in reversed(runs):
    ax.plot([r["step"] for r in rs], [r["max_abs_dlogprob"] for r in rs], color=c, lw=1.0 if c != "#2b6cb0" else 2.2,
            label=lab)
ax.set_yscale("symlog", linthresh=0.1)
ax.set_ylim(-0.02, 50)
ax.set_xlabel("grpo step")
ax.set_ylabel("max |logprob_trainer - logprob_sampler| (nats)")
ax.set_title("qwen3-1.7b grpo on gsm8k, 1x h100, vllm main 97dfd07879: 128 rollouts/step", fontsize=10)
ax.grid(alpha=0.3)
h, lab = ax.get_legend_handles_labels()
ax.legend(h[::-1], lab[::-1], fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.1), ncol=2)
fig.tight_layout()
os.makedirs(os.path.join(D, "figs"), exist_ok=True)
out = os.path.join(D, "figs", "gap_per_step.png")
fig.savefig(out, dpi=140)
print(os.path.relpath(out, D))
for rs, lab, _ in runs:
    tok = sum(r["tokens"] for r in rs)
    off = sum(round(r["tokens"] * (1 - r["bitwise_equal_frac"])) for r in rs)
    print(f"{lab}: steps {len(rs)}, steps with max|d|==0: {sum(r['max_abs_dlogprob'] == 0 for r in rs)}, "
          f"tokens {tok}, bitwise equal {tok - off} ({100 * (tok - off) / tok:.3f}%), "
          f"max|d| {max(r['max_abs_dlogprob'] for r in rs):.4g}, "
          f"ratio [{min(r['ratio_min'] for r in rs):.4g}, {max(r['ratio_max'] for r in rs):.4g}], "
          f"reward first20 {sum(r['reward'] for r in rs[:20]) / 20:.3f} last20 {sum(r['reward'] for r in rs[-20:]) / 20:.3f}")
