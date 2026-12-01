# plot_async.py RES_DIR OUT_DIR: figures for the async IS experiment.
#   async_is_ratio.png : per-update max(w)/median(w) over sampled tokens, per lag, both kernel arms
#   async_d3.png       : per-update D3 = mean(w - 1 - log w) (REINFORCE Zero's diagnostic)
#   async_reward.png   : train reward (10-update mean) and GSM8K test greedy accuracy
#   async_decomp.png   : exact arm: kernel term (0) vs weight-lag term; default arm at k=0: kernel term
# Seed 0 solid, other seeds faint. TAG=_lr5e-7 plots that LR's runs (files get the tag).
# run with: uv run --with matplotlib python plot_async.py RES_DIR OUT_DIR
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TAG = os.environ.get("TAG", "")
TT = (", lr " + TAG.replace("_lr", "")) if TAG.startswith("_lr") else ""
COL = {"exact": "tab:blue", "default": "tab:red"}
LBL = {"exact": "batch-invariant vllm + exact trainer",
       "default": "vllm defaults + textbook trainer"}


def load(mode, lag, is_, seed):
    p = f"{RES}/{mode}_lag{lag}_{is_}_s{seed}{TAG}.jsonl"
    if not os.path.exists(p):
        return None, None
    S, E = [], []
    for line in open(p):
        r = json.loads(line)
        if "step" in r:
            S.append(r)
        elif "eval_step" in r:
            E.append(r)
    return S, E


names = [os.path.basename(p) for p in glob.glob(f"{RES}/*_lag*_s[0-9]{TAG}.jsonl")]
lags = sorted({int(n.split("_lag")[1].split("_")[0]) for n in names})
seeds = sorted({int(n.split("_s")[-1].replace(TAG, "").split(".")[0]) for n in names})


def smooth(xs, k=10):
    return [sum(xs[max(0, i - k + 1): i + 1]) / len(xs[max(0, i - k + 1): i + 1])
            for i in range(len(xs))]


def style(seed):
    return dict(lw=1.0, alpha=1.0) if seed == seeds[0] else dict(lw=0.7, alpha=0.45)


for key, fname, ylab in [("w_max_over_median", "is_ratio", "max w / median w (per update)"),
                         ("d3", "d3", "D3 = mean(w - 1 - log w)")]:
    fig, axs = plt.subplots(1, len(lags), figsize=(4.2 * len(lags), 3.4), squeeze=False)
    for ax, lag in zip(axs[0], lags):
        notes = []
        for mode in ("default", "exact"):
            for seed in seeds:
                S, _ = load(mode, lag, "unclipped", seed)
                if not S:
                    continue
                ys = [r[key] for r in S]
                if key == "d3" and max(ys) == 0:
                    notes.append(f"{mode} s{seed}: D3 = 0 at every update")
                    continue
                ax.plot([r["step"] for r in S], ys, color=COL[mode],
                        label=LBL[mode] if seed == seeds[0] else None, **style(seed))
        for i, t in enumerate(notes):
            ax.text(0.02, 0.04 + 0.07 * i, t, color=COL["exact"], transform=ax.transAxes, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"lag k = {lag}, unclipped IS{TT}", fontsize=9)
        ax.set_xlabel("update")
        ax.set_ylabel(ylab)
    axs[0][-1].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/async_{fname}{TAG}.png", dpi=150)
    plt.close(fig)

fig, axs = plt.subplots(2, len(lags), figsize=(4.2 * len(lags), 6), squeeze=False)
lo = 0.75
for j, lag in enumerate(lags):
    for mode in ("default", "exact"):
        for is_, ls in (("unclipped", "-"), ("clipped", "--")):
            for seed in seeds:
                S, E = load(mode, lag, is_, seed)
                if not S:
                    continue
                lab = f"{mode}, {is_}" if seed == seeds[0] else None
                axs[0][j].plot([r["step"] for r in S], smooth([r["reward"] for r in S]),
                               color=COL[mode], ls=ls, label=lab, **style(seed))
                if E:
                    lo = min(lo, min(e["gsm8k_test_greedy_acc"] for e in E if e["eval_step"] >= 25) - 0.01)
                    axs[1][j].plot([e["eval_step"] for e in E],
                                   [e["gsm8k_test_greedy_acc"] for e in E], color=COL[mode],
                                   ls=ls, marker="o", ms=2, label=lab, **style(seed))
    axs[0][j].set_title(f"lag k = {lag}{TT}", fontsize=9)
    axs[0][j].set_ylabel("train reward (10-update mean)")
    axs[1][j].set_ylabel("gsm8k test greedy acc (1,319)")
    axs[1][j].set_xlabel("update")
for j in range(len(lags)):
    axs[1][j].set_ylim(lo, 0.88)
axs[1][0].legend(fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/async_reward{TAG}.png", dpi=150)
plt.close(fig)

# decomposition: D3 of each term per update (seed 0)
fig, axs = plt.subplots(1, len(lags), figsize=(4.2 * len(lags), 3.4), squeeze=False)
for ax, lag in zip(axs[0], lags):
    for mode, key, ls, lab in (("exact", "lag_d3", "--", "exact: weight-lag term"),
                               ("default", "d3", "-", "default: total"),
                               ("default", "kern_d3", ":", "default: kernel term")):
        if lag == 0 and key == "kern_d3":
            continue
        S, _ = load(mode, lag, "unclipped", seeds[0])
        if not S:
            continue
        S = [r for r in S if r["step"] >= lag]
        ys = [r[key] for r in S]
        if max(ys) > 0:
            ax.plot([r["step"] for r in S], ys, color=COL[mode], ls=ls, lw=0.9, label=lab)
    ax.text(0.02, 0.04, "exact: kernel term = 0 at every update", color=COL["exact"],
            transform=ax.transAxes, fontsize=7)
    ax.set_yscale("log")
    ax.set_title(f"lag k = {lag}: D3 by term{TT}", fontsize=9)
    ax.set_xlabel("update")
axs[0][-1].legend(fontsize=6, loc="upper right")
fig.tight_layout()
fig.savefig(f"{OUT}/async_decomp{TAG}.png", dpi=150)
plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
