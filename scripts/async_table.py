# async_table.py RES_DIR: markdown table of every finished run + paired default-minus-exact deltas.
import glob
import json
import os
import statistics as st
import sys

RES = sys.argv[1]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


def ci(d):
    m, sd = st.mean(d), st.stdev(d)
    se = sd / len(d) ** 0.5
    t = T975[len(d) - 1]
    return f"mean {m:+.2f} (sd {sd:.2f}, se {se:.2f}, 95% ci {m - t * se:+.2f} to {m + t * se:+.2f})"


def load(p):
    S, E, cfg = [], [], None
    for line in open(p):
        r = json.loads(line)
        if "config" in r:
            cfg = r["config"]
        elif "step" in r:
            S.append(r)
        elif "eval_step" in r:
            E.append(r)
    return cfg, S, E


runs = {}
for p in sorted(glob.glob(f"{RES}/*_lag*_s[0-9]*.jsonl")):
    n = os.path.basename(p)[:-6]
    if "smoke" in n or "decomp2" in n:
        continue
    cfg, S, E = load(p)
    if not cfg or len(S) < cfg["steps"]:
        continue
    acc = {e["eval_step"]: e["gsm8k_test_greedy_acc"] for e in E}
    late = [v for k, v in acc.items() if k >= 200]
    d3 = [r["d3"] for r in S]
    med = st.median(d3)
    tok = sum(r["tokens"] for r in S)
    runs[n] = dict(
        mode=cfg["mode"], lag=cfg["lag"], IS=cfg["IS"], lr=cfg["lr"], seed=cfg["seed"],
        d3_med=med, d3_pm=(max(d3) / med) if med > 0 else None,
        w_min=min(r["w_min"] for r in S), w_max=max(r["w_max"] for r in S),
        gt10=sum(r["frac_w_gt10"] * r["tokens"] for r in S) / tok,
        lt01=sum(r["frac_w_lt0p1"] * r["tokens"] for r in S) / tok,
        kern=st.median(r["kern_d3"] for r in S),
        kern_eq=sum(r["kern_bitwise_equal_frac"] * r["tokens"] for r in S) / tok,
        gn_max=max(r["grad_norm"] for r in S), tokens=tok,
        rew_last=sum(r["reward"] for r in S[-20:]) / 20,
        acc300=acc.get(cfg["steps"]), acc_late=sum(late) / len(late) if late else None,
        diverged=not all(r["finite"] for r in S), steps=len(S))

print("| arm | k | IS | lr | seed | D3 median | D3 peak/median | w min | w max | tokens w>10 | w<0.1 | kernel D3 median | kernel bitwise equal | max grad norm | train reward, last 20 | test acc @300 | test acc, mean 200-300 |")
print("|" + "---|" * 17)
for n, r in sorted(runs.items(), key=lambda kv: (kv[1]["lr"] != 2e-6, kv[1]["lr"], kv[1]["IS"], kv[1]["lag"], kv[1]["seed"], kv[1]["mode"])):
    pm = f"{r['d3_pm']:.1f}x" if r["d3_pm"] else "n/a (0)"
    print(f"| {r['mode']} | {r['lag']} | {r['IS']} | {r['lr']:.0e} | {r['seed']} | {r['d3_med']:.2e} | {pm} | "
          f"{r['w_min']:.1e} | {r['w_max']:.3g} | {r['gt10']:.1e} | {r['lt01']:.1e} | {r['kern']:.2e} | "
          f"{r['kern_eq']:.4f} | {r['gn_max']:.2f} | {r['rew_last']:.3f} | {r['acc300']:.4f} | {r['acc_late']:.4f} |")

print("\npaired (default - exact), same k / IS / lr / seed (pooled line: lr 5e-7 and 2e-6):")
ds, ds300 = [], []
for n, r in sorted(runs.items()):
    if r["mode"] != "default":
        continue
    m = runs.get(n.replace("default_", "exact_", 1))
    if not m:
        continue
    d, d300 = r["acc_late"] - m["acc_late"], r["acc300"] - m["acc300"]
    if r["lr"] <= 2e-6:
        ds.append(d)
        ds300.append(d300)
    print(f"  {n[8:]}: test acc mean 200-300 {d * 100:+.2f} pp, @300 {d300 * 100:+.2f} pp, "
          f"D3 median ratio {r['d3_med'] / m['d3_med'] if m['d3_med'] else float('inf'):.2f}")
if len(ds) > 1:
    print(f"  lr 5e-7 and 2e-6 pooled, n={len(ds)} pairs: test acc 200-300 {ci([x * 100 for x in ds])} pp; "
          f"@300 {ci([x * 100 for x in ds300])} pp")


# ---- facts quoted in RESULTS.md ------------------------------------------------
def steps_of(n):
    return load(f"{RES}/{n}.jsonl")[1]


print("\nfacts:")
ex = {n: r for n, r in runs.items() if r["mode"] == "exact"}
de = {n: r for n, r in runs.items() if r["mode"] == "default"}
tok_ex = sum(r["tokens"] for r in ex.values())
print(f"  exact runs: {len(ex)}, tokens {tok_ex:,}; kernel term bitwise 0 on every token in all: "
      f"{all(r['kern_eq'] == 1.0 for r in ex.values())}")
k0 = {n: r for n, r in ex.items() if r["lag"] == 0}
print(f"  exact k=0 runs: {len(k0)}, tokens {sum(r['tokens'] for r in k0.values()):,}; w == 1 everywhere: "
      f"{all(r['w_min'] == 1.0 and r['w_max'] == 1.0 for r in k0.values())}")
for n, r in sorted(runs.items()):
    if r["mode"] == "default" and r["lag"] == 0 and r["IS"] == "unclipped":
        S = steps_of(n)
        first = sum(x["kern_d3"] for x in S[:50]) / 50
        last = sum(x["kern_d3"] for x in S[-50:]) / 50
        print(f"  {n}: kernel D3 median {r['d3_med']:.2e}, peak/median {r['d3_pm']:.2f}x, w {r['w_min']:.1e}..{r['w_max']:.3g}, "
              f"bitwise equal {r['kern_eq']:.3f}, max |dlogprob| {max(x['kern_max_abs_dlogprob'] for x in S):.2f} nats, "
              f"kernel D3 updates 0-49 {first:.2e} -> 250-299 {last:.2e} ({last / first:.2f}x)")
for n, r in sorted(runs.items()):
    if r["mode"] == "default" and r["lag"] == 0 and r["IS"] == "unclipped":
        S = steps_of(n)
        a, b = sum(x["bern_kl"] for x in S[:50]) / 50, sum(x["bern_kl"] for x in S[-50:]) / 50
        print(f"  {n}: Bernoulli KL (identical weights) update 0 {S[0]['bern_kl']:.2e}, updates 0-49 {a:.2e} -> 250-299 {b:.2e} ({b / a:.2f}x)")
for n, r in sorted(runs.items()):
    if r["lr"] == 5e-6:
        acc = [e["gsm8k_test_greedy_acc"] for e in load(f"{RES}/{n}.jsonl")[2]]
        print(f"  {n}: eval peak {max(acc):.4f}, @300 {acc[-1]:.4f}, drop {100 * (max(acc) - acc[-1]):.1f} pp")
for n, r in sorted(ex.items()):
    if r["lag"] > 0:
        print(f"  {n}: weight-lag-only D3 median {r['d3_med']:.2e}, peak/median {r['d3_pm']:.1f}x, w {r['w_min']:.1e}..{r['w_max']:.3g}, max grad norm {r['gn_max']:.2f}")
mx = max((max(x["kern_max_abs_dlogprob"] for x in steps_of(n)), n) for n in de)
pm = max((r["kern"] and max(x["kern_d3"] for x in steps_of(n)) / st.median(x["kern_d3"] for x in steps_of(n)), n) for n, r in de.items())
print(f"  default runs: {len(de)}, worst kernel |dlogprob| over all {mx[0]:.2f} nats ({mx[1]}); "
      f"highest kernel D3 peak/median {pm[0]:.2f}x ({pm[1]})")
S = steps_of("exact_lag4_unclipped_s0")
sm = [sum(x["reward"] for x in S[max(0, i - 9): i + 1]) / len(S[max(0, i - 9): i + 1]) for i in range(len(S))]
i = min(range(50, len(sm)), key=lambda j: sm[j])
print(f"  exact_lag4_unclipped_s0: 10-update train reward mean over updates 100-180 {sum(sm[100:181]) / 81:.3f}, "
      f"min after update 50 {sm[i]:.3f} at update {i}; max D3 {max(x['d3'] for x in S):.3f} at update "
      f"{max(S, key=lambda x: x['d3'])['step']}; min w {min(x['w_min'] for x in S):.1e}")
for lr in sorted({r["lr"] for r in runs.values()}):
    pairs = [(n, r, runs.get(n.replace("default_", "exact_", 1))) for n, r in sorted(runs.items()) if r["mode"] == "default" and r["lr"] == lr]
    pairs = [(n, r, m) for n, r, m in pairs if m]
    if not pairs:
        continue
    d = [(r["acc_late"] - m["acc_late"]) * 100 for _, r, m in pairs]
    print(f"  lr {lr:.0e}: {len(d)} pairs, test acc 200-300 default - exact: " + ", ".join(f"{x:+.2f}" for x in d)
          + (f" pp; {ci(d)}" if len(d) > 1 else " pp")
          + f"; exact {', '.join(f'{m['acc_late']:.4f}' for _, _, m in pairs)}; default {', '.join(f'{r['acc_late']:.4f}' for _, r, _ in pairs)}")
