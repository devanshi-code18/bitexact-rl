# compare1: trainer logprobs on vLLM-sampled sequences vs vLLM's returned logprobs
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bitexact import ExactQwen3  # noqa: E402

path = sys.argv[1]
naive_sets = [s.split("+") if s else [] for s in (sys.argv[2:] or [""])]
d = torch.load(path, weights_only=False)
seqs = d["seqs"]
from huggingface_hub import snapshot_download  # noqa: E402

cfg = json.load(open(os.path.join(snapshot_download(d["info"]["model"]), "config.json")))
cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
ref = torch.cat([s["logprobs"] for s in seqs]).cuda()

for naive in naive_sets:
    model = ExactQwen3(d["sd"], cfg, d["cos_sin_cache"], naive=naive)
    outs = []
    with torch.no_grad():
        B = int(os.environ.get("CHUNK", "16"))
        for i in range(0, len(seqs), B):
            chunk = seqs[i : i + B]
            toks = [s["prompt_ids"] + s["out_ids"] for s in chunk]
            outs.append(model(toks, [len(s["prompt_ids"]) for s in chunk]))
    got = torch.cat(outs)
    diff = (got - ref).abs()
    eq = (got.view(torch.int32) == ref.view(torch.int32))
    seq_eq, start = 0, 0
    for s in seqs:
        n = len(s["out_ids"])
        seq_eq += int(eq[start : start + n].all())
        start += n
    print(json.dumps({
        "naive": "+".join(naive) or "none",
        "tokens": ref.numel(),
        "bitwise_equal_tokens": int(eq.sum()),
        "bitwise_equal_seqs": f"{seq_eq}/{len(seqs)}",
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
    }))
    del model
    torch.cuda.empty_cache()
