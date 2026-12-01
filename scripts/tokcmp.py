# same seeds, main vs this PR: sampled tokens identical? logprob bits?
import json, sys, torch
a = torch.load(sys.argv[1], weights_only=False)["seqs"]; b = torch.load(sys.argv[2], weights_only=False)["seqs"]
same_tok = sum(x["out_ids"] == y["out_ids"] for x, y in zip(a, b))
la = torch.cat([x["logprobs"] for x in a]); lb = torch.cat([y["logprobs"] for y in b])
print(json.dumps({"seqs": len(a), "identical_token_seqs": same_tok, "tokens": la.numel(),
                  "logprob_bits_differ": int((la.view(torch.int32) != lb.view(torch.int32)).sum()),
                  "max_abs_diff": float((la - lb).abs().max())}))
