#!/bin/bash
# runq.sh GPU [QUEUE]: run the jobs in QUEUE (one "VAR=val ..." line each, default
# $F/res/queue.txt) one at a time on GPU, until the queue is empty. Two workers
# (GPU 0 and 1) can share one queue. Job name: MODE_lagLAG_IS_sSEED[TAG].
G=$1
S=$(cd "$(dirname "$0")" && pwd)
source "$S/env.sh"   # venv, cd $F/res
Q=${2:-$F/res/queue.txt}
export VLLM_CACHE_ROOT=$F/cache/vllm_g$G TRITON_CACHE_DIR=$F/cache/triton_g$G
# use a fresh HF cache under $F if one exists (some cloud boxes restore ~/.cache from a lazily loaded disk snapshot)
[ -d "$F/hf" ] && export HF_HOME=$F/hf
while :; do
  line=$(flock "$Q.lock" sh -c "l=\$(head -n1 '$Q'); [ -n \"\$l\" ] && sed -i 1d '$Q'; printf '%s' \"\$l\"")
  [ -z "$line" ] && break
  name=$(env -i $line sh -c 'echo ${MODE}_lag${LAG:-0}_${IS:-unclipped}_s${SEED:-0}${TAG}')
  if [ -f "$name.jsonl" ] && grep -q '"done"' "$name.jsonl"; then continue; fi
  rm -f "$name.jsonl"
  echo "$(date -u +%FT%TZ) gpu$G start $name ($line)" >> "$F/logs/runq.log"
  env CUDA_VISIBLE_DEVICES=$G $line python "$S/async_grpo.py" "$name.jsonl" > "$F/logs/$name.log" 2>&1
  echo "$(date -u +%FT%TZ) gpu$G end $name rc=$?" >> "$F/logs/runq.log"
done
