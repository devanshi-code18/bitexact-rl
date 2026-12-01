#!/bin/bash
# H100 setup: vLLM main (precompiled), Qwen3-1.7B + OLMo-2-1B weights, GSM8K
set -x
F=${F:-$HOME/fl}; mkdir -p $F/{logs,res,scripts,cache} && cd $F
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_XET_HIGH_PERFORMANCE=1
( uv venv $F/hfv -q --python 3.12 && uv pip install -q --python $F/hfv/bin/python "huggingface_hub[hf_xet]" datasets && \
  $F/hfv/bin/hf download Qwen/Qwen3-1.7B > logs/dl_qwen.log 2>&1 && \
  $F/hfv/bin/hf download allenai/OLMo-2-0425-1B > logs/dl_olmo.log 2>&1 && \
  $F/hfv/bin/python -c "from datasets import load_dataset; d=load_dataset('openai/gsm8k','main'); d['train'].to_json('$F/gsm8k_train.jsonl'); d['test'].to_json('$F/gsm8k_test.jsonl')" > logs/dl_gsm.log 2>&1 && echo DL_DONE >> logs/dl_qwen.log ) &
[ -d vllm ] || git clone -q --filter=blob:none https://github.com/vllm-project/vllm.git vllm
cd vllm && git fetch -q origin main && git checkout -q ${VLLM_SHA:-97dfd0787930b4ec17f7fa0ad745f346e13da174}
uv venv $F/venv --python 3.12 -q
VLLM_USE_PRECOMPILED=1 uv pip install --python $F/venv/bin/python -e . --torch-backend=auto > ../logs/inst.log 2>&1; echo "inst rc=$?"
uv pip install -q --python $F/venv/bin/python pytest pytest-asyncio tblib 2>&1 | tail -2
git clone -q https://github.com/thinking-machines-lab/batch_invariant_ops.git $F/batch_invariant_ops 2>&1 | tail -1
$F/venv/bin/python -c "import torch,triton,vllm;print(torch.__version__,triton.__version__,vllm.__version__)"
wait
echo SETUP_DONE
