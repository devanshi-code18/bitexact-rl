# source env.sh
export F=${F:-$HOME/fl}
source $F/venv/bin/activate
export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=$F/cache/vllm TRITON_CACHE_DIR=$F/cache/triton
mkdir -p $F/res $F/logs
cd $F/res
