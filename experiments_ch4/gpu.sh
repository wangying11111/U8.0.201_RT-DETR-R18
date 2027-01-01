#!/bin/bash
set -eo pipefail
exec 8>"$H/gpu.lock"
flock -n 8
until p=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) && m=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) && [[ -z "$p" && "$m" =~ ^[0-9]+$ && "$m" -lt 1536 ]];do sleep 20;done
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
exec python -u "$@"
