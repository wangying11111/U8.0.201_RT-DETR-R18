#!/usr/bin/env bash
# Run from repository root. H is private scratch storage outside the repository.
set -euo pipefail
: "${H:?scratch directory required}" "${GT4:?frozen val_gt.json required}" "${DATA4:?train/val YAML required}"
export CUDA_VISIBLE_DEVICES="" NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
export H=$(realpath "$H") GT4=$(realpath "$GT4") DATA4=$(realpath "$DATA4")
exec 9>"$H/matrix.lock"
flock -n 9
test "$(git branch --show-current)" = ch4
test -x "$H/gpu" || install -m 755 experiments_ch4/gpu.sh "$H/gpu"
test -x "$H/commit" || { echo 'Set up a reviewed archival adapter H/commit STAGE MESSAGE before running.'; exit 2; }
trap 'echo "HALT line $LINENO at $(date)"' ERR
grep -q 'ALL CHAPTER 4 VERIFICATION GATES PASSED' "$H/verify.log"
if [[ ! -e "$H/calib.done" ]];then
  while tmux has-session -t =ch4_cal 2>/dev/null; do sleep 15; done
  test -f "$H/calib.done"
fi
python -u -m experiments_ch4.formal
echo "CH4 COMPLETE $(date)"
