#!/usr/bin/env bash
# Run from the ch3-code worktree in the RTdetr environment, one training process on device 0.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git branch --show-current)" == ch3-code ]]
mkdir -p runs_ch3
exec 9>runs_ch3/.phase1.lock
flock -n 9 || { echo "Another phase 1 queue already owns this worktree"; exit 1; }
trap 'echo "[STOP] $(date -Is) line $LINENO, check queue_phase1.log" >&2' ERR
revision=${1:-$(git rev-parse HEAD)}
python=${RTDETR_PYTHON:-python}
data="$PWD/../dataset/tomato_clean_v2/tomato_clean_v2.yaml"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 GIT_TERMINAL_PROMPT=0
variants=(iasffm_dysample iasffm_magnitude ordinal_batch ordinal_image iasffm_o2m_t)
echo "[WAIT] $(date -Is) ch3_s31 -> ${variants[*]} | baseline seed=0 device=0 val only | publish thesis/ch3-code"
while tmux has-session -t ch3_s31 2>/dev/null; do sleep 20; done
echo "[BEGIN] $(date -Is) switching to checked revision $revision"
if ! git merge-base --is-ancestor "$revision" HEAD; then git merge --ff-only "$revision"; fi
git diff --exit-code "$revision" -- ultralytics configs tools train_ch3.py experiments_ch3/{common_eval,compare_val_thresholds,run_ch3_queue,publish}.py
grep -Fxq '=== ALL CHAPTER 3 PRE-FLIGHT CHECKS PASSED ===' experiments_ch3/preflight_phase1.txt
grep -Fxq 'Real val image numerical checks passed.' experiments_ch3/preflight_phase1.txt
queue=("$python" -u experiments_ch3/run_ch3_queue.py --recipe baseline --data "$data" --device 0 --seed 0 --publish --skip-verify --resume-incomplete)
# The preceding process may have ended between validation and publishing.
for variant in mal_inner_mpdiou hilo_aifi "${variants[@]}"; do
    name=r18_${variant}_baseline_seed0
    exp=runs_ch3/$name
    archived=research_results/ch3/$name/summary.json
    if [[ -f "$exp/summary.json" ]] && git cat-file -e "thesis/ch3-code:$archived" 2>/dev/null &&
        git show "thesis/ch3-code:$archived" | cmp -s - "$exp/summary.json"; then
        echo "[ARCHIVED] $name"
        continue
    fi
    extra=()
    if [[ ! -f "$exp/summary.json" && -s "$exp/inference/r18_val/metrics.json" && -s "$exp/inference/r18_val/predictions.json" ]]; then
        extra=(--finish-evaluated)
    fi
    echo "[RUN] $(date -Is) $name"
    "${queue[@]}" --variants "$variant" "${extra[@]}"
    git show "thesis/ch3-code:$archived" | cmp -s - "$exp/summary.json"
    echo "[VERIFIED] $(date -Is) $name"
done
echo "[DONE] $(date -Is) archived all requested runs"
git merge --ff-only thesis/ch3-code
