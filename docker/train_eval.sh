#!/bin/bash
# Train SqueezeSeg with the repository's recipe and evaluate the last checkpoint on val.
# Usage: docker/train_eval.sh [steps=25000]; logs and checkpoints go to $SQSG_LOG_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS="${1:-25000}"
LOG="${SQSG_LOG_DIR:-$(mktemp -d)}"
mkdir -p "${LOG}"
python src/train.py --dataset=KITTI --pretrained_model_path=./data/SqueezeNet/squeezenet_v1.1.pkl \
    --data_path=./data/ --image_set=train --train_dir="${LOG}/train" --net=squeezeSeg \
    --max_steps="${STEPS}" --summary_step=100 --checkpoint_step=1000 --gpu=0 2>&1 \
    | grep -v -E "^(WARNING|W[0-9]{4})" > "${LOG}/train.log"
LAST="${LOG}/train/model.ckpt-$((STEPS - 1))"
python src/eval.py --dataset=KITTI --data_path=./data/ --image_set=val \
    --eval_dir="${LOG}/eval_val" --checkpoint_path="${LAST}" --run_once=True \
    --net=squeezeSeg --gpu=0 > "${LOG}/eval.log" 2>&1
sed -n '/Evaluation summary/,$p' "${LOG}/eval.log"
python docker/check_iou.py "${LOG}/eval.log" && echo "[train] RESULT: PASS" || echo "[train] RESULT: FAIL"
