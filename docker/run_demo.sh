#!/bin/bash
# SqueezeSeg demo: released checkpoint on the bundled KITTI scans, runtime benchmark and,
# with --eval (or when data/lidar_2d is mounted), class-level IoU on the 2791-scan val split.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${SQSG_OUT_DIR:-$(mktemp -d)}"
CKPT="${SQSG_CHECKPOINT:-./data/SqueezeSeg/model.ckpt-23000}"
STATUS=0

echo "[demo] 1/3 segmenting the bundled scans with ${CKPT}"
python src/demo.py --checkpoint="${CKPT}" --input_path='./data/samples/*.npy' \
    --out_dir="${OUT}/samples_out" 2>&1 | grep -E "^(Detection output|Traceback|[A-Za-z.]*Error)" || true
python - "${OUT}/samples_out" <<'PY'
import glob, sys
import numpy as np
preds = sorted(glob.glob(sys.argv[1] + '/pred_*.npy'))
pngs = glob.glob(sys.argv[1] + '/plot_*.png')
for p in preds:
    c = np.bincount(np.load(p).ravel(), minlength=4)
    print('[demo]   {}: car {} ped {} cyclist {} points'.format(p.split('/')[-1], c[1], c[2], c[3]))
ok = len(preds) == 4 and len(pngs) == 4
print('[demo]   {} label maps, {} overlays'.format(len(preds), len(pngs)))
sys.exit(0 if ok else 1)
PY
[ $? -eq 0 ] || STATUS=1

echo "[demo] 2/3 runtime benchmark"
SQSG_CHECKPOINT="${CKPT}" python docker/benchmark.py 2>&1 | grep "^\[bench\]" || STATUS=1

if [ "${1:-}" = "--eval" ] || [ -n "$(ls -A data/lidar_2d 2>/dev/null)" ]; then
    echo "[demo] 3/3 validation IoU (2791 scans)"
    python src/eval.py --dataset=KITTI --data_path=./data/ --image_set=val \
        --eval_dir="${OUT}/eval_val" --checkpoint_path="${CKPT}" --run_once=True \
        --net=squeezeSeg --gpu=0 > "${OUT}/eval.log" 2>&1
    sed -n '/Evaluation summary/,$p' "${OUT}/eval.log" | grep -v -E "^(WARNING|W[0-9]{4})"
    python docker/check_iou.py "${OUT}/eval.log" || STATUS=1
else
    echo "[demo] 3/3 skipped: mount the lidar_2d dataset at data/lidar_2d for the IoU evaluation"
fi

if [ ${STATUS} -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
echo "[demo] outputs in ${OUT}"
exit ${STATUS}
