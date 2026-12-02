#!/usr/bin/env bash
# Gọi từ scripts/run_all.sh sau khi YOLO11n train xong:
#   liệt kê lỗi trên VALID -> chọn ngưỡng trên VALID -> đo TEST một lượt
#   -> tạo demo bằng model đã chốt -> chép log nộp bài.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
RUN=v1_yolo11n_e100_b12
until [ -f "runs/$RUN/weights/.done" ]; do sleep 20; done
echo "[$(date)] $RUN train xong"

"$PY" src/evaluate.py errors --weights "runs/$RUN/weights/best.pt" > "logs/val_errors_$RUN.log" 2>&1
"$PY" src/evaluate.py val --weights "runs/$RUN/weights/best.pt" > logs/val_selection.log 2>&1
mkdir -p models
cp "runs/$RUN/weights/best.pt" models/final.pt
echo "runs/$RUN/weights/best.pt" > models/final_source.txt
echo "[$(date)] === ĐO TEST MỘT LƯỢT"
"$PY" src/evaluate.py test --weights models/final.pt > logs/test_final.log 2>&1
"$PY" src/make_demo.py > logs/demo.log 2>&1
cp "runs/$RUN/results.csv" docs/train-log.csv
echo "[$(date)] XONG PHẦN CHÍNH"
