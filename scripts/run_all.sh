#!/usr/bin/env bash
# Toàn bộ phần model, chạy từ gốc repo:  bash scripts/run_all.sh
#   train YOLO11n (epochs=100, batch=12, lr0=0.01, SGD, patience=20, seed=42) trên dataset v1
#   -> liệt kê lỗi trên VALID -> chọn ngưỡng trên VALID -> đo TEST một lượt -> demo -> chép log nộp bài.
# Bị ngắt giữa chừng (vd. Windows hết bộ nhớ ảo) thì chạy lại đúng lệnh này: train.py tự resume từ last.pt.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
export PY
mkdir -p logs models
RUN=v1_yolo11n_e100_b12
for attempt in 1 2 3 4 5; do
  "$PY" src/train.py --data Vehicle_Detection_Dataset_v1/data.yaml --model yolo11n.pt --name "$RUN" \
      --epochs 100 --batch 12 --lr0 0.01 --optimizer SGD --patience 20 --workers 2 \
      >> "logs/train_$RUN.log" 2>&1 && break
  echo "[$(date)] $RUN lỗi lần $attempt, resume từ last.pt..." >> logs/pipeline.log
  sleep 20
done
bash scripts/finish_after_train.sh >> logs/finish.log 2>&1
