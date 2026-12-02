"""Fine-tune YOLO11 trên dataset đã đóng băng.

    python src/train.py --data Vehicle_Detection_Dataset_v2/data.yaml --model yolo11n.pt --name v2_yolo11n

Augmentation (Bước 10) — Ultralytics chỉ augment ảnh TRAIN; val/test không bị augment:
  fliplr 0.5 · flipud 0 (xe không lộn ngược) · degrees ±5 · HSV/brightness · scale 0.5 ·
  mosaic 1.0 (tắt 10 epoch cuối) · không rotation 90°. Albumentations (nếu cài) thêm blur/noise nhẹ.
Sau khi train, results.csv và args.yaml được chép sang docs/train-logs/<name>/ để nộp.
"""
from __future__ import annotations

import argparse
import shutil

from common import ROOT, SEED

AUG = dict(fliplr=0.5, flipud=0.0, degrees=5.0, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, scale=0.5,
           translate=0.1, mosaic=1.0, close_mosaic=10, mixup=0.0, shear=0.0, perspective=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--optimizer", default="SGD", help="đặt rõ để lr0 có hiệu lực ('auto' có thể bỏ qua lr0)")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    from ultralytics import YOLO
    run = ROOT / "runs" / a.name
    last = run / "weights" / "last.pt"
    if last.exists() and not (run / "weights" / ".done").exists():
        print("Tiếp tục từ", last)                 # chạy lại sau khi bị ngắt (hết RAM...) -> resume
        YOLO(str(last)).train(resume=True, workers=a.workers)
    else:
        YOLO(a.model).train(data=str(ROOT / a.data), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz,
                            batch=a.batch, lr0=a.lr0, optimizer=a.optimizer, seed=SEED, deterministic=True,
                            amp=True, workers=a.workers, project=str(ROOT / "runs"), name=a.name,
                            exist_ok=True, plots=True, **AUG)
    (run / "weights" / ".done").write_text("ok")
    out = ROOT / "docs" / "train-logs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    for f in ["results.csv", "args.yaml", "results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"]:
        if (run / f).exists():
            shutil.copy2(run / f, out / f)
    print("best:", run / "weights" / "best.pt", "| log ->", out)


if __name__ == "__main__":
    main()
