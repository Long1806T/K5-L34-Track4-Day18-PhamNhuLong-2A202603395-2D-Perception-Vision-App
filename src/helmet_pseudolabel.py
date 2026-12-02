"""Bổ sung nhãn Helmet nháp cho TẬP TRAIN (Bước 07–08, model-assisted labeling).

Vấn đề (reports/annotation_errors + kiểm tra bằng mắt): nhiều camera (namha557, namha556,
hubbacninh, phần lớn camgtlhp555...) có hàng nghìn người đi xe máy đội mũ nhưng KHÔNG gán Helmet.
Train nguyên như vậy dạy model coi mũ bảo hiểm là nền.

Cách làm:
  1. `prepare`: tạo dataset phụ chỉ có class Helmet từ các ảnh có gán Helmet (train + valid).
  2. `train`  : fine-tune YOLO11n chỉ phát hiện Helmet.
  3. `label`  : chọn ngưỡng trên valid_helmet_annotated sao cho precision >= 0.90, rồi dự đoán trên
                ảnh train; box Helmet mới (không chồng IoU>0.3 với Helmet sẵn có) được thêm vào nhãn.
                Kết quả ghi thành dataset v2 = v1 + nhãn nháp. Val/test KHÔNG bị đụng tới.

    python src/helmet_pseudolabel.py prepare
    python src/helmet_pseudolabel.py train
    python src/helmet_pseudolabel.py label
"""
from __future__ import annotations

import csv
import json
import shutil
import sys

import numpy as np

from common import DATASET_DIR, HELMET, NAMES, REPORTS_DIR, ROOT, SEED, iou_xywh

AUX = ROOT / "work" / "helmet_only"
V2 = ROOT / "Vehicle_Detection_Dataset_v2"
MIN_PRECISION = 0.90


def manifest():
    return json.loads((DATASET_DIR / "dataset_manifest.json").read_text("utf-8"))


def label_path(img_rel: str):
    p = DATASET_DIR / img_rel
    return p.parent.parent / "labels" / (p.stem + ".txt")


def prepare():
    if AUX.exists():
        shutil.rmtree(AUX)
    for m in manifest()["items"]:
        if not m["helmet_annotated"] or m["split"] not in ("train", "valid"):
            continue
        s = m["split"]
        (AUX / s / "images").mkdir(parents=True, exist_ok=True)
        (AUX / s / "labels").mkdir(parents=True, exist_ok=True)
        src = DATASET_DIR / m["file"]
        shutil.copy2(src, AUX / s / "images" / src.name)
        lines = [l for l in label_path(m["file"]).read_text().splitlines() if l.split()[0] == str(HELMET)]
        (AUX / s / "labels" / (src.stem + ".txt")).write_text(
            "".join("0 " + l.split(" ", 1)[1] + "\n" for l in lines))
    (AUX / "data.yaml").write_text(f"path: {AUX.as_posix()}\ntrain: train/images\nval: valid/images\n"
                                   "nc: 1\nnames:\n  0: Helmet\n")
    print("helmet-only dataset:", {s: len(list((AUX / s / "images").iterdir())) for s in ("train", "valid")})


def train():
    from ultralytics import YOLO
    YOLO("yolo11n.pt").train(data=str(AUX / "data.yaml"), epochs=60, patience=15, imgsz=640, batch=16,
                             seed=SEED, deterministic=True, workers=0, project=str(ROOT / "runs"),
                             name="helmet_only_yolo11n", exist_ok=True, plots=True)


def pick_threshold(model):
    """Ngưỡng nhỏ nhất đạt precision >= MIN_PRECISION trên valid (IoU 0.5)."""
    from ultralytics.utils.metrics import box_iou
    import torch
    preds, gts = [], []
    for img in sorted((AUX / "valid" / "images").iterdir()):
        r = model.predict(str(img), conf=0.05, verbose=False)[0]
        lab = (AUX / "valid" / "labels" / (img.stem + ".txt")).read_text().split("\n")
        g = np.array([[float(v) for v in l.split()[1:]] for l in lab if l.strip()]).reshape(-1, 4)
        g = np.column_stack([g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2, g[:, 0] + g[:, 2] / 2,
                             g[:, 1] + g[:, 3] / 2])
        preds.append((r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy()))
        gts.append(g)
    best = None
    for t in np.arange(0.10, 0.95, 0.05):
        tp = fp = fn = 0
        for (pb, pc), g in zip(preds, gts):
            pb = pb[pc >= t]
            matched = set()
            if len(pb) and len(g):
                iou = box_iou(torch.tensor(pb), torch.tensor(g)).numpy()
                for i in np.argsort(-pc[pc >= t]):
                    j = int(iou[i].argmax())
                    if iou[i, j] >= 0.5 and j not in matched:
                        matched.add(j)
                        tp += 1
                    else:
                        fp += 1
            else:
                fp += len(pb)
            fn += len(g) - len(matched)
        p, rcl = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        print(f"  conf={t:.2f} precision={p:.3f} recall={rcl:.3f}")
        if best is None and p >= MIN_PRECISION:
            best = (round(float(t), 2), p, rcl)
    return best


def label():
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "runs" / "helmet_only_yolo11n" / "weights" / "best.pt"))
    t, p, rcl = pick_threshold(model)
    print(f"Ngưỡng chọn trên valid: conf={t} (precision={p:.3f}, recall={rcl:.3f})")
    if V2.exists():
        shutil.rmtree(V2)
    shutil.copytree(DATASET_DIR, V2)
    added, rows = 0, []
    items = [m for m in manifest()["items"] if m["split"] == "train"]
    for m in items:
        img = V2 / m["file"]
        lab = img.parent.parent / "labels" / (img.stem + ".txt")
        lines = [l for l in lab.read_text().splitlines() if l.strip()]
        helmets = [tuple(map(float, l.split()[1:])) for l in lines if l.split()[0] == str(HELMET)]
        r = model.predict(str(img), conf=t, verbose=False)[0]
        new = []
        for (x, y, w, h), c in zip(r.boxes.xywhn.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            b = (float(x), float(y), float(w), float(h))
            if all(iou_xywh(b, hb) < 0.3 for hb in helmets):
                new.append(f"{HELMET} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}")
                rows.append({"file": m["file"], "conf": round(float(c), 3), "box": " ".join(f"{v:.4f}" for v in b)})
        if new:
            lab.write_text("\n".join(lines + new) + "\n")
            added += len(new)
    with (REPORTS_DIR / "helmet_pseudo_labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "conf", "box"])
        w.writeheader()
        w.writerows(rows)
    mf = json.loads((V2 / "dataset_manifest.json").read_text("utf-8"))
    mf.update(name=V2.name, version="2.0", changelog=[
        f"v2.0: +{added} nhãn Helmet nháp trên {len({r['file'] for r in rows})} ảnh TRAIN từ model helmet-only "
        f"(conf>={t}, precision valid={p:.3f}); valid/test giữ nguyên nhãn v1"])
    (V2 / "dataset_manifest.json").write_text(json.dumps(mf, indent=1, ensure_ascii=False), "utf-8")
    (V2 / "data.yaml").write_text((DATASET_DIR / "data.yaml").read_text().replace(DATASET_DIR.name, V2.name))
    shutil.copy2(REPORTS_DIR / "helmet_pseudo_labels.csv", V2 / "reports" / "helmet_pseudo_labels.csv")
    print(f"Đã thêm {added} box Helmet nháp vào {len({r['file'] for r in rows})} ảnh train -> {V2.name}")


if __name__ == "__main__":
    {"prepare": prepare, "train": train, "label": label}[sys.argv[1]]()
