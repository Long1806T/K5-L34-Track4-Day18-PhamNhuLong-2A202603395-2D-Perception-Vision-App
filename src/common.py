"""Hằng số và hàm dùng chung cho toàn pipeline Vehicle Detection."""
from __future__ import annotations

import re
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):      # console Windows mặc định cp1252 → lỗi khi in tiếng Việt
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "TRAFFIC DETECTION.v3i.yolo26"          # bản export Roboflow gốc (không sửa)
RAW_SPLITS = ["train", "valid", "test"]
DATASET_NAME = "Vehicle_Detection_Dataset_v1"
DATASET_DIR = ROOT / DATASET_NAME                         # dataset đã làm sạch + chia lại (Bước 11)
REPORTS_DIR = ROOT / "reports"                            # deliverable Phase 02
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

# Quy ước class của dự án (Bước 01-02)
NAMES = ["Bike", "Car", "Bus", "Truck", "Helmet"]
# Thứ tự class trong export Roboflow: ['Bike', 'Bus', 'Car', 'Helmet', 'Truck']
RAW_NAMES = ["Bike", "Bus", "Car", "Helmet", "Truck"]
RAW_TO_NEW = {i: NAMES.index(n) for i, n in enumerate(RAW_NAMES)}  # {0:0, 1:2, 2:1, 3:4, 4:3}
VEHICLES = {0, 1, 2, 3}
HELMET = 4


def original_stem(filename: str) -> str:
    """'abc_jpg.rf.<hash>.jpg' -> 'abc_jpg' (tên ảnh gốc trước khi Roboflow đổi tên)."""
    return Path(filename).name.split(".rf.")[0]


_DATE = re.compile(r"(\d{2})-(\d{2})-(\d{4})[_-]?(\d{2})-(\d{2})")


def source_info(filename: str) -> dict:
    """Suy ra nguồn (camera / họ dữ liệu) và phiên ghi hình từ tên file.

    group_id = camera + ngày + giờ: các frame cùng camera trong cùng một giờ được coi là
    cùng một phiên và luôn nằm chung một split (Bước 09, Group Split).
    """
    st = original_stem(filename)
    s = st[len("area_"):] if st.startswith("area_") else st
    cam, family = None, None
    if s.startswith("general_red_"):
        cam = s.split("_")[2]
    elif s.startswith("general_"):
        cam = s.split("_")[1]
    elif s.startswith("crop_"):
        cam = s.split("_")[1]
    m = _DATE.search(s)
    if cam:
        family = "camera"
        session = f"{m.group(3)}{m.group(2)}{m.group(1)}_{m.group(4)}h" if m else "nodate"
        if cam == "Test":
            cam = "Test"
        group = f"{cam}/{session}"
    else:
        m2 = re.match(r"^(\d+)-(\d+)-", s)
        if m2:
            family, cam = "plate_cam", f"cam{m2.group(2)}"
            group = cam
        elif s.startswith("BikesHelmets"):
            family, cam, group = "BikesHelmets", "BikesHelmets", None
        else:
            family = re.sub(r"[\d_\-\s]+.*$", "", s)[:20] or "numeric"
            cam, group = family, None
    return {"stem": st, "family": family, "camera": cam, "group": group}


def read_yolo_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Đọc file nhãn YOLO, trả về (boxes, errors). Không sửa gì."""
    boxes, errors = [], []
    if not path.exists():
        return boxes, ["missing_label_file"]
    for ln, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"line{ln}:wrong_field_count({len(parts)})")
            continue
        try:
            c = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"line{ln}:not_numeric")
            continue
        boxes.append((c, x, y, w, h))
    return boxes, errors


def iou_xywh(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def privacy_blur(img, boxes_xyxy, classes):
    """Làm mờ trước khi chia sẻ ảnh: (1) nửa dưới box xe = vùng biển số; (2) chữ overlay màu bão hòa
    mà một số camera tự in lên hình (biển số đọc được, cột ảnh crop biển số) + vùng lân cận."""
    import cv2
    import numpy as np
    out = img.copy()
    h, w = out.shape[:2]
    for b, c in zip(boxes_xyxy, classes):
        if int(c) in VEHICLES:
            x1, y1, x2, y2 = (int(v) for v in b)
            ym = y1 + (y2 - y1) // 2
            x1, x2, ym, y2 = max(x1, 0), min(x2, w), max(ym, 0), min(y2, h)
            if x2 > x1 and y2 > ym:
                out[ym:y2, x1:x2] = cv2.GaussianBlur(out[ym:y2, x1:x2], (31, 31), 0)
    b_, g_, r_ = (img[..., i].astype(int) for i in range(3))
    magenta = (r_ > 170) & (b_ > 170) & (g_ < 110)
    cyan = (g_ > 170) & (b_ > 170) & (r_ < 90)
    mask = ((magenta | cyan) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))   # bỏ điểm nhiễu lẻ
    if mask.sum() > 0:
        mask = cv2.dilate(mask, np.ones((25, 61), np.uint8))
        blurred = cv2.GaussianBlur(out, (41, 41), 0)
        out[mask > 0] = blurred[mask > 0]
    return out


def iter_raw_images():
    for split in RAW_SPLITS:
        for p in sorted((RAW_DIR / split / "images").iterdir()):
            if p.suffix.lower() in IMG_EXT:
                yield split, p, RAW_DIR / split / "labels" / (p.stem + ".txt")
