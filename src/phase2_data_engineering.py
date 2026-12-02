"""PHASE 02 — Data Engineering & Data Cleaning (Bước 04–08).

Chỉ ĐỌC dữ liệu gốc trong `TRAFFIC DETECTION.v3i.yolo26/` và ghi báo cáo vào `reports/`.
Không xóa hay sửa nhãn nào; việc làm sạch thật sự diễn ra ở `phase3_build_dataset.py`
dựa trên các báo cáo này.

    python src/phase2_data_engineering.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from common import (HELMET, NAMES, RAW_DIR, RAW_NAMES, RAW_TO_NEW, REPORTS_DIR, VEHICLES,
                    iou_xywh, iter_raw_images, read_yolo_label, source_info)

NEAR_DUP_HAMMING = 4      # pHash 64-bit: <=4 bit khác nhau → gần trùng (đã kiểm bằng mắt)
SMALL_PX = 32             # COCO: diện tích < 32x32 px là đối tượng nhỏ


def phash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8]
    bits = (d > np.median(d[1:].ravel())).ravel()     # bỏ hệ số DC khi lấy median
    return int("".join("1" if b else "0" for b in bits), 2)


def write_csv(name: str, rows: list[dict], fields: list[str] | None = None):
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / name
    fields = fields or (list(rows[0].keys()) if rows else ["empty"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {path.relative_to(REPORTS_DIR.parent)} ({len(rows)} dòng)")


def main():
    audit, invalid, ann_err, review = [], [], [], []
    hashes_md5, hashes_p = {}, {}
    print("Bước 04-05: kiểm kê + kiểm tra cấu trúc ...")
    for split, img_p, lab_p in iter_raw_images():
        key = f"{split}/{img_p.name}"
        info = source_info(img_p.name)
        row = {"key": key, "raw_split": split, **info, "corrupt": 0, "width": 0, "height": 0,
               "n_boxes": 0, "brightness": 0.0, "n_small": 0}
        data = img_p.read_bytes()
        hashes_md5[key] = hashlib.md5(data).hexdigest()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            row["corrupt"] = 1
            invalid.append({"key": key, "line": "", "problem": "corrupt_image", "detail": ""})
            audit.append(row)
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        row.update(width=w, height=h, brightness=round(float(gray.mean()), 1))
        hashes_p[key] = phash(gray)

        boxes, errs = read_yolo_label(lab_p)
        for e in errs:
            invalid.append({"key": key, "line": e.split(":")[0], "problem": e.split(":")[-1], "detail": ""})
        valid = []
        for i, (c, x, y, bw, bh) in enumerate(boxes, 1):
            prob = None
            if not 0 <= c < len(RAW_NAMES):
                prob = "class_id_out_of_range"
            elif bw <= 0 or bh <= 0:
                prob = "non_positive_area"
            elif x - bw / 2 < -1e-3 or y - bh / 2 < -1e-3 or x + bw / 2 > 1 + 1e-3 or y + bh / 2 > 1 + 1e-3:
                prob = "box_out_of_image"
            if prob:
                invalid.append({"key": key, "line": f"line{i}", "problem": prob,
                                "detail": f"{c} {x:.4f} {y:.4f} {bw:.4f} {bh:.4f}"})
                if prob == "box_out_of_image":          # vẫn giữ để audit chất lượng, sẽ được clip
                    valid.append((RAW_TO_NEW[c], x, y, bw, bh))
                continue
            valid.append((RAW_TO_NEW[c], x, y, bw, bh))
        row["n_boxes"] = len(valid)
        for c in range(len(NAMES)):
            row[f"n_{NAMES[c]}"] = sum(1 for b in valid if b[0] == c)
        row["n_small"] = sum(1 for b in valid if b[3] * w * b[4] * h < SMALL_PX ** 2)
        if not valid and not errs:
            row["background"] = 1
        audit.append(row)

        # Bước 07: heuristic tìm lỗi nhãn — chỉ LIỆT KÊ, không tự xóa
        def flag(kind, detail, severity="review"):
            ann_err.append({"key": key, "error_type": kind, "detail": detail, "severity": severity})

        for i, a in enumerate(valid):
            ca = NAMES[a[0]]
            if a[3] * w < 3 or a[4] * h < 3:
                flag("box_too_small", f"{ca} {a[3]*w:.1f}x{a[4]*h:.1f}px")
            if a[0] in VEHICLES and a[3] * a[4] > 0.9:
                flag("box_too_large", f"{ca} covers {a[3]*a[4]:.0%} image")
            if a[0] == HELMET and a[3] * a[4] > 0.15:
                flag("helmet_box_too_large", f"Helmet covers {a[3]*a[4]:.0%} image")
            ar = max(a[3] * w / max(a[4] * h, 1e-6), a[4] * h / max(a[3] * w, 1e-6))
            if ar > 8:
                flag("extreme_aspect_ratio", f"{ca} ratio {ar:.1f}")
            for b in valid[i + 1:]:
                iou = iou_xywh(a[1:], b[1:])
                if a[0] == b[0] and iou > 0.9:
                    flag("duplicate_box", f"{ca} IoU={iou:.2f}", "error")
                elif a[0] != b[0] and a[0] in VEHICLES and b[0] in VEHICLES and iou > 0.7:
                    flag("vehicle_class_conflict", f"{ca}/{NAMES[b[0]]} IoU={iou:.2f}", "error")
        bikes = [b for b in valid if b[0] == 0]
        for hb in (b for b in valid if b[0] == HELMET):
            hx1, hy1 = hb[1] - hb[3] / 2, hb[2] - hb[4] / 2
            hx2, hy2 = hb[1] + hb[3] / 2, hb[2] + hb[4] / 2
            # Helmet phải nằm gần một Bike (người đi xe máy). Mở rộng box Bike lên trên 60% chiều cao
            near = any(hx2 > b[1] - b[3] / 2 and hx1 < b[1] + b[3] / 2
                       and hy2 > b[2] - b[4] / 2 - 0.6 * b[4] and hy1 < b[2] + b[4] / 2 for b in bikes)
            if not near:
                flag("helmet_without_bike", "Helmet không gần box Bike nào (ảnh crop? thiếu nhãn Bike?)")

    # Bước 06: trùng tuyệt đối + gần trùng
    print("Bước 06: dedup MD5 + pHash ...")
    dup_rows = []
    by_md5 = defaultdict(list)
    for k, h in hashes_md5.items():
        by_md5[h].append(k)
    for h, ks in by_md5.items():
        if len(ks) > 1:
            for k in ks[1:]:
                dup_rows.append({"key": k, "duplicate_of": ks[0], "method": "md5", "distance": 0,
                                 "cross_split": int(k.split("/")[0] != ks[0].split("/")[0])})
    # cùng tên ảnh gốc nhưng nhiều bản export (Roboflow nhân bản)
    by_stem = defaultdict(list)
    for r in audit:
        by_stem[r["stem"]].append(r["key"])
    for st, ks in by_stem.items():
        for k in ks[1:]:
            dup_rows.append({"key": k, "duplicate_of": ks[0], "method": "same_original_name", "distance": "",
                             "cross_split": int(k.split("/")[0] != ks[0].split("/")[0])})
    keys = list(hashes_p)
    arr = np.array([hashes_p[k] for k in keys], dtype=np.uint64)
    near_pairs = 0
    for i in range(len(keys)):
        d = np.bitwise_count(arr[i + 1:] ^ arr[i])
        for j in np.nonzero(d <= NEAR_DUP_HAMMING)[0]:
            k2 = keys[i + 1 + j]
            near_pairs += 1
            dup_rows.append({"key": k2, "duplicate_of": keys[i], "method": "phash", "distance": int(d[j]),
                             "cross_split": int(k2.split("/")[0] != keys[i].split("/")[0])})
    write_csv("duplicate_images.csv", dup_rows, ["key", "duplicate_of", "method", "distance", "cross_split"])

    # Bước 04: báo cáo kiểm kê
    print("Bước 04: ghi báo cáo ...")
    fields = ["key", "raw_split", "stem", "family", "camera", "group", "corrupt", "width", "height",
              "n_boxes", *[f"n_{n}" for n in NAMES], "n_small", "brightness", "background"]
    write_csv("raw_data_audit.csv", audit, fields)
    write_csv("invalid_labels.csv", invalid, ["key", "line", "problem", "detail"])
    write_csv("annotation_errors.csv", ann_err, ["key", "error_type", "detail", "severity"])

    # Bước 08: phân bố class + mẫu khó
    dist = []
    for c, n in enumerate(NAMES):
        col = f"n_{n}"
        inst = sum(r.get(col, 0) for r in audit)
        imgs = sum(1 for r in audit if r.get(col, 0) > 0)
        dist.append({"class_id": c, "class": n, "raw_class_id": RAW_NAMES.index(n), "instances": inst,
                     "images_with_class": imgs})
    for split in ["train", "valid", "test"]:
        for d in dist:
            d[f"instances_{split}"] = sum(r.get(f"n_{d['class']}", 0) for r in audit if r["raw_split"] == split)
    write_csv("class_distribution.csv", dist)

    # Ảnh cần người xem lại: lỗi mức "error", ảnh nền không nhãn, ảnh có nhiều cảnh báo
    err_count = Counter(e["key"] for e in ann_err)
    sev = {e["key"] for e in ann_err if e["severity"] == "error"}
    for r in audit:
        reasons = []
        if r["key"] in sev:
            reasons.append("annotation_error")
        if err_count[r["key"]] >= 3:
            reasons.append(f"{err_count[r['key']]}_warnings")
        if r.get("background"):
            reasons.append("no_objects")
        if reasons:
            review.append({"key": r["key"], "reasons": ";".join(reasons), "status": "pending", "reviewer": "",
                           "decision": ""})
    write_csv("manual_review.csv", review, ["key", "reasons", "status", "reviewer", "decision"])

    ok = [r for r in audit if not r["corrupt"]]
    br = np.array([r["brightness"] for r in ok])
    summary = {
        "raw_dataset": RAW_DIR.name,
        "images": len(audit),
        "unique_original_names": len(by_stem),
        "corrupt_images": sum(r["corrupt"] for r in audit),
        "background_images": sum(1 for r in audit if r.get("background")),
        "boxes_total": sum(r["n_boxes"] for r in audit),
        "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in ok)),
        "raw_split_counts": dict(Counter(r["raw_split"] for r in audit)),
        "invalid_label_issues": dict(Counter(i["problem"] for i in invalid)),
        "annotation_issue_counts": dict(Counter(e["error_type"] for e in ann_err)),
        "duplicates": {
            "md5_exact": sum(1 for d in dup_rows if d["method"] == "md5"),
            "same_original_name": sum(1 for d in dup_rows if d["method"] == "same_original_name"),
            "phash_near_pairs": near_pairs,
            "cross_split_any_method": sum(d["cross_split"] for d in dup_rows),
        },
        "diversity": {   # Bước 03 — kiểm tra định lượng thô
            "night_like_brightness_lt_60": int((br < 60).sum()),
            "dark_60_90": int(((br >= 60) & (br < 90)).sum()),
            "normal_ge_90": int((br >= 90).sum()),
            "crowded_ge_20_boxes": sum(1 for r in ok if r["n_boxes"] >= 20),
            "images_with_small_objects": sum(1 for r in ok if r["n_small"] > 0),
            "small_object_instances": sum(r["n_small"] for r in ok),
            "families": dict(Counter(r["family"] for r in audit)),
            "cameras": dict(Counter(r["camera"] for r in audit)),
        },
        "manual_review_images": len(review),
    }
    (REPORTS_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "diversity"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
