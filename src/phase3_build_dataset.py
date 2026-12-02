"""PHASE 03 — Dataset Preparation (Bước 09, 11) + áp dụng quyết định làm sạch của Phase 02.

Đọc `reports/*.csv` do phase2 sinh ra, rồi:
  1. Loại bản sao do Roboflow export nhiều lần cùng một ảnh gốc (giữ 1 bản).
  2. Sửa lỗi chắc chắn: xóa box trùng (cùng class, IoU > 0.9), clip box ra ngoài ảnh.
  3. Remap class về quy ước dự án: 0 Bike, 1 Car, 2 Bus, 3 Truck, 4 Helmet.
  4. Group Split theo nguồn: nhóm = camera + ngày + giờ; ảnh gần trùng (pHash) được gộp
     chung nhóm (union-find) để không rò rỉ giữa train/val/test. Camera `hubbacninh`
     được giữ hẳn cho test làm "camera chưa từng thấy" (TC08).
  5. Ghi dataset đã đóng băng + data.yaml + dataset_manifest.json + cleaning_report.json.

    python src/phase3_build_dataset.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict

import numpy as np

from common import (DATASET_DIR, DATASET_NAME, HELMET, NAMES, RAW_DIR, RAW_TO_NEW, REPORTS_DIR, SEED,
                    iou_xywh, read_yolo_label)

TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}
UNSEEN_CAMERAS = {"hubbacninh"}           # chỉ xuất hiện ở test
# Họ ảnh đến từ bộ dữ liệu mũ bảo hiểm gốc: Helmet được gán có hệ thống
HELMET_FAMILIES = {"BikesHelmets", "train", "test", "val", "numeric", "plate_cam"}


def read_csv(name):
    with (REPORTS_DIR / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    audit = {r["key"]: r for r in read_csv("raw_data_audit.csv")}
    dups = read_csv("duplicate_images.csv")
    log = Counter()

    # 1) bỏ bản export trùng tên gốc: giữ bản có nhiều box nhất (ưu tiên nhãn đầy đủ hơn)
    by_stem = defaultdict(list)
    for k, r in audit.items():
        if r["corrupt"] == "1":
            log["dropped_corrupt"] += 1
            continue
        by_stem[r["stem"]].append(k)
    keep = {}
    dropped = []
    for st, ks in by_stem.items():
        ks.sort(key=lambda k: (-int(audit[k]["n_boxes"]), k))
        keep[ks[0]] = audit[ks[0]]
        for k in ks[1:]:
            dropped.append({"key": k, "reason": "duplicate_export_of_same_original", "kept": ks[0]})
    log["dropped_duplicate_exports"] = len(dropped)

    # 2) nhóm theo nguồn + gộp ảnh gần trùng
    dsu = DSU()
    for k, r in keep.items():
        g = r["group"] or f"single/{r['stem']}"
        dsu.union(k, "G:" + g)
    for d in dups:
        a, b = d["key"], d["duplicate_of"]
        if a in keep and b in keep:
            dsu.union(a, b)
    groups = defaultdict(list)
    for k in keep:
        groups[dsu.find(k)].append(k)
    log["groups"] = len(groups)

    # helmet_annotated: ảnh thuộc họ dữ liệu mũ bảo hiểm, hoặc đã có ít nhất 1 nhãn Helmet
    def helmet_ann(r):
        return r["family"] in HELMET_FAMILIES or int(r["n_Helmet"]) > 0

    # 3) chia nhóm: test giữ camera chưa thấy, phần còn lại tìm ngẫu nhiên cách chia
    #    sát 70/15/15 nhất về số ảnh và số instance từng class
    gids = list(groups)
    cols = ["n_images"] + [f"n_{n}" for n in NAMES]
    feats = np.array([[len(groups[g])] + [sum(int(keep[k][f"n_{n}"]) for k in groups[g]) for n in NAMES]
                      for g in gids], dtype=float)
    forced = np.array([any(keep[k]["camera"] in UNSEEN_CAMERAS for k in groups[g]) for g in gids])
    total = feats.sum(0)
    rng = np.random.default_rng(SEED)
    names = list(TARGET)
    tgt = np.array([TARGET[s] for s in names])
    best, best_cost = None, 1e9
    for _ in range(4000):
        a = rng.choice(3, size=len(gids), p=tgt)
        a[forced] = 2
        share = np.stack([feats[a == i].sum(0) for i in range(3)]) / total     # (3 split, 6 cột)
        cost = np.abs(share - tgt[:, None])
        cost = cost[:, 0].sum() * 3 + cost[:, 1:].sum()      # ưu tiên đúng tỉ lệ ảnh
        if cost < best_cost:
            best, best_cost = a.copy(), cost
    split_of = {k: names[best[i]] for i, g in enumerate(gids) for k in groups[g]}

    # 4) ghi dataset
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for s in names:
        (DATASET_DIR / s / "images").mkdir(parents=True)
        (DATASET_DIR / s / "labels").mkdir(parents=True)
    manifest_items = []
    inst = {s: Counter() for s in names}
    for k in sorted(keep):
        r = keep[k]
        raw_split, fname = k.split("/", 1)
        src_img = RAW_DIR / raw_split / "images" / fname
        boxes, _ = read_yolo_label(RAW_DIR / raw_split / "labels" / (src_img.stem + ".txt"))
        clean = []
        for c, x, y, w, h in boxes:
            c = RAW_TO_NEW[c]
            x1, y1, x2, y2 = max(0, x - w / 2), max(0, y - h / 2), min(1, x + w / 2), min(1, y + h / 2)
            if (x1, y1, x2, y2) != (x - w / 2, y - h / 2, x + w / 2, y + h / 2):
                log["boxes_clipped"] += 1
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                log["boxes_dropped_zero_area"] += 1
                continue
            nb = (c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            if any(b[0] == c and iou_xywh(b[1:], nb[1:]) > 0.9 for b in clean):
                log["boxes_dropped_duplicate"] += 1
                continue
            clean.append(nb)
        s = split_of[k]
        dst = DATASET_DIR / s / "images" / fname
        shutil.copy2(src_img, dst)
        (DATASET_DIR / s / "labels" / (src_img.stem + ".txt")).write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in clean), encoding="utf-8")
        for b in clean:
            inst[s][NAMES[b[0]]] += 1
        manifest_items.append({
            "file": f"{s}/images/{fname}", "split": s, "raw_split": raw_split, "source_family": r["family"],
            "camera": r["camera"], "group": dsu.find(k).removeprefix("G:"), "n_boxes": len(clean),
            "helmet_annotated": helmet_ann(r), "unseen_camera": r["camera"] in UNSEEN_CAMERAS,
            "night_like": float(r["brightness"]) < 60,
            "md5": hashlib.md5(src_img.read_bytes()).hexdigest(),
        })

    # danh sách ảnh cho các tập con đánh giá (Ultralytics đọc được file .txt liệt kê ảnh)
    subsets = {
        "valid_helmet_annotated": lambda m: m["split"] == "valid" and m["helmet_annotated"],
        "test_helmet_annotated": lambda m: m["split"] == "test" and m["helmet_annotated"],
        "test_seen_cameras": lambda m: m["split"] == "test" and not m["unseen_camera"],
        "test_unseen_camera": lambda m: m["split"] == "test" and m["unseen_camera"],
        "test_night": lambda m: m["split"] == "test" and m["night_like"],
        "train_helmet_annotated": lambda m: m["split"] == "train" and m["helmet_annotated"],
    }
    # đặt ở gốc dataset: Ultralytics thay "./" bằng thư mục chứa file .txt
    for name, fn in subsets.items():
        lines = [f"./{m['file']}" for m in manifest_items if fn(m)]
        (DATASET_DIR / f"subset_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    yaml = (f"path: {DATASET_DIR.as_posix()}\n\ntrain: train/images\nval: valid/images\ntest: test/images\n\n"
            f"nc: {len(NAMES)}\n\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    (DATASET_DIR / "data.yaml").write_text(yaml, encoding="utf-8")

    split_counts = Counter(m["split"] for m in manifest_items)
    group_counts = {s: len({m["group"] for m in manifest_items if m["split"] == s}) for s in names}
    leak = defaultdict(set)
    for m in manifest_items:
        leak[m["group"]].add(m["split"])
    stems_split = defaultdict(set)
    for m in manifest_items:
        stems_split[m["file"].split("/")[-1].split(".rf.")[0]].add(m["split"])
    phash_cross = sum(1 for d in dups if d["key"] in split_of and d["duplicate_of"] in split_of
                      and split_of[d["key"]] != split_of[d["duplicate_of"]])
    manifest = {
        "name": DATASET_NAME, "version": "1.0", "frozen": True, "seed": SEED,
        "source": {"name": "TRAFFIC DETECTION v3 (Roboflow Universe)", "license": "CC BY 4.0",
                   "url": "https://universe.roboflow.com/traffic-detection-v1tnm/traffic-detection-5wqa9/dataset/3"},
        "class_names": NAMES, "class_remap_from_raw": {str(k): v for k, v in RAW_TO_NEW.items()},
        "split_policy": "group split: camera+date+hour sessions, near-duplicates (pHash<=4) merged; "
                        f"cameras {sorted(UNSEEN_CAMERAS)} held out for test only",
        "split_counts": dict(split_counts), "group_counts": group_counts,
        "instances": {s: dict(inst[s]) for s in names},
        "leak_check": {"groups_in_multiple_splits": sum(len(v) > 1 for v in leak.values()),
                       "original_names_in_multiple_splits": sum(len(v) > 1 for v in stems_split.values()),
                       "near_duplicate_pairs_across_splits": phash_cross},
        "subsets": {n: sum(1 for m in manifest_items if fn(m)) for n, fn in subsets.items()},
        "items": manifest_items,
    }
    (DATASET_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), "utf-8")

    report = {"cleaning_actions": dict(log), "dropped_images": dropped,
              "kept_images": len(manifest_items),
              "not_auto_fixed": "annotation_errors.csv và manual_review.csv chỉ liệt kê để người rà; "
                                "không tự xóa nhãn theo dự đoán của model (Bước 07)",
              "split": {k: v for k, v in manifest.items() if k in ("split_counts", "group_counts", "instances",
                                                                   "leak_check", "subsets", "split_policy")}}
    (REPORTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    shutil.copytree(REPORTS_DIR, DATASET_DIR / "reports")
    print(json.dumps(report["cleaning_actions"], indent=1))
    print(json.dumps(report["split"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
