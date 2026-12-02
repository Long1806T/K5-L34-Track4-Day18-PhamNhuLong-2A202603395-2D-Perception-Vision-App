"""Đánh giá model. Hai chế độ, tách biệt để test không bao giờ dùng để chọn cấu hình:

  python src/evaluate.py val  --weights runs/v1_yolo11n/weights/best.pt runs/v2_yolo11n/weights/best.pt
      So sánh các model trên VALID, chọn ngưỡng confidence trên VALID -> docs/val-comparison.json,
      models/conf.txt (ngưỡng của model tốt nhất).

  python src/evaluate.py test --weights models/final.pt
      Chạy MỘT lượt trên TEST với model + ngưỡng đã chốt -> docs/test-metrics.txt/.json, docs/errors/.

Quy ước đo Helmet: chỉ trên ảnh có `helmet_annotated = true` (xem docs/ANNOTATION_GUIDELINE.md §4).
Các class xe đo trên toàn bộ tập.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import DATASET_DIR, HELMET, NAMES, ROOT, VEHICLES

DOCS = ROOT / "docs"
IOU_T = 0.5
CONF_GRID = np.round(np.arange(0.10, 0.80, 0.05), 2)


# ---------- dữ liệu ----------
def manifest_items(split):
    m = json.loads((DATASET_DIR / "dataset_manifest.json").read_text("utf-8"))
    return [it for it in m["items"] if it["split"] == split]


def load_gt(item):
    img = DATASET_DIR / item["file"]
    lab = img.parent.parent / "labels" / (img.stem + ".txt")
    rows = [list(map(float, l.split())) for l in lab.read_text().splitlines() if l.strip()]
    a = np.array(rows, dtype=float).reshape(-1, 5)
    xyxy = np.column_stack([a[:, 1] - a[:, 3] / 2, a[:, 2] - a[:, 4] / 2, a[:, 1] + a[:, 3] / 2,
                            a[:, 2] + a[:, 4] / 2]) * 640
    return a[:, 0].astype(int), xyxy


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def predict_all(model, items, conf=0.05):
    out = []
    for it in items:
        r = model.predict(str(DATASET_DIR / it["file"]), conf=conf, imgsz=640, verbose=False)[0]
        out.append((r.boxes.cls.cpu().numpy().astype(int), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))
    return out


def match_image(gt_c, gt_b, pc, pb, ps, helmet_ok):
    """Ghép tham lam theo class tại IoU 0.5. Trả về tp/fp/fn theo class + danh sách lỗi."""
    tp, fp, fn = np.zeros(5), np.zeros(5), np.zeros(5)
    errors = []
    for c in range(5):
        if c == HELMET and not helmet_ok:
            continue
        g, p, s = gt_b[gt_c == c], pb[pc == c], ps[pc == c]
        order = np.argsort(-s)
        p, s = p[order], s[order]
        iou = iou_matrix(p, g)
        used = set()
        for i in range(len(p)):
            j = int(iou[i].argmax()) if len(g) else -1
            if j >= 0 and iou[i, j] >= IOU_T and j not in used:
                used.add(j); tp[c] += 1
            else:
                fp[c] += 1
                # lỗi nhầm class: box đè lên GT class khác
                other = iou_matrix(p[i:i + 1], gt_b[gt_c != c])
                kind = "wrong_class" if other.size and other.max() >= IOU_T else "false_positive"
                errors.append({"type": kind, "cls": NAMES[c], "box": p[i].tolist(), "conf": float(s[i])})
        for j in range(len(g)):
            if j not in used:
                fn[c] += 1
                errors.append({"type": "missed", "cls": NAMES[c], "box": g[j].tolist(), "conf": None})
    return tp, fp, fn, errors


def prf_at(items, gts, preds, conf):
    tp, fp, fn = np.zeros(5), np.zeros(5), np.zeros(5)
    per_img = []
    for it, (gc, gb), (pc, pb, ps) in zip(items, gts, preds):
        keep = ps >= conf
        a, b, c, errs = match_image(gc, gb, pc[keep], pb[keep], ps[keep], it["helmet_annotated"])
        tp += a; fp += b; fn += c
        per_img.append(errs)
    p = tp / np.maximum(tp + fp, 1)
    r = tp / np.maximum(tp + fn, 1)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}, per_img


# ---------- mAP bằng Ultralytics ----------
def ultra_map(model, split_or_subset):
    """mAP chuẩn của Ultralytics trên split ('val'/'test') hoặc file subset trong dataset."""
    tmp = ROOT / "work" / "eval_yaml"
    tmp.mkdir(parents=True, exist_ok=True)
    target = {"val": "valid/images", "test": "test/images"}.get(split_or_subset, f"subset_{split_or_subset}.txt")
    y = tmp / f"{split_or_subset}.yaml"
    y.write_text(f"path: {DATASET_DIR.as_posix()}\ntrain: train/images\nval: {target}\n"
                 f"nc: 5\nnames: {NAMES}\n", encoding="utf-8")
    m = model.val(data=str(y), split="val", imgsz=640, batch=16, conf=0.001, iou=0.7, workers=0,
                  plots=False, verbose=False, project=str(ROOT / "runs" / "eval"), name=split_or_subset,
                  exist_ok=True)
    per = {}
    for i, c in enumerate(m.box.ap_class_index):
        per[NAMES[int(c)]] = {"P": float(m.box.p[i]), "R": float(m.box.r[i]),
                              "AP50": float(m.box.ap50[i]), "AP50-95": float(m.box.ap[i])}
    return per


def combined_map(model, split):
    """Class xe từ toàn bộ split; Helmet từ tập con helmet_annotated."""
    full = ultra_map(model, split)
    helm = ultra_map(model, f"{'valid' if split == 'val' else 'test'}_helmet_annotated")
    per = {n: full[n] for n in NAMES[:4] if n in full}
    if "Helmet" in helm:
        per["Helmet"] = helm["Helmet"]
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in ["P", "R", "AP50", "AP50-95"]}
    veh = {k: float(np.mean([per[n][k] for n in NAMES[:4] if n in per])) for k in ["AP50", "AP50-95"]}
    return {"per_class": per, "mean_5cls": mean, "mean_vehicles": veh}


def choose_conf(items, gts, preds):
    """Ngưỡng tối đa F1 trung bình 4 class xe trên VALID (đếm lưu lượng cần cân bằng P và R)."""
    rows = []
    for t in CONF_GRID:
        s, _ = prf_at(items, gts, preds, t)
        rows.append({"conf": float(t), "macro_f1_vehicles": float(s["f1"][:4].mean()),
                     **{f"P_{n}": float(s["precision"][i]) for i, n in enumerate(NAMES)},
                     **{f"R_{n}": float(s["recall"][i]) for i, n in enumerate(NAMES)}})
    best = max(rows, key=lambda r: r["macro_f1_vehicles"])
    return best["conf"], rows


def benchmark(model, items, n=100):
    imgs = [str(DATASET_DIR / it["file"]) for it in items[:n]]
    for p in imgs[:5]:
        model.predict(p, verbose=False)
    t = time.perf_counter()
    for p in imgs:
        model.predict(p, imgsz=640, verbose=False)
    ms = (time.perf_counter() - t) / len(imgs) * 1000
    return {"latency_ms_end_to_end": round(ms, 1), "fps": round(1000 / ms, 1), "n_images": len(imgs)}


# ---------- ảnh lỗi ----------
def privacy_blur(img, gt_c, gt_b):
    from common import privacy_blur as _pb
    return _pb(img, gt_b, gt_c)


def save_error_images(items, gts, preds, per_img, conf, k=6, out=None):
    out = out or DOCS / "errors"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    scored = sorted(range(len(items)), key=lambda i: -len(per_img[i]))
    # chọn ảnh lỗi nhiều nhất, nhưng mỗi camera/nguồn tối đa 2 ảnh để đa dạng
    chosen, per_src = [], defaultdict(int)
    for i in scored:
        src = items[i]["camera"]
        if per_src[src] < 2 and per_img[i]:
            chosen.append(i); per_src[src] += 1
        if len(chosen) == k:
            break
    color = {"missed": (0, 255, 255), "false_positive": (0, 0, 255), "wrong_class": (255, 0, 255)}
    summary = []
    for rank, i in enumerate(chosen, 1):
        it = items[i]
        img = cv2.imread(str(DATASET_DIR / it["file"]))
        gc, gb = gts[i]
        img = privacy_blur(img, gc, gb)
        for c, b in zip(gc, gb):
            if c != HELMET or it["helmet_annotated"]:
                cv2.rectangle(img, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), 1)
        for e in per_img[i]:
            x1, y1, x2, y2 = map(int, e["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), color[e["type"]], 2)
            tag = f"{e['type'][:4]}:{e['cls']}" + (f" {e['conf']:.2f}" if e["conf"] else "")
            cv2.putText(img, tag, (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color[e["type"]], 1)
        cv2.rectangle(img, (0, 0), (640, 34), (0, 0, 0), -1)   # che OSD camera
        cv2.putText(img, f"#{rank} {it['camera']} | xanh=GT vang=sot do=FP tim=nham class | conf>={conf}",
                    (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        name = f"error_{rank:02d}.jpg"
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cnt = defaultdict(int)
        for e in per_img[i]:
            cnt[f"{e['type']}:{e['cls']}"] += 1
        summary.append({"image": (out / name).relative_to(ROOT).as_posix(), "source": it["camera"], "unseen_camera": it["unseen_camera"],
                        "night_like": it["night_like"], "errors": dict(cnt)})
    return summary


def list_errors(model, weights):
    """Liệt kê lỗi của một model trên VALID (không đụng test) -> docs/val-errors/<run>/."""
    import csv
    name = Path(weights).parents[1].name if Path(weights).parent.name == "weights" else Path(weights).stem
    out = DOCS / "val-errors" / name
    items = manifest_items("valid")
    gts = [load_gt(it) for it in items]
    preds = predict_all(model, items)
    conf, curve = choose_conf(items, gts, preds)
    s, per_img = prf_at(items, gts, preds, conf)
    maps = combined_map(model, "val")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for it, errs in zip(items, per_img):
        for e in errs:
            rows.append({"image": Path(it["file"]).name[:60], "camera": it["camera"], "type": e["type"],
                         "class": e["cls"], "conf": "" if e["conf"] is None else round(e["conf"], 3),
                         "box_xyxy": " ".join(f"{v:.0f}" for v in e["box"])})
    with (out / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "camera", "type", "class", "conf", "box_xyxy"])
        w.writeheader(); w.writerows(rows)
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[r["type"]][r["class"]] += 1
    by_cam = defaultdict(int)
    for r in rows:
        by_cam[r["camera"]] += 1
    imgs = save_error_images(items, gts, preds, per_img, conf, k=6, out=out)
    summary = {"weights": weights, "split": "valid", "conf_chosen_on_valid": conf,
               "map": maps, "at_conf": {n: {"P": round(float(s["precision"][c]), 3), "R": round(float(s["recall"][c]), 3),
                                            "F1": round(float(s["f1"][c]), 3), "FP": int(s["fp"][c]), "FN": int(s["fn"][c])}
                                        for c, n in enumerate(NAMES)},
               "error_counts_by_type_class": {k: dict(v) for k, v in by.items()},
               "errors_by_camera_top10": dict(sorted(by_cam.items(), key=lambda x: -x[1])[:10]),
               "n_errors": len(rows), "example_images": imgs, "conf_curve": curve}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), "utf-8")
    print(f"=== LỖI TRÊN VALID · {name} · conf={conf}")
    print(fmt_table(maps["per_class"]))
    print("mean 5 class:", {k: round(v, 3) for k, v in maps["mean_5cls"].items()})
    for n, v in summary["at_conf"].items():
        print(f"{n:8s} P={v['P']:.3f} R={v['R']:.3f} F1={v['F1']:.3f} FP={v['FP']} FN={v['FN']}")
    print("Lỗi theo loại/class:", json.dumps(summary["error_counts_by_type_class"], ensure_ascii=False))
    print("Camera nhiều lỗi nhất:", summary["errors_by_camera_top10"])
    print("Danh sách đầy đủ:", (out / "errors.csv").relative_to(ROOT), "| ảnh:", [i["image"] for i in imgs])


def fmt_table(per):
    lines = [f"{'class':8s} {'P':>6s} {'R':>6s} {'AP50':>6s} {'AP50-95':>8s}"]
    for n, v in per.items():
        lines.append(f"{n:8s} {v['P']:6.3f} {v['R']:6.3f} {v['AP50']:6.3f} {v['AP50-95']:8.3f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["errors", "val", "test"])
    ap.add_argument("--weights", nargs="+", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO

    if a.mode == "errors":
        return list_errors(YOLO(a.weights[0]), a.weights[0])
    if a.mode == "val":
        items = manifest_items("valid")
        gts = [load_gt(it) for it in items]
        res = {}
        for w in a.weights:
            model = YOLO(w)
            maps = combined_map(model, "val")
            conf, curve = choose_conf(items, gts, predict_all(model, items))
            res[w] = {**maps, "chosen_conf": conf, "conf_curve": curve}
            print(f"\n=== {w}\n{fmt_table(maps['per_class'])}\nmean5={maps['mean_5cls']} conf*={conf}")
        best = max(res, key=lambda w: res[w]["mean_5cls"]["AP50-95"])
        (DOCS / "val-comparison.json").write_text(json.dumps({"selection_metric": "mean AP50-95 (5 class, VALID)",
                                                              "best": best, "results": res}, indent=1), "utf-8")
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "models" / "conf.txt").write_text(f"{res[best]['chosen_conf']}\n")
        print(f"\nChọn trên VALID: {best} | conf={res[best]['chosen_conf']} -> models/conf.txt")
        return

    # ---- TEST: một lượt, model + ngưỡng đã chốt ----
    model = YOLO(a.weights[0])
    conf = float((ROOT / "models" / "conf.txt").read_text().strip())
    items = manifest_items("test")
    gts = [load_gt(it) for it in items]
    preds = predict_all(model, items)
    maps = combined_map(model, "test")
    s, per_img = prf_at(items, gts, preds, conf)
    subsets = {}
    for name, f in [("seen_cameras", lambda it: not it["unseen_camera"]),
                    ("unseen_camera_hubbacninh", lambda it: it["unseen_camera"]),
                    ("night_like", lambda it: it["night_like"])]:
        idx = [i for i, it in enumerate(items) if f(it)]
        ss, _ = prf_at([items[i] for i in idx], [gts[i] for i in idx], [preds[i] for i in idx], conf)
        subsets[name] = {"n_images": len(idx),
                         **{n: {"P": round(float(ss["precision"][c]), 3), "R": round(float(ss["recall"][c]), 3),
                                "F1": round(float(ss["f1"][c]), 3), "n_gt": int(ss["tp"][c] + ss["fn"][c])}
                            for c, n in enumerate(NAMES)}}
        subsets[name]["AP_ultralytics"] = ultra_map(model, {"seen_cameras": "test_seen_cameras",
                                                            "unseen_camera_hubbacninh": "test_unseen_camera",
                                                            "night_like": "test_night"}[name])
    speed = benchmark(model, items)
    errors = save_error_images(items, gts, preds, per_img, conf)
    at_conf = {n: {"P": round(float(s["precision"][c]), 3), "R": round(float(s["recall"][c]), 3),
                   "F1": round(float(s["f1"][c]), 3), "TP": int(s["tp"][c]), "FP": int(s["fp"][c]),
                   "FN": int(s["fn"][c])} for c, n in enumerate(NAMES)}
    result = {"weights": a.weights[0], "conf": conf, "n_test_images": len(items),
              "n_test_helmet_annotated": sum(it["helmet_annotated"] for it in items),
              "ultralytics_map": maps, "at_conf_iou0.5": at_conf, "subsets": subsets, "speed": speed,
              "error_images": errors}
    (DOCS / "test-metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), "utf-8")
    txt = [f"TEST · weights={a.weights[0]} · conf={conf} (chọn trên valid) · {len(items)} ảnh test",
           f"Helmet đo trên {result['n_test_helmet_annotated']} ảnh test có gán Helmet; class xe trên toàn bộ.",
           "", "== mAP (Ultralytics, conf=0.001) ==", fmt_table(maps["per_class"]),
           f"mean 5 class: {json.dumps({k: round(v, 3) for k, v in maps['mean_5cls'].items()})}",
           f"mean 4 class xe: {json.dumps({k: round(v, 3) for k, v in maps['mean_vehicles'].items()})}",
           "", f"== Precision / Recall / F1 tại conf={conf}, IoU 0.5 ==",
           *[f"{n:8s} P={v['P']:.3f} R={v['R']:.3f} F1={v['F1']:.3f} TP={v['TP']} FP={v['FP']} FN={v['FN']}"
             for n, v in at_conf.items()],
           "", "== Tập con ==", json.dumps(subsets, indent=1, ensure_ascii=False),
           "", f"== Tốc độ (RTX 5050 Laptop, PyTorch, imgsz 640, batch 1) == {speed}"]
    (DOCS / "test-metrics.txt").write_text("\n".join(txt), "utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
