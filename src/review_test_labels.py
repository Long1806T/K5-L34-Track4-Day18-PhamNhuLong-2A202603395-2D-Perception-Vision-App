"""Công cụ rà nhãn TẬP TEST bằng tay (RULES.md: "Với nhãn test, gán tay hoặc rà từng ảnh").

Chạy cục bộ, không chia sẻ (ảnh có biển số):
    python src/review_test_labels.py                 # mở http://127.0.0.1:7861
    python src/review_test_labels.py --reviewer Long
    python src/review_test_labels.py --apply         # ghi nhãn đã sửa vào dataset (tạo phiên bản 1.1)

- Thứ tự: ảnh có cảnh báo trong reports/annotation_errors.csv / manual_review.csv lên trước,
  rồi đến các ảnh còn lại. KHÔNG dùng model để gợi ý (tránh nhìn trộm test trước khi chốt model).
- Mỗi lần bấm Lưu, quyết định được ghi ngay vào reports/test_label_review.csv (dừng/tiếp lúc nào cũng được).
- Thêm box thiếu: chọn class, click góc trên-trái rồi góc dưới-phải trên ảnh.
- --apply: sao lưu nhãn gốc vào reports/test_labels_v1_original/, ghi nhãn mới, thêm changelog vào manifest.
"""

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASET_DIR, NAMES, REPORTS_DIR  # noqa: E402

REVIEW_CSV = REPORTS_DIR / "test_label_review.csv"
FIELDS = ["file", "status", "n_boxes_before", "n_boxes_after", "removed", "class_changed", "added", "note",
          "labels_after", "reviewer", "time"]
COLORS = [(80, 200, 80), (255, 140, 0), (0, 165, 255), (60, 60, 230), (230, 0, 230)]
SCALE = 1.5                                       # ảnh 640 -> hiển thị 960 cho dễ nhìn


def load_items():
    m = json.loads((DATASET_DIR / "dataset_manifest.json").read_text("utf-8"))
    items = [it for it in m["items"] if it["split"] == "test"]
    flagged = {}
    for name in ("annotation_errors.csv", "manual_review.csv"):
        p = REPORTS_DIR / name
        if p.exists():
            for r in csv.DictReader(p.open(encoding="utf-8")):
                fname = r["key"].split("/", 1)[1]
                why = r.get("error_type") or r.get("reasons")
                flagged.setdefault(fname, []).append(why)
    for it in items:
        it["flags"] = sorted(set(flagged.get(Path(it["file"]).name, [])))
    items.sort(key=lambda it: (not it["flags"], it["file"]))
    return items


def label_file(item):
    p = DATASET_DIR / item["file"]
    return p.parent.parent / "labels" / (p.stem + ".txt")


def read_boxes(item):
    rows = [l.split() for l in label_file(item).read_text().splitlines() if l.strip()]
    return [[int(r[0])] + [float(v) for v in r[1:]] for r in rows]


def load_reviews():
    if not REVIEW_CSV.exists():
        return {}
    return {r["file"]: r for r in csv.DictReader(REVIEW_CSV.open(encoding="utf-8"))}


def save_reviews(reviews):
    tmp = REVIEW_CSV.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(reviews.values())
    tmp.replace(REVIEW_CSV)


def render(item, boxes, pending=None):
    img = cv2.imread(str(DATASET_DIR / item["file"]))
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE)
    s = 640 * SCALE
    for i, (c, x, y, w, h) in enumerate(boxes):
        p1 = (int((x - w / 2) * s), int((y - h / 2) * s))
        p2 = (int((x + w / 2) * s), int((y + h / 2) * s))
        cv2.rectangle(img, p1, p2, COLORS[c], 2)
        tag = f"{i}:{NAMES[c]}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (p1[0], p1[1] - th - 4), (p1[0] + tw + 2, p1[1]), COLORS[c], -1)
        cv2.putText(img, tag, (p1[0] + 1, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if pending:
        cv2.drawMarker(img, (int(pending[0]), int(pending[1])), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def box_table(boxes):
    return [[i, NAMES[c], f"{w*640:.0f}×{h*640:.0f}"] for i, (c, x, y, w, h) in enumerate(boxes)]


def ui(reviewer, port, browser=True):
    import gradio as gr

    items = load_items()
    reviews = load_reviews()
    files = [it["file"] for it in items]

    def first_unreviewed(start=0):
        for k in list(range(start, len(items))) + list(range(0, start)):
            if items[k]["file"] not in reviews:
                return k
        return start

    def show(idx):
        it = items[idx]
        prev = reviews.get(it["file"])
        boxes = json.loads(prev["labels_after"]) if prev else read_boxes(it)
        orig = read_boxes(it)
        done = len(reviews)
        n_flag = sum(1 for x in items if x["flags"])
        info = (f"**Ảnh {idx + 1}/{len(items)}** · `{Path(it['file']).name[:70]}`  \n"
                f"camera: **{it['camera']}** · helmet_annotated: **{it['helmet_annotated']}** · "
                f"cảnh báo audit: **{', '.join(it['flags']) or 'không'}**  \n"
                f"Đã rà: **{done}/{len(items)}** ({done / len(items):.0%}) · ảnh ưu tiên: {n_flag}"
                + (f"  \n✅ Đã rà trước đó: **{prev['status']}** — {prev['note']}" if prev else ""))
        if not it["helmet_annotated"]:
            info += "  \n⚠️ Ảnh này *không* tính Helmet khi đo — chỉ cần rà 4 class xe."
        return (idx, boxes, orig, None, render(it, boxes), box_table(boxes), info,
                gr.update(choices=list(range(len(boxes))), value=[]), prev["note"] if prev else "")

    def on_click(idx, boxes, pending, add_cls, evt: gr.SelectData):
        x, y = evt.index
        if pending is None:
            return boxes, (x, y), render(items[idx], boxes, (x, y)), box_table(boxes), gr.update()
        (x1, y1), (x2, y2) = pending, (x, y)
        s = 640 * SCALE
        x1, x2 = sorted((x1 / s, x2 / s))
        y1, y2 = sorted((y1 / s, y2 / s))
        if x2 - x1 > 2 / 640 and y2 - y1 > 2 / 640:
            boxes = boxes + [[NAMES.index(add_cls), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]]
        return (boxes, None, render(items[idx], boxes), box_table(boxes),
                gr.update(choices=list(range(len(boxes))), value=[]))

    def on_delete(idx, boxes, sel):
        boxes = [b for i, b in enumerate(boxes) if i not in set(sel or [])]
        return boxes, render(items[idx], boxes), box_table(boxes), gr.update(choices=list(range(len(boxes))), value=[])

    def on_reclass(idx, boxes, sel, new_cls):
        boxes = [[NAMES.index(new_cls)] + b[1:] if i in set(sel or []) else b for i, b in enumerate(boxes)]
        return boxes, render(items[idx], boxes), box_table(boxes), gr.update(value=[])

    def on_reset(idx):
        boxes = read_boxes(items[idx])
        return boxes, None, render(items[idx], boxes), box_table(boxes), gr.update(choices=list(range(len(boxes))), value=[])

    def record(idx, boxes, orig, note, status):
        it = items[idx]
        key = lambda b: (b[0], round(b[1], 4), round(b[2], 4))
        okeys = {tuple(key(b)[1:]): b[0] for b in orig}
        nkeys = {tuple(key(b)[1:]): b[0] for b in boxes}
        removed = sum(1 for k in okeys if k not in nkeys)
        added = sum(1 for k in nkeys if k not in okeys)
        changed = sum(1 for k in okeys if k in nkeys and okeys[k] != nkeys[k])
        if status == "ok" and (removed or added or changed):
            status = "fixed"
        reviews[it["file"]] = {"file": it["file"], "status": status, "n_boxes_before": len(orig),
                               "n_boxes_after": len(boxes), "removed": removed, "class_changed": changed,
                               "added": added, "note": note or "", "labels_after": json.dumps(boxes),
                               "reviewer": reviewer, "time": datetime.now().isoformat(timespec="seconds")}
        save_reviews(reviews)
        return show(first_unreviewed(idx + 1))

    def go(idx, step):
        return show(max(0, min(len(items) - 1, idx + step)))

    def jump(n):
        return show(max(0, min(len(items) - 1, int(n) - 1)))

    with gr.Blocks(title="Rà nhãn test") as demo:
        gr.Markdown("## Rà nhãn tập TEST — Vehicle Detection\n"
                    "Màu: **Bike** xanh lá · **Car** xanh dương · **Bus** cam · **Truck** đỏ · **Helmet** tím. "
                    "Quy chuẩn: `docs/ANNOTATION_GUIDELINE.md`.")
        idx_s, boxes_s, orig_s, pend_s = gr.State(0), gr.State([]), gr.State([]), gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                img = gr.Image(type="numpy", interactive=False, label="Click 2 lần để thêm box (trên-trái → dưới-phải)")
            with gr.Column(scale=2):
                info = gr.Markdown()
                table = gr.Dataframe(headers=["#", "class", "w×h px"], interactive=False, max_height=260)
                sel = gr.CheckboxGroup(label="Chọn box (số #)")
                with gr.Row():
                    b_del = gr.Button("🗑 Xóa box đã chọn")
                    new_cls = gr.Dropdown(NAMES, value="Car", label="Đổi sang class")
                    b_rc = gr.Button("✏️ Đổi class")
                add_cls = gr.Radio(NAMES, value="Bike", label="Class cho box sẽ thêm")
                note = gr.Textbox(label="Ghi chú (vd: còn xe máy ở xa chưa gán, ảnh mờ…)")
                with gr.Row():
                    b_ok = gr.Button("✅ Đúng / Lưu sửa → tiếp", variant="primary")
                    b_flag = gr.Button("🚩 Cần xem lại → tiếp")
                with gr.Row():
                    b_prev, b_next, b_reset = gr.Button("◀ Trước"), gr.Button("Sau ▶"), gr.Button("↺ Nhãn gốc")
                    n_jump = gr.Number(label="Tới ảnh số", precision=0)
        outs = [idx_s, boxes_s, orig_s, pend_s, img, table, info, sel, note]
        demo.load(lambda: show(first_unreviewed(0)), None, outs)
        img.select(on_click, [idx_s, boxes_s, pend_s, add_cls], [boxes_s, pend_s, img, table, sel])
        b_del.click(on_delete, [idx_s, boxes_s, sel], [boxes_s, img, table, sel])
        b_rc.click(on_reclass, [idx_s, boxes_s, sel, new_cls], [boxes_s, img, table, sel])
        b_reset.click(on_reset, [idx_s], [boxes_s, pend_s, img, table, sel])
        b_ok.click(lambda i, b, o, n: record(i, b, o, n, "ok"), [idx_s, boxes_s, orig_s, note], outs)
        b_flag.click(lambda i, b, o, n: record(i, b, o, n, "flag"), [idx_s, boxes_s, orig_s, note], outs)
        b_prev.click(lambda i: go(i, -1), [idx_s], outs)
        b_next.click(lambda i: go(i, 1), [idx_s], outs)
        n_jump.submit(jump, [n_jump], outs)
    demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=browser)


def apply():
    reviews = load_reviews()
    items = {it["file"]: it for it in load_items()}
    backup = REPORTS_DIR / "test_labels_v1_original"
    changed = 0
    for f, r in reviews.items():
        if r["status"] != "fixed":
            continue
        it = items[f]
        lf = label_file(it)
        backup.mkdir(exist_ok=True)
        if not (backup / lf.name).exists():
            shutil.copy2(lf, backup / lf.name)
        boxes = json.loads(r["labels_after"])
        lf.write_text("".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
        changed += 1
    stat = {s: sum(1 for r in reviews.values() if r["status"] == s) for s in ("ok", "fixed", "flag")}
    mp = DATASET_DIR / "dataset_manifest.json"
    m = json.loads(mp.read_text("utf-8"))
    m["version"] = "1.1"
    m.setdefault("changelog", []).append(
        f"v1.1 ({datetime.now():%Y-%m-%d}): rà tay {len(reviews)}/{sum(1 for it in m['items'] if it['split']=='test')} "
        f"ảnh test — đúng {stat['ok']}, sửa {stat['fixed']}, cần xem lại {stat['flag']}; "
        f"nhãn gốc sao lưu ở reports/test_labels_v1_original/. Train/valid không đổi.")
    m["test_label_review"] = {**stat, "reviewed": len(reviews),
                              "boxes_removed": sum(int(r["removed"]) for r in reviews.values()),
                              "boxes_added": sum(int(r["added"]) for r in reviews.values()),
                              "class_changed": sum(int(r["class_changed"]) for r in reviews.values())}
    mp.write_text(json.dumps(m, indent=1, ensure_ascii=False), "utf-8")
    for cache in DATASET_DIR.glob("test/*.cache"):
        cache.unlink()
    print(json.dumps(m["test_label_review"], indent=1), f"\nĐã ghi {changed} file nhãn test.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewer", default="")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    apply() if a.apply else ui(a.reviewer, a.port, not a.no_browser)
