"""Traffic Counter VN — đếm lưu lượng theo loại xe + cảnh báo ùn tắc + chỉ số đội mũ bảo hiểm.

Dùng model đã fine-tune (models/final.pt) và ngưỡng chọn trên val (models/conf.txt).

  # ảnh hoặc thư mục ảnh -> ảnh kết quả + CSV
  python src/app.py --source path/to/img_or_folder --out docs/demo
  # video -> tracking (ByteTrack), đếm xe DUY NHẤT theo loại, cảnh báo ùn tắc theo N frame liên tiếp
  python src/app.py --source traffic.mp4 --out out/
  # giao diện web
  python src/app.py --ui

Logic quyết định (không chỉ vẽ box):
  * Đếm theo loại: Bike / Car / Bus / Truck trong từng frame; với video đếm số track ID duy nhất.
  * Mức tải PCU: quy đổi xe con tương đương (Bike 0.3, Car 1, Bus 2.5, Truck 2.5). PCU >= --jam-pcu
    (mặc định 6.0 = phân vị 90 trên nhãn train+val)
    trong >= --jam-frames frame LIÊN TIẾP mới bật "ÙN TẮC"; tắt khi < ngưỡng trong cùng số frame
    (tránh cảnh báo chớp theo từng frame).
  * Chỉ số mũ bảo hiểm = Helmet / Bike: chỉ là chỉ số tham khảo xu hướng, KHÔNG kết luận vi phạm
    (một xe chở nhiều người, mũ bị che...).
  * Làm mờ nửa dưới box xe (vùng biển số) trên ảnh xuất ra (tắt bằng --no-blur).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HELMET, NAMES, ROOT, VEHICLES, privacy_blur  # noqa: E402

PCU = {0: 0.3, 1: 1.0, 2: 2.5, 3: 2.5}
COLORS = {0: (80, 200, 80), 1: (255, 140, 0), 2: (0, 165, 255), 3: (60, 60, 230), 4: (230, 0, 230)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def load_model(weights=None):
    from ultralytics import YOLO
    w = Path(weights) if weights else ROOT / "models" / "final.pt"
    conf_f = ROOT / "models" / "conf.txt"
    conf = float(conf_f.read_text().strip()) if conf_f.exists() else 0.3
    return YOLO(str(w)), conf


class JamDetector:
    """Hysteresis theo số frame liên tiếp."""

    def __init__(self, pcu_threshold: float, n_frames: int):
        self.t, self.n, self.state = pcu_threshold, n_frames, False
        self.hist = deque(maxlen=n_frames)

    def update(self, pcu: float) -> bool:
        self.hist.append(pcu >= self.t)
        if len(self.hist) == self.n:
            if not self.state and all(self.hist):
                self.state = True
            elif self.state and not any(self.hist):
                self.state = False
        return self.state


def frame_stats(cls: np.ndarray) -> dict:
    c = Counter(int(x) for x in cls)
    bikes, helmets = c.get(0, 0), c.get(HELMET, 0)
    return {**{NAMES[i]: c.get(i, 0) for i in range(5)},
            "vehicles": sum(c.get(i, 0) for i in VEHICLES),
            "pcu": round(sum(PCU[i] * c.get(i, 0) for i in VEHICLES), 1),
            "helmet_per_bike": round(helmets / bikes, 2) if bikes else None}


def draw(img, boxes, cls, confs, ids, stats, jam, blur=True, uniq=None):
    out = privacy_blur(img, boxes, cls) if blur else img.copy()
    h, w = out.shape[:2]
    for i, (b, c, s) in enumerate(zip(boxes, cls, confs)):
        c = int(c)
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[c], 2)
        tag = NAMES[c] + (f"#{int(ids[i])}" if ids is not None else "") + f" {s:.2f}"
        cv2.putText(out, tag, (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[c], 1)
    panel_h = 58
    cv2.rectangle(out, (0, 0), (w, panel_h), (20, 20, 20), -1)       # cũng che OSD/thời gian của camera
    line1 = "  ".join(f"{NAMES[i]}:{stats[NAMES[i]]}" for i in range(4)) + f"  PCU:{stats['pcu']}"
    hp = stats["helmet_per_bike"]
    line2 = f"Helmet/Bike: {hp if hp is not None else '-'} (tham khao)"
    if uniq:
        line2 += "   Tong xe (track): " + " ".join(f"{k}:{v}" for k, v in uniq.items())
    cv2.putText(out, line1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(out, line2, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    if jam:
        cv2.rectangle(out, (w - 150, 6), (w - 6, 50), (0, 0, 220), -1)
        cv2.putText(out, "UN TAC", (w - 135, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def run_images(model, conf, paths, out_dir, jam_pcu, jam_frames, blur=True):
    """Chuỗi ảnh (ví dụ ảnh chụp định kỳ từ camera) được coi như các frame liên tiếp."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jd = JamDetector(jam_pcu, jam_frames)
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        r = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
        b, c, s = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
        st = frame_stats(c)
        jam = jd.update(st["pcu"])
        cv2.imwrite(str(out_dir / (p.stem[:40] + "_out.jpg")), draw(img, b, c, s, None, st, jam, blur))
        rows.append({"frame": p.name[:40], **st, "jam_alert": jam})
    write_rows(out_dir / "counts.csv", rows)
    return rows


def run_video(model, conf, src, out_dir, jam_pcu, jam_frames, blur=True, max_frames=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer, jd, rows = None, JamDetector(jam_pcu, jam_frames), []
    seen = {i: set() for i in VEHICLES}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        r = model.track(frame, conf=conf, imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        b, c, s = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else None
        if ids is not None:
            for cc, tid in zip(c, ids):
                if int(cc) in VEHICLES:
                    seen[int(cc)].add(int(tid))
        st = frame_stats(c)
        jam = jd.update(st["pcu"])
        uniq = {NAMES[k]: len(v) for k, v in seen.items()}
        vis = draw(frame, b, c, s, ids, st, jam, blur, uniq)
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / (Path(src).stem + "_out.mp4")),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        rows.append({"frame": i, **st, "jam_alert": jam, **{f"unique_{k}": v for k, v in uniq.items()}})
        i += 1
    cap.release()
    if writer:
        writer.release()
    write_rows(out_dir / "counts.csv", rows)
    return rows


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()))
        w.writeheader()
        w.writerows(rows)


def ui(model, conf, jam_pcu, jam_frames):
    import gradio as gr
    import tempfile

    def on_image(img, conf_v, blur):
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        r = model.predict(bgr, conf=conf_v, imgsz=640, verbose=False)[0]
        b, c, s = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
        st = frame_stats(c)
        jam = st["pcu"] >= jam_pcu
        vis = draw(bgr, b, c, s, None, st, jam, blur)
        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), {**st, "vượt_ngưỡng_PCU": jam}

    def on_video(path, conf_v, blur):
        out = Path(tempfile.mkdtemp())
        rows = run_video(model, conf_v, path, out, jam_pcu, jam_frames, blur, max_frames=900)
        last = rows[-1] if rows else {}
        summary = {k: v for k, v in last.items() if k.startswith("unique_")}
        summary["frames_ùn_tắc"] = sum(r["jam_alert"] for r in rows)
        summary["frames"] = len(rows)
        return str(next(out.glob("*_out.mp4"))), summary

    with gr.Blocks(title="Traffic Counter VN") as demo:
        gr.Markdown("## Traffic Counter VN\nĐếm xe theo loại, mức tải PCU, cảnh báo ùn tắc. "
                    "Helmet/Bike chỉ là chỉ số tham khảo, không kết luận vi phạm.")
        conf_s = gr.Slider(0.05, 0.9, value=conf, step=0.05, label=f"Ngưỡng confidence (chọn trên val: {conf})")
        blur_c = gr.Checkbox(value=True, label="Làm mờ vùng biển số")
        with gr.Tab("Ảnh"):
            i_in, i_out, i_js = gr.Image(type="numpy"), gr.Image(), gr.JSON()
            gr.Button("Phân tích").click(on_image, [i_in, conf_s, blur_c], [i_out, i_js])
        with gr.Tab("Video"):
            v_in, v_out, v_js = gr.Video(), gr.Video(), gr.JSON()
            gr.Button("Phân tích (tối đa 900 frame)").click(on_video, [v_in, conf_s, blur_c], [v_out, v_js])
    demo.launch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--out", default="out")
    ap.add_argument("--weights")
    ap.add_argument("--conf", type=float, help="ghi đè ngưỡng trong models/conf.txt")
    ap.add_argument("--jam-pcu", type=float, default=6.0,
                    help="ngưỡng PCU/frame; 6.0 = phân vị 90 PCU tính từ nhãn ảnh camera train+val")
    ap.add_argument("--jam-frames", type=int, default=3, help="số frame liên tiếp để bật/tắt cảnh báo")
    ap.add_argument("--no-blur", action="store_true")
    ap.add_argument("--ui", action="store_true")
    a = ap.parse_args()
    model, conf = load_model(a.weights)
    conf = a.conf or conf
    if a.ui:
        return ui(model, conf, a.jam_pcu, a.jam_frames)
    src = Path(a.source)
    if src.is_dir():
        paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        rows = run_images(model, conf, paths, Path(a.out), a.jam_pcu, a.jam_frames, not a.no_blur)
    elif src.suffix.lower() in VID_EXT:
        rows = run_video(model, conf, src, Path(a.out), a.jam_pcu, a.jam_frames, not a.no_blur)
    else:
        rows = run_images(model, conf, [src], Path(a.out), a.jam_pcu, a.jam_frames, not a.no_blur)
    tot = Counter()
    for r in rows:
        tot.update({k: r[k] for k in NAMES})
    print(f"{len(rows)} frame | tổng box: {dict(tot)} | frame cảnh báo ùn tắc: {sum(r['jam_alert'] for r in rows)}"
          f" | kết quả: {a.out}")


if __name__ == "__main__":
    main()
