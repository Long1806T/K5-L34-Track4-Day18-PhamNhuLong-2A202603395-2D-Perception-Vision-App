"""Tạo demo app từ chuỗi ảnh TEST của từng camera, xếp theo giờ chụp như các frame liên tiếp.

    python src/make_demo.py                       # dùng models/final.pt + models/conf.txt
    python src/make_demo.py --weights path.pt     # thử với checkpoint khác

Mặc định 2 chuỗi: camgtlhp555 (nút giao đông, thấy cảnh báo bật/tắt) và hubbacninh (camera CHƯA
từng thấy khi train). Demo không dùng để chỉnh gì: ngưỡng confidence lấy từ val, ngưỡng PCU lấy
từ nhãn train+val.

Đầu ra (đã làm mờ vùng biển số + chữ overlay của camera + che OSD):
  docs/demo.gif                    — chuỗi đầu tiên
  docs/demo/<camera>.gif           — từng chuỗi
  docs/demo/<camera>_frame_*.jpg   — frame tiêu biểu (đông nhất, vắng nhất, frame bật cảnh báo)
  docs/demo/<camera>_counts.csv    — số đếm từng frame + trạng thái cảnh báo
  docs/demo/summary.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import load_model, run_images  # noqa: E402
from common import DATASET_DIR, NAMES, ROOT  # noqa: E402

TS = re.compile(r"(\d{2})-(\d{2})-(\d{4})_(\d{2})-(\d{2})-(\d{2})")


def pick_frames(camera: str, n: int):
    """n frame test liên tiếp theo thời gian của một camera (lấy đoạn giữa)."""
    m = json.loads((DATASET_DIR / "dataset_manifest.json").read_text("utf-8"))
    frames = []
    for it in m["items"]:
        if it["camera"] != camera or it["split"] != "test":
            continue
        t = TS.search(Path(it["file"]).name)
        if t:
            d, mo, y, h, mi, s = t.groups()
            frames.append((f"{y}{mo}{d}{h}{mi}{s}", DATASET_DIR / it["file"]))
    frames.sort()
    start = max(0, len(frames) // 2 - n // 2)
    return [p for _, p in frames[start:start + n]]


def make_one(model, conf, camera, n, jam_pcu, jam_frames, demo_dir):
    frames = pick_frames(camera, n)
    tmp = ROOT / "work" / "demo_frames" / camera
    out = ROOT / "work" / "demo_out" / camera
    for d in (tmp, out):
        if d.exists():
            shutil.rmtree(d)
    tmp.mkdir(parents=True)
    for i, p in enumerate(frames):                 # đổi tên: tên gốc chứa biển số
        shutil.copy2(p, tmp / f"f{i:03d}{p.suffix}")
    rows = run_images(model, conf, sorted(tmp.iterdir()), out, jam_pcu, jam_frames, blur=True)
    shutil.copy2(out / "counts.csv", demo_dir / f"{camera}_counts.csv")
    imgs = sorted(out.glob("*_out.jpg"))
    gif = [Image.fromarray(cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (480, 480)), cv2.COLOR_BGR2RGB))
           for p in imgs]
    gif[0].save(demo_dir / f"{camera}.gif", save_all=True, append_images=gif[1:], duration=700, loop=0,
                optimize=True)
    idx = {"dong_nhat": max(range(len(rows)), key=lambda i: rows[i]["pcu"]),
           "vang_nhat": min(range(len(rows)), key=lambda i: rows[i]["pcu"])}
    first_jam = next((i for i, r in enumerate(rows) if r["jam_alert"]), None)
    if first_jam is not None:
        idx["bat_canh_bao"] = first_jam
    for k, i in idx.items():
        shutil.copy2(imgs[i], demo_dir / f"{camera}_frame_{k}.jpg")
    switches = sum(1 for a, b in zip(rows, rows[1:]) if a["jam_alert"] != b["jam_alert"])
    raw_over = sum(r["pcu"] >= jam_pcu for r in rows)
    return {"frames": len(rows), "frames_pcu_over_threshold": raw_over,
            "frames_with_jam_alert": sum(r["jam_alert"] for r in rows), "alert_state_changes": switches,
            "mean_per_frame": {n_: round(sum(r[n_] for r in rows) / len(rows), 1) for n_ in NAMES},
            "max_pcu": max(r["pcu"] for r in rows), "min_pcu": min(r["pcu"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--cameras", nargs="+", default=["camgtlhp555", "hubbacninh"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--jam-pcu", type=float, default=6.0)
    ap.add_argument("--jam-frames", type=int, default=3)
    a = ap.parse_args()

    model, conf = load_model(a.weights)
    demo = ROOT / "docs" / "demo"
    if demo.exists():
        shutil.rmtree(demo)
    demo.mkdir(parents=True)
    summary = {"weights": str(a.weights or "models/final.pt"), "conf_from_val": conf,
               "jam_rule": f"PCU >= {a.jam_pcu} trong {a.jam_frames} frame liên tiếp (bật) / "
                           f"< {a.jam_pcu} trong {a.jam_frames} frame liên tiếp (tắt)",
               "source": "ảnh TEST, xếp theo giờ chụp", "sequences": {}}
    for cam in a.cameras:
        summary["sequences"][cam] = make_one(model, conf, cam, a.n, a.jam_pcu, a.jam_frames, demo)
        summary["sequences"][cam]["camera_seen_in_training"] = cam != "hubbacninh"
    shutil.copy2(demo / f"{a.cameras[0]}.gif", ROOT / "docs" / "demo.gif")
    (demo / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
