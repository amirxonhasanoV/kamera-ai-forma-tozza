"""Namunalarni sozlash uchun: rasm(lar)dagi har bir odamni tekshiradi.

    python check_image.py output/snapshots/hozir.jpg
    python check_image.py "dataset/raw/kamera_1/2026-01-01/*.jpg" --save
--save: har bir odamning "toza" rasmi output/check/ ga saqlanadi (botga shunday ketadi).
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

from core.checker import Checker
from core.config import ROOT, load_config
from core.vision import isolate
from ultralytics import YOLO  # core dan keyin: statistika yuborish o'chirilgan bo'lsin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    seg = cfg.get("monitor", {}).get("seg_model", "yolo11n-seg.pt")
    checker = Checker(cfg.get("checker", {}), seg_model=seg)
    yolo = YOLO(str(ROOT / seg))
    print("namunalar:", {a: f"{p} bor / {n} yo'q" for a, (p, n) in checker.counts.items()})
    out = ROOT / "output" / "check"
    paths = [p for pat in args.images for p in (glob.glob(pat) or [pat])]
    for path in paths:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"{path}: o'qib bo'lmadi")
            continue
        r = yolo(img, classes=[0], conf=0.4, verbose=False)[0]
        boxes = r.boxes.xyxy.int().tolist()
        polys = list(r.masks.xy) if r.masks is not None else [None] * len(boxes)
        if not boxes:
            print(f"{path}: odam topilmadi")
        for i, box in enumerate(boxes):
            clean, mask, _ = isolate(img, box, polys[i], [p for j, p in enumerate(polys) if j != i])
            v, _ = checker.check(clean, mask)
            res = "  ".join(f"{a}: {'BOR' if x.ok else 'YOQ'} {x.score:.0%} [{x.detail}]"
                            f"{' -> ' + x.reason if x.reason else ''}" for a, x in v.items())
            print(f"{path} #{i}: {res}")
            if args.save:
                out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / f"{Path(path).stem}_{i}.jpg"), clean)


if __name__ == "__main__":
    main()
