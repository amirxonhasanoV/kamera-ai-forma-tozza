"""YOLO modelini yuklash: Intel GPU bo'lsa OpenVINO orqali (CPU dan ~10 barobar tez)."""
from datetime import datetime
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from core.config import ROOT


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_detector(model_name, det, task="segment"):
    """(model, device, imgsz). task: segment (odam niqobi) yoki pose (tana nuqtalari)."""
    cpu = YOLO(str(ROOT / model_name))
    imgsz, device = det["imgsz"], str(det["device"])
    if device != "xpu":
        return cpu, device, imgsz
    size = [(round(imgsz * 9 / 16) + 31) // 32 * 32, imgsz]  # 16:9 kadr uchun
    try:
        path = ROOT / f"{Path(model_name).stem}_{imgsz}_openvino_model"
        if not path.exists():
            log("OpenVINO modeli tayyorlanmoqda (bir marta)...")
            Path(YOLO(str(ROOT / model_name)).export(format="openvino", imgsz=size, verbose=False)).rename(path)
        model = YOLO(str(path), task=task)
        model.predict(np.zeros((1080, 1920, 3), np.uint8), imgsz=size, device="xpu", verbose=False)
        log(f"detektor: Intel GPU, {size[1]}x{size[0]}")
        return YOLO(str(path), task=task), "xpu", size
    except Exception as e:  # GPU/OpenVINO bo'lmasa ham ishlayversin
        log(f"Intel GPU ishlamadi ({e}) - CPU da 640 bilan davom etaman")
        return cpu, "cpu", 640
