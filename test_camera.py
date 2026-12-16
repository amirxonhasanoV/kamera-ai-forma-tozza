"""1-QADAM: kameraga ulanishni tekshirish.

    python test_camera.py            # barcha kameralar
    python test_camera.py --show     # oynada ko'rsatish (q - chiqish)
"""
import argparse
import time
from pathlib import Path

import cv2

from core.config import ROOT, load_config, rtsp_url
from core.stream import CameraStream


def check(cam: dict, show: bool):
    url = rtsp_url(cam)
    print(f"\n=== {cam['name']} ({cam['ip']}) ===")
    s = CameraStream(url, cam["name"]).start()
    if not s.wait_first_frame(15):
        print("XATO: kadr kelmadi. IP, parol, RTSP yoqilganini va bir tarmoqdaligini tekshiring.")
        s.stop()
        return

    frame, _ = s.read()
    h, w = frame.shape[:2]
    # haqiqiy FPS ni o'lchash
    last_ts, n, t0 = 0.0, 0, time.time()
    while time.time() - t0 < 5:
        fr, ts = s.read()
        if ts != last_ts:
            n += 1
            last_ts = ts
            if show:
                cv2.imshow(cam["name"], cv2.resize(fr, (960, int(960 * h / w))))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        time.sleep(0.005)
    fps = n / max(time.time() - t0, 1e-6)

    out = ROOT / "output" / "snapshots"
    out.mkdir(parents=True, exist_ok=True)
    snap = out / f"{cam['name']}.jpg"
    cv2.imwrite(str(snap), s.read()[0])
    print(f"OK: o'lcham {w}x{h}, ~{fps:.1f} kadr/soniya")
    print(f"Rasm saqlandi: {snap}")
    s.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    for cam in cfg["cameras"]:
        check(cam, args.show)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
