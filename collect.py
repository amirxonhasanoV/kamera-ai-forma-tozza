"""2-QADAM: o'rgatish uchun rasm yig'ish.

Kameradagi har bir odamni topadi, kuzatadi va uning rasmini (to'liq sifatda)
dataset/raw/<kamera>/<sana>/ papkasiga saqlaydi. Keyin bu rasmlar
"forma bor / yo'q" bo'yicha belgilanadi.

    python collect.py                     # birinchi kamera
    python collect.py --camera kirish_2 --show
"""
import argparse
import time
from datetime import datetime

import cv2

from core.config import ROOT, get_camera, load_config, rtsp_url
from core.stream import CameraStream
from ultralytics import YOLO  # core dan keyin: statistika yuborish o'chirilgan bo'lsin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=None, help="config.yaml dagi kamera nomi")
    ap.add_argument("--show", action="store_true", help="oynada ko'rsatish (q - chiqish)")
    ap.add_argument("--minutes", type=float, default=0, help="shuncha daqiqadan keyin o'zi to'xtaydi (0 = cheksiz)")
    ap.add_argument("--report-sec", type=float, default=30, help="necha soniyada bir xulosa chiqarish")
    args = ap.parse_args()
    deadline = time.time() + args.minutes * 60 if args.minutes > 0 else None

    cfg = load_config()
    cam = get_camera(cfg, args.camera)
    det, col = cfg["detector"], cfg["collect"]

    model = YOLO(det["model"])
    stream = CameraStream(rtsp_url(cam), cam["name"]).start()
    if not stream.wait_first_frame(20):
        raise SystemExit("Kameradan kadr kelmadi. Avval test_camera.py ni ishlating.")

    last_saved: dict[int, float] = {}
    saved_count: dict[int, int] = {}
    total, last_ts = 0, 0.0
    t_start = t_report = time.time()
    frames, saved_since, seen_ids, max_people, all_ids = 0, 0, set(), 0, set()
    print(f"[{datetime.now():%H:%M:%S}] Rasm yig'ish boshlandi ({cam['name']}). To'xtatish: Ctrl+C (yoki oynada q).")

    try:
        while deadline is None or time.time() < deadline:
            frame, ts = stream.read()
            if ts == last_ts:
                time.sleep(0.01)
                continue
            last_ts = ts

            res = model.track(
                frame, persist=True, classes=[0], conf=det["conf"], imgsz=det["imgsz"],
                device=det["device"], tracker="bytetrack.yaml", verbose=False,
            )[0]

            H, W = frame.shape[:2]
            now = time.time()
            vis = frame.copy() if args.show else None
            frames += 1
            max_people = max(max_people, len(res.boxes))

            if now - t_report >= args.report_sec:
                dt = now - t_report
                mins = (now - t_start) / 60
                print(
                    f"[{datetime.now():%H:%M:%S}] {mins:5.1f} daq | "
                    f"{'ulangan' if stream.connected else 'UZILGAN'} | "
                    f"AI {frames / dt:4.1f} kadr/s | odamlar: {max_people} | "
                    f"yangi odam: {len(seen_ids)} | saqlandi: +{saved_since} (jami {total})",
                    flush=True,
                )
                t_report, frames, saved_since, max_people = now, 0, 0, 0
                seen_ids.clear()

            if res.boxes.id is not None:
                for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.int().tolist(), res.boxes.id.int().tolist()):
                    bh = y2 - y1
                    if tid not in all_ids:
                        seen_ids.add(tid)
                        all_ids.add(tid)
                    big_enough = bh >= col["min_box_height"]
                    if (
                        big_enough
                        and now - last_saved.get(tid, 0) >= col["save_every_sec"]
                        and saved_count.get(tid, 0) < col["max_per_person"]
                    ):
                        p = col["padding"]
                        px, py = int((x2 - x1) * p), int(bh * p)
                        crop = frame[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)]
                        d = ROOT / col["out_dir"] / cam["name"] / datetime.now().strftime("%Y-%m-%d")
                        d.mkdir(parents=True, exist_ok=True)
                        fn = d / f"{datetime.now():%H%M%S_%f}_id{tid}.jpg"
                        cv2.imwrite(str(fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        last_saved[tid] = now
                        saved_count[tid] = saved_count.get(tid, 0) + 1
                        total += 1
                        saved_since += 1
                    if vis is not None:
                        color = (0, 200, 0) if big_enough else (0, 140, 255)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(vis, f"id{tid} h={bh}", (x1, y1 - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            if vis is not None:
                cv2.imshow(cam["name"], cv2.resize(vis, (1280, int(1280 * H / W))))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        cv2.destroyAllWindows()
        print(f"\n[{datetime.now():%H:%M:%S}] Tugadi. {(time.time() - t_start) / 60:.1f} daqiqa, "
              f"jami {total} ta rasm, {len(saved_count)} ta odam -> {ROOT / col['out_dir']}")


if __name__ == "__main__":
    main()
