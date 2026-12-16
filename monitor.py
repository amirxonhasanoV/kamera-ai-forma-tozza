"""3-QADAM: forma nazorati + Telegram bot.

Kadrga yangi kirgan har bir odamni darhol tekshiradi (3 ta toza kadr bo'yicha),
rasmini olomondan ajratib (faqat shu odam ko'rinadi) Telegram botga yuboradi.
Bir joyda turgan yoki qayta ko'ringan odam `repeat_minutes` o'tmaguncha qayta yuborilmaydi.

    python monitor.py               # birinchi kamera
    python monitor.py --show        # oynada ko'rsatish (q - chiqish)
    python monitor.py --camera kirish_2
"""
import argparse
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from core.checker import ATTRS, Checker
from core.config import ROOT, get_camera, load_config, rtsp_url
from core.detector import load_detector, log
from core.stream import CameraStream
from core.telegram import TelegramBot
from core.vision import facing_front, iou, isolate, natural_photo, occlusion, sharpness
from ultralytics import YOLO  # core dan keyin: statistika yuborish o'chirilgan bo'lsin

NAMES = {"forma": ("👔", "Forma")}


def caption(cam_name, verdicts, n):
    lines = [f"📷 <b>{cam_name}</b> | {datetime.now():%Y-%m-%d %H:%M:%S}"]
    for attr, (ok, score, reason) in verdicts.items():
        icon, title = NAMES[attr]
        line = f"{icon} {title}: {'✅ bor' if ok else '❌ yo‘q'}  <i>({score:.0%})</i>"
        if not ok and reason:
            line += f"\n      ↳ {reason}"
        lines.append(line)
    lines.append(f"<i>{n} ta kadr bo'yicha</i>")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--report-sec", type=float, default=30)
    ap.add_argument("--no-telegram", action="store_true", help="botga yubormasdan sinash")
    args = ap.parse_args()

    cfg = load_config()
    cam = get_camera(cfg, args.camera)
    mon = cfg.get("monitor", {})
    det = {**cfg["detector"], **{k: mon[k] for k in ("imgsz", "conf", "device") if k in mon}}
    min_h = mon.get("min_box_height", 300)
    near_h = max(min_h, mon.get("near_min_height", 300))  # shundan kichik odam "uzoqda": yaqinlashishini kutamiz
    far_wait = mon.get("far_wait_sec", 8)
    every = mon.get("check_every_sec", 0.3)
    votes = mon.get("votes", 3)
    send_mode = mon.get("send", "all")  # all | violations
    pad = mon.get("padding", 0.08)
    max_occ = mon.get("max_occlusion", 0.25)
    repeat_sec = mon.get("repeat_minutes", 30) * 60
    same_sim = mon.get("same_person_similarity", 0.95)
    seg_model = mon.get("seg_model", "yolo11n-seg.pt")
    min_aspect = mon.get("min_aspect", 1.3)
    short_sec, short_sim = 90, mon.get("short_same_similarity", 0.85)

    log("Modellar yuklanmoqda...")
    checker = Checker(cfg.get("checker", {}), seg_model=seg_model)
    for attr, (npos, nneg) in checker.counts.items():
        log(f"namunalar: {attr}: {npos} ta bor, {nneg} ta yo'q")

    stats = {"start": time.time(), "people": 0, "sent": 0, "repeat": 0, "forma_no": 0}

    def status():
        m = (time.time() - stats["start"]) / 60
        return (f"📷 {cam['name']}: {'ulangan' if stream.connected else 'UZILGAN'}\n"
                f"⏱ {m:.0f} daqiqa ishlayapti\n👥 tekshirilgan odamlar: {stats['people']}\n"
                f"👔 formasiz: {stats['forma_no']}\n"
                f"🔁 takroriy (yuborilmadi): {stats['repeat']}")

    bot = TelegramBot({} if args.no_telegram else cfg.get("telegram", {}), status_fn=status).start()
    model, det_device, det_size = load_detector(seg_model, det)
    pose = YOLO(str(ROOT / mon.get("pose_model", "yolo11n-pose.pt")))
    stream = CameraStream(rtsp_url(cam), cam["name"]).start()
    if not stream.wait_first_frame(20):
        raise SystemExit("Kameradan kadr kelmadi. Avval test_camera.py ni ishlating.")
    bot.send_text(f"▶️ Nazorat boshlandi: <b>{cam['name']}</b>")
    log(f"Nazorat boshlandi ({cam['name']}). To'xtatish: Ctrl+C (yoki oynada q).")

    tracks: dict[int, dict] = {}
    lost: list[dict] = []     # yaqinda ko'rinmay qolganlar (ID almashsa, shu joyda davom ettiramiz)
    gallery: list[tuple] = []  # (vektor, yuborilgan_vaqt) - qayta yubormaslik uchun
    out_dir = ROOT / "output" / "natijalar" / cam["name"]
    t_report, frames, last_ts = time.time(), 0, 0.0

    def finalize(tid, tr, now):
        tr["done"] = True
        # yaqindan olingan kadrlar bo'lsa - faqat ular, bo'lmasa uzoqdagilar bo'yicha qaror
        near = [j for j, f in enumerate(tr["far"]) if not f]
        if near:
            tr["checks"] = [tr["checks"][j] for j in near]
            tr["embs"] = [tr["embs"][j] for j in near]
            tr["far"] = [False] * len(near)
        n = len(tr["checks"])
        emb = np.mean(tr["embs"], axis=0)
        emb /= np.linalg.norm(emb) + 1e-9
        tr["emb"] = emb
        # shu odam yaqinda yuborilganmi? (tashqi ko'rinishi bo'yicha)
        # yaqinda (90 s) yuborilgan bo'lsa - yumshoqroq chegara (ID almashgan o'sha odam),
        # uzoqroq bo'lsa - qattiq chegara (bir xil formadagi boshqa ustozni adashtirmaslik uchun)
        recent = [(float(emb @ g), t) for g, t in gallery
                  if now - t < repeat_sec and float(emb @ g) >= (short_sim if now - t < short_sec else same_sim)]
        if recent:
            sim, t = max(recent)
            tr["sent_at"] = t
            stats["repeat"] += 1
            log(f"odam id{tid}: takroriy (o'xshashlik {sim:.2f}, {(now - t) / 60:.0f} daq oldin yuborilgan) - yuborilmadi")
            return
        verdicts = {}
        for attr in ATTRS:
            s = sum(c[attr][0] for c in tr["checks"]) / n
            reasons = [c[attr][1] for c in tr["checks"] if c[attr][1]]
            reason = Counter(reasons).most_common(1)[0][0] if reasons else ""
            ok = bool(s >= checker.threshold)
            verdicts[attr] = (ok, s, reason)
        tr["sent_at"] = now
        gallery.append((emb, now))
        stats["people"] += 1
        stats["forma_no"] += verdicts["forma"][0] is False
        txt = " | ".join(f"{NAMES[a][1]}: {'BOR' if ok else 'YOQ'} {s:.0%}{f' ({r})' if not ok and r else ''}"
                         for a, (ok, s, r) in verdicts.items())
        log(f"odam id{tid}: {txt}")
        d = out_dir / datetime.now().strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        tag = "_".join(f"{a}{'1' if ok else '0'}" for a, (ok, _, _) in verdicts.items())
        cv2.imwrite(str(d / f"{datetime.now():%H%M%S}_id{tid}_{tag}.jpg"), tr["best"])
        if send_mode == "all" or any(not ok for ok, _, _ in verdicts.values()):
            photo = tr["best"]
            if photo.shape[0] < 480:  # uzoqdagi odam rasmi telefonda mayda ko'rinmasin
                k = 480 / photo.shape[0]
                photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            bot.send_photo(photo, caption(cam["name"], verdicts, n))
            stats["sent"] += 1

    def new_track(box, now):
        # ID almashgan bo'lishi mumkin: shu joyda yaqinda yo'qolgan odamni davom ettiramiz
        for i, old in enumerate(lost):
            if now - old["last_seen"] < 30 and iou(box, old["box"]) > 0.3:
                lost.pop(i)
                old.update(box=box, last_seen=now)
                return old
        return {"checks": [], "embs": [], "far": [], "first_check": 0.0, "last_check": 0.0, "best": None, "best_q": 0.0,
                "done": False, "sent_at": 0.0, "box": box, "last_seen": now}

    try:
        while True:
            frame, ts = stream.read()
            if ts == last_ts:
                time.sleep(0.01)
                continue
            last_ts = ts
            frames += 1
            now = time.time()
            H, W = frame.shape[:2]
            res = model.track(frame, persist=True, classes=[0], conf=det["conf"], imgsz=det_size,
                              device=det_device, tracker="bytetrack.yaml", verbose=False, retina_masks=False)[0]
            vis = frame.copy() if args.show else None

            if res.boxes.id is not None:
                boxes = res.boxes.xyxy.int().tolist()
                ids = res.boxes.id.int().tolist()
                polys = list(res.masks.xy) if res.masks is not None else [None] * len(boxes)
                for i, (box, tid) in enumerate(zip(boxes, ids)):
                    x1, y1, x2, y2 = box
                    tr = tracks.get(tid) or tracks.setdefault(tid, new_track(box, now))
                    tr["box"], tr["last_seen"] = box, now
                    if tr["done"] and now - tr["sent_at"] >= repeat_sec:  # uzoq turgan odam - qayta tekshiramiz
                        tr.update(done=False, checks=[], embs=[], far=[], first_check=0.0, best=None, best_q=0.0)
                    bh = y2 - y1
                    others = [b for j, b in enumerate(boxes) if j != i]
                    occ = occlusion(box, others)
                    at_edge = x1 <= 4 or y1 <= 4 or x2 >= W - 4  # chetda - tanasi to'liq kirmagan
                    upright = bh >= min_aspect * (x2 - x1)  # tik turgan (yotgan/engashgan emas)
                    good = bh >= min_h and occ <= max_occ and not at_edge and upright
                    front = True
                    is_far = bh < near_h
                    if good and not tr["done"] and now - tr["last_check"] >= every:
                        tr["last_check"] = now
                        clean, mask, cut = isolate(frame, box, polys[i], [p for j, p in enumerate(polys) if j != i], pad)
                        if cut > 0.08:  # tanasining bir qismi boshqa odam ortida - bu kadr yaramaydi
                            front, why = False, "boshqa odam to'sib turibdi"
                        else:
                            front, why = facing_front(pose, clean, legs_cut=y2 >= H - 4)
                        tr["why"] = why
                    if good and front and not tr["done"] and tr["last_check"] == now:
                        v, emb = checker.check(clean, mask)
                        tr["checks"].append({a: (v[a].score, v[a].reason) for a in v})
                        tr["embs"].append(emb)
                        tr["far"].append(is_far)
                        tr["first_check"] = tr["first_check"] or now
                        if tr["far"].count(True) > 5:  # uzoq kadrlarning eng eskisini tashlaymiz
                            j = tr["far"].index(True)
                            for key in ("checks", "embs", "far"):
                                tr[key].pop(j)
                        tr["last_check"] = now
                        q = bh * min(1.0, sharpness(clean) / 150) * (1 - occ)  # eng yaxshi rasmni tanlaymiz
                        if q > tr["best_q"]:
                            tr["best_q"] = q
                            tr["best"] = natural_photo(frame, box, polys[i], [p for j, p in enumerate(polys) if j != i], pad)
                        near_n = tr["far"].count(False)
                        if near_n >= votes or (is_far and len(tr["checks"]) >= votes
                                               and now - tr["first_check"] >= far_wait):
                            finalize(tid, tr, now)
                    if vis is not None:
                        color = (0, 200, 0) if good and front else (0, 140, 255)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                        label = f"id{tid}" + (" OK" if tr["done"] else f" {len(tr['checks'])}/{votes}")
                        if is_far:
                            label += " uzoq"
                        if occ > max_occ:
                            label += " to'silgan"
                        elif not upright:
                            label += " egilgan"
                        elif not front:
                            label += " mos emas"
                        cv2.putText(vis, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # ko'rinmay qolganlar: tekshirilgan bo'lsa qaror chiqaramiz, keyin "yo'qolganlar"ga
            for tid in [t for t, tr in tracks.items() if now - tr["last_seen"] > 3]:
                tr = tracks.pop(tid)
                if not tr["done"] and (False in tr["far"] or len(tr["checks"]) >= 2):
                    finalize(tid, tr, now)
                lost.append(tr)
            lost[:] = [t for t in lost if now - t["last_seen"] < 30]
            gallery[:] = [g for g in gallery if now - g[1] < repeat_sec]

            if now - t_report >= args.report_sec:
                log(f"{'ulangan' if stream.connected else 'UZILGAN'} | AI {frames / (now - t_report):4.1f} kadr/s | "
                    f"kadrda: {len(res.boxes)} | yuborildi: {stats['people']} | takroriy: {stats['repeat']} | "
                    f"formasiz: {stats['forma_no']} | "
                    f"telegram: {bot.sent} ok, {bot.errors} xato")
                t_report, frames = now, 0

            if vis is not None:
                cv2.imshow(cam["name"], cv2.resize(vis, (1280, int(1280 * H / W))))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        cv2.destroyAllWindows()
        bot.send_text(f"⏹ Nazorat to'xtadi: <b>{cam['name']}</b>\n{status()}")
        time.sleep(2)
        bot.stop()
        log(f"Tugadi. {status()}".replace("\n", " | "))


if __name__ == "__main__":
    main()
