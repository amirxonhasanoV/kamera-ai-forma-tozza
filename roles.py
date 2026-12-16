"""SINOV REJIMI: sinfda kim o'qituvchi, kim o'quvchi ekanini aniqlab, faqat yozib boradi.
--telegram berilmasa botga hech narsa yuborilmaydi va forma tekshirilmaydi.

Belgilar (dars davomida yig'iladi, bitta kadrga ishonilmaydi):
  tik      - odam tik turgan (o'qituvchi) yoki o'tirgan (o'quvchi)
  teskari  - ko'pchilik bir tomonga qaraydi, bu odam esa teskari tomonga (o'qituvchi)
  zona     - o'qituvchi zonasida (doska / o'qituvchi stoli atrofi), config da berilgan bo'lsa
  yolg'iz  - yonida boshqa odam yo'q (o'qituvchi alohida o'tiradi)

    python roles.py --camera 7-sinf --show          # oynada ko'rsatish (q - chiqish)
    python roles.py --camera 7-sinf --minutes 45    # bir dars, keyin o'zi to'xtaydi

Natija: output/rollar/<kamera>/<sana_vaqt>/rollar.csv, kadr.jpg va odamlar/idN.jpg.
CSV dagi `togri_rol` ustunini qo'lda to'ldirsangiz, aniqlik foizini sanash mumkin.
Zonani belgilash: --show oynasida sichqoncha bilan burchaklarni bosing, terminalga
config ga yoziladigan qator chiqadi (o'ng tugma - tozalash).
"""
import argparse
import csv
import time
from datetime import datetime

import cv2
import numpy as np

from core.config import ROOT, get_camera, load_config, rtsp_url
from core.detector import load_detector, log
from core.stream import CameraStream
from core.vision import box_mask, iou, natural_photo, sharpness, white_uniform

FEATURES = ("tik", "teskari", "zona", "yolgiz")
ROLE_UZ = {"oqituvchi": "O'QITUVCHI", "oquvchi": "o'quvchi", "noaniq": "noaniq", "kuzatilmoqda": "..."}
COLORS = {"oqituvchi": (0, 0, 255), "oquvchi": (0, 200, 0), "noaniq": (0, 200, 255), "kuzatilmoqda": (160, 160, 160)}


def posture(xy, kc, box):
    """True - tik turgan, False - o'tirgan, None - aniqlab bo'lmadi."""
    x1, y1, x2, y2 = box
    if min(kc[5], kc[6]) >= 0.4 and min(kc[11], kc[12]) >= 0.3:
        sh, hip = (xy[5] + xy[6]) / 2, (xy[11] + xy[12]) / 2
        torso = float(np.linalg.norm(hip - sh)) + 1e-6
        knees = [xy[j][1] for j in (13, 14) if kc[j] >= 0.3]
        if knees:  # o'tirganda son gorizontal - tizza songa yaqin balandlikda ko'rinadi
            return bool(max(knees) - hip[1] >= 0.45 * torso)
    # oyoqlari parta ortida: ramka shakli bo'yicha (tik odam - uzun, o'tirgan - kalta)
    r = (y2 - y1) / max(1, x2 - x1)
    return True if r >= 2.2 else False if r <= 1.6 else None


def facing(xy, kc, box):
    """+1 - kameraga qaragan, -1 - orqasi bilan, None - yonboshlab yoki aniqlab bo'lmadi."""
    if min(kc[5], kc[6]) < 0.4:
        return None
    scale = 0.3 * (box[3] - box[1])
    if min(kc[11], kc[12]) >= 0.3:
        scale = float(np.linalg.norm((xy[11] + xy[12]) / 2 - (xy[5] + xy[6]) / 2)) + 1e-6
    width = float(xy[5][0] - xy[6][0])  # oldi bilan tursa chap yelka rasmda o'ngda (musbat)
    face = min(kc[0], kc[1], kc[2]) >= 0.5
    if width > 0.25 * scale and face:
        return 1
    if width < -0.25 * scale and kc[0] < 0.5:
        return -1
    return None


def parse_schedule(sched):
    """{"1-soat": "08:15-09:00", ...} -> [(nom, boshlanish_daqiqa, tugash_daqiqa), ...]"""
    out = []
    for name, span in (sched or {}).items():
        a, b = [int(t[:2]) * 60 + int(t[3:5]) for t in str(span).replace(" ", "").split("-")]
        out.append((str(name), a, b))
    return sorted(out, key=lambda x: x[1])


def current_lesson(lessons, skip_start, skip_end, when=None):
    """Hozir qaysi dars ketyapti (nomi) yoki None (tanaffus, dars boshi/oxiridagi tartibsiz daqiqalar)."""
    t = when or datetime.now()
    m = t.hour * 60 + t.minute + t.second / 60
    for name, a, b in lessons:
        if a + skip_start <= m < b - skip_end:
            return name
    return None


def score_role(p, w, sample_sec, min_obs, t_teacher, t_student, zone_sure=0.7):
    """(rol, ball, {belgi: ulush}) - yig'ilgan kuzatuvlar bo'yicha."""
    fr = {f: (p[f][0] / p[f][1] if p[f][1] >= max(3, 0.2 * p["n"]) else None) for f in FEATURES}
    if p["n"] * sample_sec < min_obs:
        return "kuzatilmoqda", 0.0, fr
    known = [(w[f], v) for f, v in fr.items() if v is not None and w.get(f, 0) > 0]
    if not known:
        return "noaniq", 0.0, fr
    s = sum(wt * v for wt, v in known) / sum(wt for wt, _ in known)
    # zonada faqat o'qituvchi turadi/o'tiradi: vaqtining ko'pini shu yerda o'tkazgan odam - o'qituvchi
    if w.get("zona", 0) > 0 and fr["zona"] is not None and fr["zona"] >= zone_sure:
        return "oqituvchi", max(s, t_teacher), fr
    return ("oqituvchi" if s >= t_teacher else "oquvchi" if s <= t_student else "noaniq"), s, fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--minutes", type=float, default=0, help="shuncha daqiqadan keyin to'xtash (0 - cheksiz)")
    ap.add_argument("--report-sec", type=float, default=30)
    ap.add_argument("--telegram", action="store_true",
                    help="botga yuborish: o'quvchida forma bor/yo'q")
    ap.add_argument("--dry-run", action="store_true",
                    help="--telegram bilan: hammasini tekshiradi va saqlaydi, lekin botga yubormaydi")
    ap.add_argument("--ignore-schedule", action="store_true", help="dars jadvaliga qaramay doim ishlash (sinash uchun)")
    ap.add_argument("--quiet", action="store_true", help="botga 'boshlandi/to'xtadi' xabarlarini yubormaslik (navbatda)")
    args = ap.parse_args()

    cfg = load_config()
    cam = get_camera(cfg, args.camera)
    mon, rc = cfg.get("monitor", {}), cfg.get("roles", {})
    det = {**cfg["detector"], **{k: mon[k] for k in ("imgsz", "conf", "device") if k in mon}}
    sample_sec = rc.get("sample_sec", 0.5)
    min_obs = rc.get("min_observe_sec", 60)
    t_teacher, t_student = rc.get("teacher_score", 0.6), rc.get("student_score", 0.4)
    min_h = rc.get("min_box_height", 60)
    zone_sure = rc.get("zone_teacher", 0.7)
    max_area = rc.get("max_box_area", 0.25)
    alone_k = rc.get("alone_distance", 2.0)
    # zona eng ishonchli belgi: kamera tepadan qaragani uchun "tik" va "teskari" tez-tez adashadi
    w = {"zona": 0.45, "tik": 0.25, "teskari": 0.20, "yolgiz": 0.10, **rc.get("weights", {})}
    # dars jadvali: rol faqat dars vaqtida yig'iladi, har bir dars alohida hisoblanadi (o'qituvchi almashadi)
    lessons = parse_schedule(cfg.get("schedules", {}).get(str(cam.get("schedule")))) if cam.get("schedule") else []
    if args.ignore_schedule:
        lessons = []
    skip_start, skip_end = rc.get("lesson_skip_start_min", 3), rc.get("lesson_skip_end_min", 1)
    zone = cam.get("teacher_zone")  # [[x, y], ...] kadrga nisbatan 0..1
    if not zone:
        w["zona"] = 0

    bot = seg = None
    cat = cfg.get("hisobot", {})                    # Telegram hisobot shakli: filial, toifalar
    send_mode = mon.get("send", "all")              # all | violations
    student_wait = rc.get("student_report_sec", 120)  # o'quvchi shuncha kuzatilgach tekshiriladi
    white_hi, white_lo = rc.get("white_yes", 0.60), rc.get("white_no", 0.25)  # orasi - shubhali, yuborilmaydi
    student_votes = rc.get("student_votes", 5)    # "forma yo'q" deyish uchun kamida shuncha toza kadr
    agree = rc.get("violation_agree", 0.8)        # ...va ularning shuncha qismi "oq emas" deb kelishishi kerak
    max_fronts = rc.get("max_fronts", 8)          # bir odamdan saqlanadigan eng ko'p kadr
    good_h, good_sharp = rc.get("photo_good_height", 300), rc.get("photo_good_sharpness", 60)
    if args.telegram:
        from ultralytics import YOLO

        from core.telegram import TelegramBot
        seg = YOLO(str(ROOT / mon.get("seg_model", "yolo11n-seg.pt")))
        bot = TelegramBot({} if args.dry_run else cfg.get("telegram", {})).start(poll=False)

    model, device, size = load_detector(mon.get("pose_model", "yolo11n-pose.pt"), det, task="pose")
    stream = CameraStream(rtsp_url(cam), cam["name"]).start()
    if not stream.wait_first_frame(20):
        raise SystemExit("Kameradan kadr kelmadi. Avval test_camera.py ni ishlating.")
    out = ROOT / "output" / "rollar" / cam["name"] / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    (out / "odamlar").mkdir(parents=True, exist_ok=True)
    log(f"Sinf nazorati boshlandi ({cam['name']}), zona: {'bor' if zone else 'berilmagan'}. "
        f"{'Botga yuboriladi (' + send_mode + ')' if bot else 'Botga hech narsa yuborilmaydi'}. "
        f"To'xtatish: Ctrl+C (yoki oynada q).")
    if bot and not args.quiet:
        bot.send_text(f"▶️ Sinf nazorati boshlandi: <b>{cam['name']}</b>")
    log(f"natijalar: {out}")
    if lessons:
        log("dars jadvali (" + str(cam["schedule"]) + "): " + ", ".join(
            f"{n} {a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for n, a, b in lessons))
    else:
        log("dars jadvali berilmagan - rol doim yig'iladi (tanaffusda ham)")

    clicks = []
    if args.show:
        def on_mouse(event, x, y, flags, wh):
            if event == cv2.EVENT_RBUTTONDOWN:
                clicks.clear()
            elif event == cv2.EVENT_LBUTTONDOWN:
                clicks.append([round(x / wh[0], 3), round(y / wh[1], 3)])
                if len(clicks) >= 3:
                    print(f"    teacher_zone: {clicks}", flush=True)
        cv2.namedWindow(cam["name"])

    tracks: dict[int, dict] = {}   # tracker ID -> odam
    lost: list[dict] = []          # yaqinda ko'rinmay qolganlar (ID almashsa davom ettiramiz)
    people: list[dict] = []
    t0 = t_report = time.time()
    frames, last_ts, last_sample, vis_last, last_send = 0, 0.0, 0.0, None, 0.0
    cur ={"lesson": ""}  # "" - jadval yo'q (doim yig'iladi), None - tanaffus, aks holda dars nomi

    def new_person(box, now):
        for i, old in enumerate(lost):
            if now - old["last_seen"] < 30 and iou(box, old["box"]) > 0.3:
                return lost.pop(i)
        p = {"pid": len(people) + 1, "n": 0, "box": box, "last_seen": now, "first_seen": now,
             "crop": None, "crop_h": 0, "saved_h": 0, "fronts": [], "reported": False,
             **{f: [0, 0] for f in FEATURES}}
        people.append(p)
        return p

    # ---------- Telegram: o'quvchi formasi (oq kiyim) ----------
    sent_seats: list = []      # shu darsda yuborilgan o'quvchilar joyi (qayta yubormaslik uchun)
    stats = {"oquvchi": 0, "formasiz": 0, "takroriy": 0}
    sent_dir = ROOT / "output" / "natijalar" / cam["name"]

    def separate(crop, own):
        """Kesmadagi shu odamni (own - uning ramkasi) boshqalardan ajratadi: (niqob, botga yuboriladigan rasm)."""
        r = seg(crop, classes=[0], conf=0.3, verbose=False, retina_masks=True)[0]
        if not len(r.boxes) or r.masks is None:
            return None, crop
        bx = r.boxes.xyxy.cpu().numpy().astype(int).tolist()
        k = int(np.argmax([iou(own, b) for b in bx]))
        if iou(own, bx[k]) < 0.3:
            return None, crop
        polys = list(r.masks.xy)
        others = [q for j, q in enumerate(polys) if j != k]
        mask = box_mask(crop.shape[:2], polys[k], 0, 0)
        for q in others:
            mask[box_mask(crop.shape[:2], q, 0, 0) > 0] = 0
        return mask, natural_photo(crop, [0, 0, crop.shape[1], crop.shape[0]], polys[k], others, pad=0.0)

    def enhance(photo):
        """Telefonda aniqroq ko'rinsin: kichik rasm kattalashtiriladi va biroz tiniqlashtiriladi."""
        if photo.shape[0] < 640:
            k = 640 / photo.shape[0]
            photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(photo, (0, 0), 1.5)
        return cv2.addWeighted(photo, 1.5, blur, -0.5, 0)

    def pick_photos(frames):
        """Eng aniq kadr (katta va tiniq). U yaxshi chiqmagan bo'lsa - boshqa paytdagi ikkinchi kadr ham qo'shiladi."""
        def quality(f):
            if "sharp" not in f:
                f["sharp"] = sharpness(f["crop"])
            return f["h"] * min(1.0, f["sharp"] / (2 * good_sharp))
        ranked = sorted(frames, key=quality, reverse=True)
        best = ranked[0]
        if best["h"] >= good_h and best["sharp"] >= good_sharp:
            return [best]
        other = [f for f in ranked[1:] if abs(f["t"] - best["t"]) >= 3]
        return [best] + other[:1]

    def arrow_frame(src):
        """Butun sinf kadri, qoidabuzar odamga qizil strelka bilan ko'rsatilgan (hisobot uchun)."""
        img = cv2.imdecode(src["full"], cv2.IMREAD_COLOR)
        x1, y1, x2, y2 = src["abs"]
        Hh, Ww = img.shape[:2]
        L = int(np.clip(0.6 * (y2 - y1), 60, 0.15 * Ww))
        tip = (x2, y1 + int(0.25 * (y2 - y1)))   # o'ng yelka / bosh yonida
        side = 1 if x2 + L < Ww - 5 else -1      # o'ngda joy bo'lmasa chapdan ko'rsatamiz
        if side < 0:
            tip = (x1, tip[1])
        tail = (tip[0] + side * L, max(5, tip[1] - L))
        th = max(4, Hh // 150)
        cv2.arrowedLine(img, tail, tip, (0, 0, 255), th, cv2.LINE_AA, tipLength=0.35)
        return img

    def violation_text(kind):
        c = cat.get(kind, {})
        return (f"{cat.get('tag', '#Maktab')}\n\n"
                f"SANA: {datetime.now():%d.%m.%Y}\n"
                f"FILIAL: {cat.get('filial', '')}\n"
                f"VAQT: {datetime.now():%H:%M}\n"
                f"TOIFA: {c.get('toifa', '')}\n\n"
                f"IZOH: {c.get('izoh', '')}")

    def deliver(p, role_uz, icon, title, ok, note, photos, n, srcs=None):
        if not ok and srcs and "full" in srcs[0]:
            # qoidabuzarlik: maktab hisoboti shaklida, butun sinf kadri + strelka
            kind = "oquvchi_formasiz"
            img = arrow_frame(srcs[0])
            d = sent_dir / datetime.now().strftime("%Y-%m-%d")
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{datetime.now():%H%M%S}_id{p['pid']}_{kind}.jpg"), img)
            for j, ph in enumerate(photos):
                cv2.imwrite(str(d / f"{datetime.now():%H%M%S}_id{p['pid']}_{kind}_yaqin{j + 1}.jpg"), ph)
            log(f"id{p['pid']} {role_uz}: {title} YOQ ({note}, {n} kadr) -> {cat.get(kind, {}).get('toifa', kind)}")
            bot.send_photo(img, violation_text(kind))
            return
        text = (f"📷 <b>{cam['name']}</b>" + (f" | {cur['lesson']}" if cur["lesson"] else "")
                + f" | {datetime.now():%Y-%m-%d %H:%M:%S}\n{role_uz}\n{icon} {title}: {'✅ bor' if ok else '❌ yo‘q'}"
                + (f"\n      ↳ {note}" if note else "") + f"\n<i>{n} ta kadr bo'yicha tekshirildi</i>")
        d = sent_dir / datetime.now().strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        tag = "oquvchi_forma"
        for j, ph in enumerate(photos):
            cv2.imwrite(str(d / f"{datetime.now():%H%M%S}_id{p['pid']}_{tag}{'1' if ok else '0'}"
                                f"{'' if j == 0 else '_' + str(j + 1)}.jpg"), ph)
        log(f"id{p['pid']} {role_uz}: {title} {'BOR' if ok else 'YOQ'} ({note}, {n} kadr, {len(photos)} rasm)")
        if not ok or send_mode == "all":
            photos = [enhance(ph) for ph in photos]
            if len(photos) > 1:
                bot.send_photos(photos, text)
            else:
                bot.send_photo(photos[0], text)

    def report(p, role, now):
        """Roli aniqlangan odamni tekshiradi; hukm ishonchli bo'lsagina botga yuboradi. True - og'ir hisob bajarildi."""
        if role == "oquvchi":
            tik = p["tik"][0] / p["tik"][1] if p["tik"][1] else 0
            if p["n"] * sample_sec < student_wait or tik > 0.5 or len(p["fronts"]) < 3:
                return False  # hali kam kuzatilgan, tik turgan (o'qituvchi bo'lishi mumkin) yoki kadr yetarli emas
            if any(iou(p["box"], b) > 0.35 for b in sent_seats):  # shu joydagi o'quvchi allaqachon yuborilgan
                p["reported"] = True
                stats["takroriy"] += 1
                return False
            worked = False
            for f in p["fronts"]:
                if "res" not in f:  # har bir kadr bir marta hisoblanadi
                    mask, f["photo"] = separate(f["crop"], f["own"])
                    f["res"] = white_uniform(f["crop"], mask, f["xy"], f["kc"]) if mask is not None else None
                    worked = True
            good = [f for f in p["fronts"] if f["res"] is not None]
            if len(good) < 3:
                return worked
            scores = [f["res"]["score"] for f in good]
            score = float(np.median(scores))
            hij = [f["res"]["hijab"] for f in good]
            n_col, n = hij.count("rangli"), len(good)
            if score >= white_hi and n_col <= n / 2:
                ok, note = True, f"ustki kiyimi oq ({score:.0%})" + (", hijobi oq" if hij.count("oq") > n / 2 else "")
            elif n < student_votes:
                return worked  # "forma yo'q" deyish uchun ko'proq kadr kerak - kutamiz
            elif n_col >= agree * n:
                ok, note = False, f"hijobi oq emas ({n_col}/{n} kadrda)"
            elif (k := sum(sc <= white_lo for sc in scores)) >= agree * n:
                ok, note = False, f"ustki kiyimi oq emas (oq qismi {score:.0%}, {k}/{n} kadrda)"
            else:
                return worked  # kadrlar kelishmayapti yoki shubhali - yubormaymiz, yangi kadrlar kutamiz
            p["reported"] = True
            sent_seats.append(p["box"])
            stats["oquvchi"] += 1
            stats["formasiz"] += not ok
            best = pick_photos(good)
            deliver(p, "🎓 O‘quvchi", "👔", "Forma", ok, note, [f["photo"] for f in best], n, best)
            return True
        return False

    def rated():
        rows = []
        for p in people:
            if p["n"] * sample_sec >= 10:  # bir zumda o'tib ketganlar hisobga olinmaydi
                rows.append((p, *score_role(p, w, sample_sec, min_obs, t_teacher, t_student, zone_sure)))
        return rows

    def write_report():
        rows = rated()
        if cur["lesson"] is None:  # tanaffus - yoziladigan narsa yo'q
            return rows
        tag = f"{cur['lesson']}_" if cur["lesson"] else ""
        with open(out / f"{tag}rollar.csv", "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f, delimiter=";")
            wr.writerow(["id", "rol", "ball", "kuzatildi_sek", "tik_%", "teskari_%", "zona_%", "yolgiz_%",
                         "birinchi", "oxirgi", "rasm", "togri_rol"])
            for p, role, s, fr in rows:
                if p["crop"] is not None and p["crop_h"] != p["saved_h"]:
                    cv2.imwrite(str(out / "odamlar" / f"{tag}id{p['pid']}.jpg"), p["crop"])
                    p["saved_h"] = p["crop_h"]
                pct = ["" if fr[k] is None else f"{fr[k] * 100:.0f}" for k in FEATURES]
                wr.writerow([p["pid"], role, f"{s:.2f}", f"{p['n'] * sample_sec:.0f}", *pct,
                             f"{datetime.fromtimestamp(p['first_seen']):%H:%M:%S}",
                             f"{datetime.fromtimestamp(p['last_seen']):%H:%M:%S}", f"odamlar/{tag}id{p['pid']}.jpg", ""])
        if vis_last is not None:
            cv2.imwrite(str(out / f"{tag}kadr.jpg"), vis_last)
        return rows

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
            res = model.track(frame, persist=True, conf=det["conf"], imgsz=size, device=device,
                              tracker="bytetrack.yaml", verbose=False)[0]
            if lessons:
                lesson = current_lesson(lessons, skip_start, skip_end)
                if lesson != cur["lesson"]:
                    if cur["lesson"]:  # dars tugadi: natijani yozamiz va keyingi dars uchun noldan boshlaymiz
                        rows = write_report()
                        n_t = sum(r[1] == "oqituvchi" for r in rows)
                        log(f"{cur['lesson']} tugadi: {len(rows)} ta yozuv, o'qituvchi: {n_t}")
                    people.clear()
                    tracks.clear()
                    lost.clear()
                    sent_seats.clear()
                    cur["lesson"] = lesson
                    log(f"{lesson} boshlandi" if lesson else "tanaffus - rol yig'ilmaydi")
            active = cur["lesson"] is not None
            sample = active and now - last_sample >= sample_sec
            if sample:
                last_sample = now
            vis = frame.copy()
            if lessons:
                cv2.putText(vis, cur["lesson"] or "TANAFFUS (rol berilmaydi)", (20, H - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255) if active else (160, 160, 160), 3)
            zone_px = None
            if zone:
                zone_px = (np.array(zone, np.float32) * [W, H]).astype(np.int32)
                cv2.polylines(vis, [zone_px], True, (255, 0, 255), 2)

            if res.boxes.id is not None and res.keypoints is not None and res.keypoints.conf is not None:
                boxes = res.boxes.xyxy.int().tolist()
                ids = res.boxes.id.int().tolist()
                kxy, kcf = res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()
                # juda kichik (uzoq) va juda katta (odam emas: parda, eshik) ramkalar tashlanadi
                keep = [i for i, b in enumerate(boxes) if b[3] - b[1] >= min_h
                        and (b[2] - b[0]) * (b[3] - b[1]) <= max_area * W * H]
                face = {i: facing(kxy[i], kcf[i], boxes[i]) for i in keep}
                dirs = [d for d in face.values() if d]
                # ko'pchilik qaysi tomonga qarayapti (kamida 3 kishi va 60% bir tomonga)
                major = 0
                if len(dirs) >= 3 and abs(sum(dirs)) >= 0.2 * len(dirs):
                    major = 1 if sum(dirs) > 0 else -1
                centers = {i: ((boxes[i][0] + boxes[i][2]) / 2, (boxes[i][1] + boxes[i][3]) / 2) for i in keep}
                for i in keep:
                    box, tid = boxes[i], ids[i]
                    x1, y1, x2, y2 = box
                    p = tracks.get(tid)
                    if p is None:
                        p = tracks[tid] = new_person(box, now)
                    p["box"], p["last_seen"] = box, now
                    if sample:
                        p["n"] += 1
                        st = posture(kxy[i], kcf[i], box)
                        if st is not None:
                            p["tik"][0] += st
                            p["tik"][1] += 1
                        if major and face[i]:
                            p["teskari"][0] += face[i] != major
                            p["teskari"][1] += 1
                        if zone_px is not None:
                            p["zona"][0] += cv2.pointPolygonTest(zone_px, ((x1 + x2) / 2, float(y2)), False) >= 0
                            p["zona"][1] += 1
                        if len(keep) >= 3:
                            cx, cy = centers[i]
                            near = min(np.hypot(cx - ox, cy - oy) for j, (ox, oy) in centers.items() if j != i)
                            p["yolgiz"][0] += near > alone_k * (x2 - x1)
                            p["yolgiz"][1] += 1
                        if (y2 - y1) > p["crop_h"] * 1.1:
                            p["crop_h"] = y2 - y1
                            p["crop"] = frame[max(0, y1 - 10):min(H, y2 + 10), max(0, x1 - 10):min(W, x2 + 10)].copy()
                        # forma tekshiruvi uchun: old tomondan olingan eng katta 3 ta kadr (5 s oraliq bilan)
                        if bot and not p["reported"]:
                            def snap():
                                px, py = int((x2 - x1) * 0.12), int((y2 - y1) * 0.12)
                                ox, oy = max(0, x1 - px), max(0, y1 - py)
                                # butun kadr ham (siqilgan holda) - hisobotga strelka bilan yuboriladi
                                full = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
                                return {"h": y2 - y1, "t": now, "full": full, "abs": [x1, y1, x2, y2],
                                        "crop": frame[oy:min(H, y2 + py), ox:min(W, x2 + px)].copy(),
                                        "own": [x1 - ox, y1 - oy, x2 - ox, y2 - oy],
                                        "xy": kxy[i] - [ox, oy], "kc": kcf[i].tolist()}
                            # forma tekshiruvi: old tomondan, 5 s oraliq bilan, oxirgi 5 ta kadr
                            if face[i] == 1 and (not p["fronts"] or now - p["fronts"][-1]["t"] >= 4):
                                p["fronts"].append(snap())
                                if len(p["fronts"]) > max_fronts:
                                    p["fronts"].pop(0)
                    role, s, _ = score_role(p, w, sample_sec, min_obs, t_teacher, t_student, zone_sure)
                    if bot and active and not p["reported"] and now - last_send >= 1.5 and report(p, role, now):
                        last_send = time.time()  # tekshiruv og'ir: kuzatuv uzilmasligi uchun birin-ketin emas
                    cv2.rectangle(vis, (x1, y1), (x2, y2), COLORS[role], 2)
                    label = f"id{p['pid']} {ROLE_UZ[role]}" + (f" {s:.2f}" if role != "kuzatilmoqda" else "")
                    cv2.putText(vis, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[role], 2)
            vis_last = vis

            for tid in [t for t, p in tracks.items() if now - p["last_seen"] > 3]:
                lost.append(tracks.pop(tid))
            lost[:] = [p for p in lost if now - p["last_seen"] < 30]

            if now - t_report >= args.report_sec:
                c = {r: 0 for r in ROLE_UZ}
                for _, role, _, _ in write_report():
                    c[role] += 1
                log(f"{cur['lesson'] or ('tanaffus' if lessons else 'jadvalsiz')} | "
                    f"{'ulangan' if stream.connected else 'UZILGAN'} | AI {frames / (now - t_report):4.1f} kadr/s | "
                    f"kadrda: {len(res.boxes)} | o'qituvchi: {c['oqituvchi']} | o'quvchi: {c['oquvchi']} | "
                    f"noaniq: {c['noaniq']} | kuzatilmoqda: {c['kuzatilmoqda']}"
                    + (f" | botga: o'quvchi {stats['oquvchi']} (formasiz {stats['formasiz']}), "
                       f"takroriy {stats['takroriy']}, "
                       f"telegram {bot.sent} ok / {bot.errors} xato" if bot else ""))
                t_report, frames = now, 0

            if args.show:
                wh = (1280, int(1280 * H / W))
                cv2.setMouseCallback(cam["name"], on_mouse, wh)
                cv2.imshow(cam["name"], cv2.resize(vis, wh))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.minutes and now - t0 >= args.minutes * 60:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        cv2.destroyAllWindows()
        rows = write_report()
        log(f"Tugadi. {len(rows)} ta odam yozildi: {out}")
        if bot and not args.quiet:
            bot.send_text(f"⏹ Sinf nazorati to'xtadi: <b>{cam['name']}</b>\n🎓 o'quvchilar: {stats['oquvchi']} "
                          f"(formasiz {stats['formasiz']})")
            time.sleep(2)
            bot.stop()
        for p, role, s, fr in sorted(rows, key=lambda r: -r[2]):
            pct = " ".join(f"{k}={'-' if fr[k] is None else f'{fr[k]:.0%}'}" for k in FEATURES)
            log(f"  id{p['pid']}: {ROLE_UZ[role]} ball={s:.2f} | {p['n'] * sample_sec:.0f} s | {pct}")


if __name__ == "__main__":
    main()
