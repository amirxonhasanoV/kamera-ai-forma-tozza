"""Odamni kadrdan "toza" ajratib olish: segmentatsiya niqobi bo'yicha faqat shu odam qoladi,
fon va boshqa odamlar kulrang bilan yopiladi. Kadr sifatini baholash ham shu yerda."""
from __future__ import annotations

import cv2
import numpy as np

BG = (200, 200, 200)  # odamdan tashqari joy rangi


def box_mask(shape_hw, poly, x0, y0):
    """Kadrdagi poligonni (x0, y0) dan boshlanadigan kesma uchun niqobga aylantiradi."""
    m = np.zeros(shape_hw, np.uint8)
    if poly is not None and len(poly) >= 3:
        pts = (np.asarray(poly) - [x0, y0]).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def isolate(frame, box, poly, others=(), pad=0.08):
    """(toza_rasm, niqob, to'silgan_ulush) qaytaradi. toza_rasm - faqat shu odam, qolgani kulrang.
    others - boshqa odamlarning poligonlari: ular ustiga tushgan joylar ham yopiladi."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)
    crop = frame[cy1:cy2, cx1:cx2]
    hw = crop.shape[:2]
    if poly is None:
        return crop.copy(), np.full(hw, 255, np.uint8), 0.0
    m = box_mask(hw, poly, cx1, cy1)
    k = max(3, int((y2 - y1) * 0.015)) | 1  # niqobni biroz kengaytiramiz (qo'l chetlari)
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    own = int((m > 0).sum()) or 1
    for op in others:  # boshqa odamlar (ular oldinda turgan bo'lsa) - yopamiz
        om = box_mask(hw, op, cx1, cy1)
        m[om > 0] = 0
    cut = 1 - (m > 0).sum() / own  # tanasining qancha qismi boshqa odam ortida qoldi
    alpha = cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0).astype(np.float32)[..., None] / 255
    bg = np.empty_like(crop)
    bg[:] = BG
    clean = (crop * alpha + bg * (1 - alpha)).astype(np.uint8)
    return clean, m, float(cut)


def occlusion(box, other_boxes):
    """Boshqa odamlar ramkasi bu odam ramkasining necha qismini qoplaydi (0..1)."""
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    cover = 0
    for ox1, oy1, ox2, oy2 in other_boxes:
        iw, ih = min(x2, ox2) - max(x1, ox1), min(y2, oy2) - max(y1, oy1)
        if iw > 0 and ih > 0:
            cover += iw * ih
    return min(1.0, cover / area)


def sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def shirt_color_ok_fraction(img, mask, allow_navy=False):
    """Ko'krak qismidagi piksellarning qanchasi oq/qora/kulrang (rangsiz). 0..1.
    Oq va qora ko'ylakda ~0.8+, ko'k/qizil/katak ko'ylakda past bo'ladi.
    allow_navy - to'q ko'k (o'quvchilar nimchasi) ham forma rangi hisoblanadi."""
    h, w = img.shape[:2]
    ys, ye, xs, xe = int(h * 0.22), int(h * 0.50), int(w * 0.25), int(w * 0.75)
    reg, m = img[ys:ye, xs:xe], mask[ys:ye, xs:xe] > 0
    if m.sum() < 50:
        return 1.0  # baholab bo'lmaydi - rang bo'yicha jazolamaymiz
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0][m].astype(int), hsv[..., 1][m].astype(int), hsv[..., 2][m].astype(int)
    achromatic = (s < 60) | (v < 55)
    if allow_navy:
        achromatic |= (h >= 95) & (h <= 135) & (v < 130)
    return float(achromatic.mean())


def white_uniform(img, mask, xy, kc, white_ratio=0.65, sat_max=50):
    """O'quvchi formasi: ustki kiyim (ko'ylak yoki jemper) oq, hijob bo'lsa u ham oq.
    img - odam kesmasi, mask - shu odamning niqobi (yoki None), xy/kc - kesma koordinatasidagi tana nuqtalari.
    {"score": ustki kiyimning oq ulushi 0..1, "hijab": "oq" | "rangli" | None, "detail": matn} yoki None
    (yelka ko'rinmasa yoki kiyim maydoni juda kichik bo'lsa - baholab bo'lmaydi).
    Oq = rangsiz (S past) va kadrdagi eng yorug' joylarga yaqin yorug'likda; kulrang va och ko'k oq emas.
    Oq ko'ylak ustidan to'q nimcha kiygan bo'lsa, yenglar bo'yicha baholanadi."""
    if min(kc[5], kc[6]) < 0.4:
        return None
    H, W = img.shape[:2]
    sw = float(np.hypot(*(xy[5] - xy[6])))
    if sw < 30:  # juda kichik (uzoqdagi) odamda rangni ishonchli o'lchab bo'lmaydi
        return None
    m = (mask > 0) if mask is not None else np.ones((H, W), bool)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    ref = float(np.percentile(v, 95))  # kadrdagi eng yorug' joylar (qog'oz, devor)
    white = (s <= sat_max) & (v >= white_ratio * ref)
    dark = v < 0.38 * ref
    skin = ((h <= 22) | (h >= 165)) & (s >= 35) & (s <= 175) & (v >= 70)
    th = max(3, int(0.30 * sw))

    arms = np.zeros((H, W), np.uint8)
    for a, b in ((5, 7), (6, 8)):
        if kc[b] >= 0.35:
            cv2.line(arms, tuple(int(t) for t in xy[a]), tuple(int(t) for t in xy[b]), 255, th)
    torso = np.zeros((H, W), np.uint8)
    if min(kc[11], kc[12]) >= 0.3:
        low_l, low_r = xy[11], xy[12]
    else:  # sonlar parta ortida: yelkadan pastga bir yelka eni
        low_l, low_r = xy[5] + [0, sw], xy[6] + [0, sw]
    top_l, top_r = xy[5] + (low_l - xy[5]) * 0.12, xy[6] + (low_r - xy[6]) * 0.12  # bo'yin/hijob chetini tashlaymiz
    cv2.fillPoly(torso, [np.array([top_l, top_r, low_r, low_l], np.int32)], 255)
    arm_px = (arms > 0) & m & ~skin
    torso_px = (torso > 0) & m & ~skin
    both = arm_px | torso_px
    if both.sum() < 150:
        return None
    arm_w = float(white[arm_px].mean()) if arm_px.sum() >= 60 else None
    torso_w, torso_d = float(white[torso_px].mean()), float(dark[torso_px].mean())
    if arm_w is not None and torso_w + torso_d >= 0.6:  # oq ko'ylak yoki oq ko'ylak + to'q nimcha
        score = arm_w if torso_d > torso_w else (arm_w + torso_w) / 2
    else:
        score = float(white[both].mean())

    hijab = None
    head = [xy[j] for j in range(5) if kc[j] >= 0.3]
    if head:
        cx, cy = np.mean(head, axis=0)
        hm = np.zeros((H, W), np.uint8)
        cv2.circle(hm, (int(cx), int(cy - 0.15 * sw)), int(0.55 * sw), 255, -1)
        hp = (hm > 0) & m & ~skin
        if hp.sum() >= 60:
            hw, hd = float(white[hp].mean()), float(dark[hp].mean())
            if hw >= 0.5:
                hijab = "oq"
            elif 1 - hw - hd >= 0.6:  # oq ham, soch (qora) ham emas - rangli hijob/ro'mol
                hijab = "rangli"
    detail = (f"yeng {'-' if arm_w is None else f'{arm_w:.0%}'}, tana oq {torso_w:.0%} to'q {torso_d:.0%}, "
              f"hijob {hijab or 'yoq'}")
    return {"score": score, "hijab": hijab, "detail": detail}


def pose_ok(xy, kc, legs_cut=False):
    """17 ta COCO nuqta bo'yicha: odam tik turib, ko'kragi bilan kameraga qaraganmi. (ha/yo'q, sabab)
    legs_cut - oyoqlari kadrning pastidan chiqib ketgan (juda yaqin odam), tizza talab qilinmaydi."""
    # 0 burun, 1-2 ko'zlar, 5-6 yelkalar, 11-12 sonlar, 13-14 tizzalar (toq = odamning chap tomoni)
    if min(kc[0], kc[1], kc[2]) < 0.5:
        return False, "yuzi ko'rinmaydi"
    if min(kc[5], kc[6]) < 0.6:
        return False, "yelkalari ko'rinmaydi"
    if min(kc[11], kc[12]) < 0.3:
        return False, "tanasi to'liq ko'rinmaydi"
    sh, hip = (xy[5] + xy[6]) / 2, (xy[11] + xy[12]) / 2
    torso = float(np.linalg.norm(hip - sh)) + 1e-6
    width = float(xy[5][0] - xy[6][0])  # oldi bilan tursa chap yelka rasmda o'ngda bo'ladi (musbat)
    if width < 0.4 * torso:
        return False, "yonboshlab yoki orqasi bilan"
    if hip[1] <= sh[1] or abs(hip[0] - sh[0]) > 0.35 * torso:
        return False, "engashgan"
    if sh[1] - xy[0][1] < 0.15 * torso or not xy[6][0] - 0.1 * width <= xy[0][0] <= xy[5][0] + 0.1 * width:
        return False, "boshi egilgan yoki burilgan"
    knees = [xy[j][1] for j in (13, 14) if kc[j] >= 0.3]
    if not knees:
        return (True, "") if legs_cut else (False, "oyoqlari ko'rinmaydi (o'tirgan yoki to'silgan)")
    if not legs_cut and max(knees) - hip[1] < 0.45 * torso:
        return False, "o'tirgan"
    return True, ""


def facing_front(pose_model, img, legs_cut=False):
    """Odam rasmi (isolate() dan) tekshirishga yaroqlimi: tik turgan, ko'kragi kameraga qaragan."""
    r = pose_model(img, imgsz=384, verbose=False)[0]
    if not len(r.boxes) or r.keypoints is None or r.keypoints.conf is None:
        return False, "odam topilmadi"
    i = int(r.boxes.conf.argmax())
    return pose_ok(r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].tolist(), legs_cut)


def natural_photo(frame, box, poly, others=(), pad=0.08):
    """Botga yuboriladigan rasm: asl fon, tahrirsiz. Faqat boshqa odamlar mozaika bilan yopiladi."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)
    out = frame[cy1:cy2, cx1:cx2].copy()
    h, w = out.shape[:2]
    om = np.zeros((h, w), np.uint8)
    for op in others:
        om |= box_mask((h, w), op, cx1, cy1)
    om[box_mask((h, w), poly, cx1, cy1) > 0] = 0
    if om.any():
        c = max(8, h // 25)
        mosaic = cv2.resize(out, (max(1, w // c), max(1, h // c)), interpolation=cv2.INTER_AREA)
        mosaic = cv2.resize(mosaic, (w, h), interpolation=cv2.INTER_NEAREST)
        out[om > 0] = mosaic[om > 0]
    return out
