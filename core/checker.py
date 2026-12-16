"""Formani namuna rasmlar bilan solishtirib tekshiradi (o'rgatishsiz).

Qoida:
  * FORMA  = yoqali ko'ylak (oq yoki qora) + qora shim. Futbolka, xudi, sviter,
             boshqa rangdagi ko'ylak/kurtka - formasiz.

CLIP modeli odam rasmini:
  * reference/forma dagi namunalarga,
  * reference/formasiz dagi namunalarga,
  * va matnli tavsiflarga solishtiradi.
Forma uchun qo'shimcha: ko'ylak rangi piksellar bo'yicha tekshiriladi (oq/qora bo'lishi shart).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from core.config import ROOT
from core.vision import isolate, shirt_color_ok_fraction

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

# Har bir belgi uchun: tekshiriladigan qism (odam ramkasiga nisbatan y1..y2), matnli tavsiflar
ATTRS = {
    "forma": {
        "region": (0.0, 1.0),
        "pos_text": [
            "a person wearing a white long-sleeve collared button-up dress shirt and black trousers",
            "a person wearing a black collared button-up dress shirt and black trousers",
            "a teacher in a formal white shirt with a collar and dark pants",
        ],
        "neg_text": [
            "a person wearing a short-sleeve t-shirt",
            "a person wearing a plain t-shirt without a collar",
            "a person wearing a hoodie or a sweatshirt",
            "a person wearing a sweater or a knitted jumper",
            "a person wearing a colorful or checkered shirt",
            "a person in casual clothes and jeans",
        ],
    },
}


@dataclass
class Verdict:
    ok: bool
    score: float  # 0..1, threshold dan yuqori = bor
    detail: str
    reason: str = ""  # yo'q bo'lsa - nima uchun


def _read(path: Path):
    if path.suffix.lower() in {".heic", ".heif"}:  # iPhone rasmlari
        import pillow_heif
        from PIL import ImageOps

        pillow_heif.register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    data = np.fromfile(str(path), dtype=np.uint8)  # kirillcha yo'llar uchun ham ishlaydi
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def region_crop(img, region):
    h = img.shape[0]
    y1, y2 = int(h * region[0]), max(int(h * region[1]), int(h * region[0]) + 2)
    return img[y1:y2]


class Checker:
    def __init__(self, cfg: dict | None = None, seg_model: str = "yolo11n-seg.pt"):
        import open_clip

        cfg = cfg or {}
        self.ref_dir = ROOT / cfg.get("reference_dir", "reference")
        self.threshold = float(cfg.get("threshold", 0.5))
        self.color_min = float(cfg.get("shirt_color_min", 0.6))
        self.allow_navy = bool(cfg.get("allow_navy", False))  # to'q ko'k nimcha ham forma rangi (o'quvchilar)
        self.device = cfg.get("device", "cpu")
        self.seg_model = seg_model
        name = cfg.get("clip_model", "ViT-B-32")
        pretrained = cfg.get("clip_pretrained", "laion2b_s34b_b79k")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(name)
        self.text = {a: (self._embed_text(s["pos_text"]), self._embed_text(s["neg_text"])) for a, s in ATTRS.items()}
        self.refs = {}
        self.reload_references()

    # ---------- embeddinglar ----------
    @torch.no_grad()
    def _embed_text(self, texts):
        t = self.model.encode_text(self.tokenizer(texts).to(self.device))
        return torch.nn.functional.normalize(t, dim=-1)

    @torch.no_grad()
    def _embed_images(self, bgr_list):
        if not bgr_list:
            return None
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))) for b in bgr_list
        ]).to(self.device)
        return torch.nn.functional.normalize(self.model.encode_image(batch), dim=-1)

    # ---------- namunalar ----------
    def _clean_person(self, im):
        """Namuna rasmidagi eng katta odamni kameradagidek "toza" qilib ajratadi."""
        from ultralytics import YOLO

        if not hasattr(self, "_yolo"):
            self._yolo = YOLO(str(ROOT / self.seg_model))
        h, w = im.shape[:2]
        s = min(1.0, 1280 / max(h, w))
        small = cv2.resize(im, (int(w * s), int(h * s))) if s < 1 else im
        r = self._yolo(small, classes=[0], conf=0.3, verbose=False, retina_masks=True)[0]
        if not len(r.boxes):
            return None
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        polys = r.masks.xy if r.masks is not None else [None] * len(boxes)
        others = [p for j, p in enumerate(polys) if j != i and p is not None]
        clean, _, _ = isolate(small, boxes[i].tolist(), polys[i], others, pad=0.0)
        return clean

    def _load_folder(self, folder: Path, region):
        imgs = []
        if not folder.exists():
            return None, 0
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            im = _read(p)
            if im is None:
                print(f"[checker] o'qib bo'lmadi: {p}")
                continue
            person = self._clean_person(im)
            # odam topilmasa (masalan, faqat kiyimning yaqin rasmi) - butunligicha
            imgs.append(region_crop(person, region) if person is not None else im)
        return self._embed_images(imgs), len(imgs)

    def reload_references(self):
        self.counts = {}
        for attr, spec in ATTRS.items():
            pos, npos = self._load_folder(self.ref_dir / attr, spec["region"])
            neg, nneg = self._load_folder(self.ref_dir / f"{attr}siz", spec["region"])
            self.refs[attr] = (pos, neg)
            self.counts[attr] = (npos, nneg)
        return self.counts

    # ---------- tekshirish ----------
    @torch.no_grad()
    def check(self, person_bgr, mask=None):
        """person_bgr - "toza" odam rasmi (isolate() dan), mask - uning niqobi.
        ({belgi: Verdict}, identifikatsiya_vektori) qaytaradi."""
        crops = [region_crop(person_bgr, ATTRS[a]["region"]) for a in ATTRS]
        embs = self._embed_images(crops)
        out = {}
        for i, attr in enumerate(ATTRS):
            e = embs[i : i + 1]
            pos_t, neg_t = self.text[attr]
            logits = 100.0 * torch.cat([e @ pos_t.T, e @ neg_t.T], dim=1)
            text_score = float(logits.softmax(dim=1)[0, : pos_t.shape[0]].sum())

            pos_r, neg_r = self.refs[attr]
            top = lambda r: float((e @ r.T).topk(min(3, r.shape[0]), dim=1).values.mean())  # noqa: E731
            # namuna kam bo'lsa, unga kam ishonamiz: 10+ tadan bo'lsa to'liq vazn
            if pos_r is not None and neg_r is not None:
                sp, sn = top(pos_r), top(neg_r)
                w = 0.6 * min(1.0, min(pos_r.shape[0], neg_r.shape[0]) / 10)
                ref_score = 1 / (1 + np.exp(-(sp - sn) * 40))
                score = w * ref_score + (1 - w) * text_score
                detail = f"namuna {sp:.2f}/{sn:.2f} (vazn {w:.0%}), matn {text_score:.2f}"
            elif pos_r is not None:
                sp = top(pos_r)
                w = 0.4 * min(1.0, pos_r.shape[0] / 10)
                score = w * float(np.clip((sp - 0.60) / 0.25, 0, 1)) + (1 - w) * text_score
                detail = f"namuna {sp:.2f} (vazn {w:.0%}), matn {text_score:.2f}"
            else:
                score = text_score
                detail = f"matn {text_score:.2f}"

            reason = ""
            m = mask if mask is not None else np.full(person_bgr.shape[:2], 255, np.uint8)
            frac = shirt_color_ok_fraction(person_bgr, m, self.allow_navy)
            detail += f", oq/qora {frac:.0%}"
            if frac < self.color_min:
                score = min(score, 0.49 * frac / self.color_min)
                reason = "kiyim rangi oq/qora emas"
            elif score < self.threshold:
                reason = "futbolka/xudi yoki rasmiy ko'ylak emas"
            out[attr] = Verdict(score >= self.threshold, score, detail, reason)
        return out, embs[0].cpu().numpy()  # butun odam vektori - qayta yubormaslik uchun
