# Forma nazorati (Hikvision + AI)

Kamera: Hikvision **DS-2CD1023G0-IUF**, 2 MP (1920x1080), 2.8 mm keng linza.

## O'rnatish (bir marta)

```powershell
python -m venv venv
.\venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\pip install -r requirements.txt
copy config.example.yaml config.yaml   # keyin IP va parolni yozing
```

## Kamerani tayyorlash

1. **Quvvat:** PoE switch yoki 12V adapter.
2. **IP topish:** Hikvision **SADP** dasturini o'rnating. Kamera zavod IP si `192.168.1.64`.
   Kamera IP sini SADP orqali kompyuteringiz tarmog'idagi bo'sh manzilga o'zgartiring.
3. **Brauzerda** kamera IP sini oching: Configuration -> Video/Audio:
   - Main stream: **H.264**, 1920x1080, 15 fps, bitrate 4096 Kbps
4. **Joylashuv:** odamlar kameradan **1.5–3 m** masofadan o'tadigan joy (eshik, yo'lak).
   Kamera ko'krak sohasiga qarasin, 2–2.5 m balandlikda, orqadan yorug'lik (deraza) tushmasin.

## Ishga tushirish

```powershell
.\venv\Scripts\python test_camera.py --show   # 1-qadam: ulanishni tekshirish
.\venv\Scripts\python collect.py --show       # 2-qadam: o'rgatish uchun rasm yig'ish
```

`collect.py` har bir odamni kuzatadi va uning rasmini `dataset/raw/<kamera>/<sana>/` ga saqlaydi.
Yashil ramka: odam yetarlicha yaqin, rasmi saqlanadi. To'q sariq ramka: odam uzoqda, saqlanmaydi.

## Forma nazorati + Telegram bot

1. Telegramda **@BotFather** -> `/newbot` -> tokenni `config.yaml` ga yozing:
   ```yaml
   telegram:
     token: "123456:ABC..."
   ```
2. `monitor.py` ishlab turganda botga `/start` yozing: terminalda chat raqamingiz chiqadi. Uni
   `config.yaml` -> `telegram.chat_id` ga yozib, qayta ishga tushiring. Rasmlar **faqat** shu
   ro'yxatdagi chatlarga boradi, notanish odamlarga bot javob bermaydi.
3. Namuna rasmlarni `reference/` ga tashlang (qarang: `reference/README.md`).
4. Ishga tushiring:
   ```powershell
   .\venv\Scripts\python monitor.py --show
   ```

**Qoida:** forma = yoqali ko'ylak (oq yoki qora) + qora shim; futbolka, xudi, sviter,
boshqa rangdagi kiyim - formasiz.

**Qanday ishlaydi:**
- Kadrga yangi kirgan odam darhol (~1 soniyada) 3 ta toza kadr bo'yicha tekshiriladi.
- Faqat **old tomoni bilan, tik turgan, boshqalar to'smagan** kadrlar olinadi
  (orqasi bilan, engashgan, stolda yotgan, kadr chetida - olinmaydi).
- **Masofa:** forma ~11 m gacha (150 px). Odam yaqinlashsa, qaror faqat yaqin kadrlar bo'yicha chiqadi.
- Botga **asl fonli rasm** boradi, boshqa odamlar mozaika bilan yopiladi (AI esa fonsiz rasmni tekshiradi).
- Forma: CLIP + ko'ylak rangi (oq/qora).
- Bir joyda turgan / qayta ko'ringan odam `repeat_minutes` (30) o'tmaguncha qayta yuborilmaydi.

Natija rasm bilan botga keladi va `output/natijalar/` ga saqlanadi. Bot buyruqlari: `/holat`, `/stop`.
Faqat qoidabuzarlarni yuborish uchun: `monitor.send: violations`.
Botga yubormasdan sinash: `.\venv\Scripts\python monitor.py --no-telegram --show`

Namunalarni sinash: `.\venv\Scripts\python check_image.py output/snapshots/hozir.jpg`

## Sinov rejimi: o'qituvchi / o'quvchini ajratish

Sinfda kim o'qituvchi, kim o'quvchi ekanini aniqlaydi va **faqat yozib boradi** (botga hech narsa
yubormaydi, forma tekshirilmaydi). Maqsad - usul qanchalik aniq ishlashini o'lchash.

```powershell
.\venv\Scripts\python roles.py --camera 7-sinf --show         # oynada ko'rish
.\venv\Scripts\python roles.py --camera 7-sinf --minutes 45   # bir dars, keyin o'zi to'xtaydi
```

Rol dars davomida yig'ilgan belgilar bo'yicha beriladi (bitta kadrga ishonilmaydi):
tik turgan / o'tirgan, ko'pchilikka teskari qaragan, o'qituvchi zonasida, yonida hech kim yo'q.

- Natija: `output/rollar/<kamera>/<sana_vaqt>/` - `rollar.csv`, `kadr.jpg`, `odamlar/idN.jpg`.
- Aniqlikni sanash: `rollar.csv` dagi `togri_rol` ustunini rasmlarga qarab qo'lda to'ldiring.
- Zona: `--show` oynasida doska / o'qituvchi stoli atrofining burchaklarini sichqoncha bilan bosing,
  terminalga chiqqan `teacher_zone: ...` qatorini `config.yaml` dagi shu kameraga yozing.
- Dars jadvali: `config.yaml` -> `schedules` va kameradagi `schedule: A/B`. Rol faqat dars vaqtida yig'iladi,
  har bir dars alohida faylga yoziladi (`5-soat_rollar.csv`), tanaffusda hech narsa yig'ilmaydi.
- Botga yuborish: `roles.py --camera 7-sinf --show --telegram`. O'quvchi - "Forma bor/yo'q"
  (forma = ustki kiyim oq, hijob bo'lsa u ham oq). O'qituvchilar tekshirilmaydi. Shubhali holatlar yuborilmaydi. `--dry-run` - yubormasdan sinash
  (rasmlar `output/natijalar/` ga tushadi).
- Sozlamalar: `config.yaml` -> `roles` (qarang: `config.example.yaml`).

## Maxfiylik

- Parol, token va chat raqamlari faqat `config.yaml` da turadi; u, rasmlar va `output/` git ga tushmaydi.
- `output/` va `dataset/` da odamlarning rasmlari yig'iladi: papkani birovga berishdan oldin ularni o'chiring.
- Telegram yoqilsa, rasmlar Telegram serverlari orqali o'tadi. Hech narsa chiqmasin desangiz tokenni bo'sh qoldiring.

## Reja

- [x] Kameraga ulanish, odamni topish va kuzatish, rasm yig'ish
- [ ] 1500–3000 rasm yig'ish (har xil kun, yorug'lik, kiyim)
- [ ] Belgilash (Roboflow / CVAT): `forma`, `formasiz`, `oqituvchi`
- [ ] Forma klassifikatorini o'rgatish (YOLO11)
- [ ] Asosiy tizim: qaror chiqarish, baza, Telegram ogohlantirish
- [ ] OpenVINO ga o'tkazish (Intel CPU da 2–3 barobar tezroq)
- [ ] Web panel va hisobotlar
