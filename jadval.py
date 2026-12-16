"""Botni ish vaqtida ishlatish: soat 08:00 da sinf kameralarini ishga tushiradi, 17:00 da to'xtatadi.

Har bir sinf kamerasi (config dagi `schedule` yozilgan kameralar: 1-sinf, 2-sinf ...) uchun
alohida `roles.py --camera <sinf> --telegram` ishga tushiriladi (kamera oynasi ochilmaydi, faqat terminal).
Noutbuk yoqilganda `bot_ishga_tushir.bat` (Startup papkasida) shu skriptni ko'rinadigan oynada ochadi.
Ish vaqtida biror kamera boti yiqilib qolsa, 30 soniyadan keyin qayta ishga tushiriladi.

NAVBAT: noutbuk bir vaqtda ~5 ta sinfni ko'taradi (har biri ~730 MB xotira). Sinflar guruhlarga
bo'linadi (--parallel tadan), har guruh --slot daqiqa kuzatiladi, keyin keyingi guruhga o'tiladi.
27 sinf, 5 tadan, 10 daqiqa -> 6 guruh, har sinf ~60 daqiqada bir marta (taxminan har darsda) tekshiriladi.

TANAFFUS: config dagi qo'ng'iroqlar jadvali (schedules) bo'yicha tanaffusda botlar to'xtatiladi va navbat
soati ham to'xtab turadi - guruh vaqti faqat dars ketayotganda (boshidagi tartibsiz daqiqalardan keyin) sanaladi.
Tanaffus tugagach, o'sha guruh qolgan vaqtini davom ettiradi.

TELEGRAM: har kuni ish vaqti boshlanganda botga "ishga tushdi" degan qisqa xabar yuboriladi.

    python jadval.py                          # 08:00-17:00, barcha sinflar
    python jadval.py --start 07:30 --stop 18:00
    python jadval.py --cameras 1-sinf 2-sinf # faqat shu sinflar
    python jadval.py --parallel 8 --slot 15   # bir vaqtda 8 ta sinf, har guruh 15 daqiqa
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from core.config import load_config

ROOT = Path(__file__).resolve().parent


def hm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] [jadval] {msg}", flush=True)


def in_window(start, stop):
    now = datetime.now()
    return start <= now.hour * 60 + now.minute < stop


def next_start(start):
    now = datetime.now()
    t = now.replace(hour=start // 60, minute=start % 60, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def parse_spans(sched):
    """{"1-soat": "08:15-09:00", ...} -> [(nom, boshlanish_daqiqa, tugash_daqiqa), ...]"""
    out = []
    for name, span in (sched or {}).items():
        a, b = [hm(t.strip()) for t in str(span).replace(" ", "").split("-")]
        out.append((str(name), a, b))
    return sorted(out, key=lambda x: x[1])


def lesson_now(lessons, skip_start, skip_end):
    """(dars nomi yoki None, tekshiruv ketyaptimi). Botlar [boshlanish, tugash - skip_end) oralig'ida ishlaydi;
    roles.py dars boshidagi skip_start daqiqada rol yig'maydi - bu vaqt navbat soatiga qo'shilmaydi."""
    if not lessons:
        return "jadvalsiz", True
    now = datetime.now()
    m = now.hour * 60 + now.minute + now.second / 60
    for name, a, b in lessons:
        if a <= m < b - skip_end:
            return name, m >= a + skip_start
    return None, False


def next_lesson(lessons):
    now = datetime.now()
    m = now.hour * 60 + now.minute
    for name, a, _ in lessons:
        if a > m:
            return f"{name} {a // 60:02d}:{a % 60:02d}"
    return None


def stop_proc(p):
    if p and p.poll() is None:
        if sys.platform == "win32":  # venv python.exe ichida asl python ishlaydi - butun daraxtni to'xtatamiz
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="08:00")
    ap.add_argument("--stop", default="17:00")
    ap.add_argument("--cameras", nargs="*", default=None, help="sinf nomlari (yozilmasa - schedule li barcha kameralar)")
    ap.add_argument("--parallel", type=int, default=5, help="bir vaqtda nechta sinf kuzatiladi")
    ap.add_argument("--slot", type=float, default=10, help="har bir guruh necha daqiqa kuzatiladi")
    args, extra = ap.parse_known_args()
    start, stop = hm(args.start), hm(args.stop)

    cfg = load_config()
    cams = args.cameras or [c["name"] for c in cfg["cameras"] if c.get("schedule")]
    if not cams:
        sys.exit("config.yaml da sinf kamerasi (schedule yozilgan) topilmadi")

    # qo'ng'iroqlar jadvali: tanlangan sinflarning jadvallari birlashtiriladi
    rc = cfg.get("roles", {})
    skip_start, skip_end = rc.get("lesson_skip_start_min", 3), rc.get("lesson_skip_end_min", 1)
    by_name = {c["name"]: c for c in cfg["cameras"]}
    scheds = {str(by_name[c]["schedule"]) for c in cams if by_name.get(c, {}).get("schedule")}
    if len(scheds) > 1:
        log(f"Diqqat: sinflarda turli jadvallar ({', '.join(sorted(scheds))}) - tanaffus faqat hammasida "
            f"tanaffus bo'lganda hisoblanadi")
    spans = sorted({sp for k in scheds for sp in parse_spans(cfg.get("schedules", {}).get(k))}, key=lambda x: x[1])
    lessons = []  # bir-birini qoplagan darslar birlashtiriladi
    for name, a, b in spans:
        if lessons and a <= lessons[-1][2]:
            lessons[-1] = (lessons[-1][0], lessons[-1][1], max(b, lessons[-1][2]))
        else:
            lessons.append((name, a, b))

    from core.telegram import TelegramBot
    bot = TelegramBot(cfg.get("telegram", {})).start(poll=False)

    def cmd(cam):
        quiet = ["--quiet"] if n_groups > 1 else []  # navbatda "boshlandi/to'xtadi" xabarlari bo'lmasin
        return [sys.executable, str(ROOT / "roles.py"), "--camera", cam, "--telegram"] + quiet + extra  # --show yo'q

    n_groups = -(-len(cams) // max(1, args.parallel))
    groups = [cams[i::n_groups] for i in range(n_groups)]  # teng bo'linadi: 27 -> 5, 5, 5, 4, 4, 4
    slot_sec = args.slot * 60
    log(f"Sinflar ({len(cams)}): {', '.join(cams)}. Har kuni {args.start} da yoqiladi, {args.stop} da o'chadi.")
    if n_groups > 1:
        log(f"Navbat: {n_groups} guruh, bir vaqtda {len(groups[0])} tagacha sinf, har guruh {args.slot:g} daqiqa "
            f"(har sinf ~{n_groups * args.slot:g} daqiqada bir marta). Chiqish: Ctrl+C")
    procs, retry_at, waiting_said, break_said = {}, {}, False, False
    group_i, used, last_tick, hello_day = -1, 0.0, time.time(), None
    try:
        while True:
            now_t = time.time()
            dt, last_tick = now_t - last_tick, now_t
            if in_window(start, stop):
                waiting_said = False
                lesson, checking = lesson_now(lessons, skip_start, skip_end)
                if hello_day != datetime.now().date():
                    hello_day = datetime.now().date()
                    nxt = next_lesson(lessons)
                    if not lessons:
                        now_txt = ""
                    elif lesson:
                        now_txt = f"\n📚 Hozir: {lesson}"
                    else:
                        now_txt = "\n☕ Hozir tanaffus" + (f", keyingi dars: {nxt}" if nxt else "")
                    bot.send_text(
                        f"✅ <b>Sinf nazorati boti ishga tushdi</b>\n🕗 {datetime.now():%d.%m.%Y %H:%M}\n"
                        f"🏫 Sinflar: {len(cams)} ta"
                        + (f", {n_groups} guruh (bir vaqtda {len(groups[0])} ta, har guruh {args.slot:g} daqiqa)"
                           if n_groups > 1 else "")
                        + f"\n⏰ Ish vaqti: {args.start}-{args.stop}" + now_txt
                        + "\nQoidabuzarlik topilganda shu yerga yuboriladi.")
                if lesson is None:  # tanaffus: botlar to'xtatiladi, navbat soati to'xtab turadi
                    if procs:
                        for p in procs.values():
                            stop_proc(p)
                        procs.clear()
                        retry_at.clear()
                    if not break_said:
                        nxt = next_lesson(lessons)
                        log(f"☕ Tanaffus - botlar to'xtatildi" + (f", keyingi dars: {nxt}" if nxt else "")
                            + (f". {group_i + 1}-guruh davom etadi (qoldi {max(0, slot_sec - used) / 60:.0f} daqiqa)"
                               if group_i >= 0 and n_groups > 1 else ""))
                        break_said = True
                    time.sleep(5)
                    continue
                if break_said:
                    log(f"📚 {lesson} - botlar qayta yoqiladi")
                    break_said = False
                if checking:
                    used += dt  # navbat vaqti faqat haqiqiy tekshiruv paytida sanaladi
                if group_i < 0 or (n_groups > 1 and used >= slot_sec):
                    group_i = (group_i + 1) % n_groups
                    used = 0.0
                    active = groups[group_i]
                    for cam in list(procs):
                        if cam not in active:
                            stop_proc(procs.pop(cam))
                            retry_at.pop(cam, None)
                    if n_groups > 1:
                        log(f"🔄 {group_i + 1}-guruh ({args.slot:g} daqiqa): {', '.join(active)}")
                for cam in groups[group_i]:
                    p = procs.get(cam)
                    if p is not None and p.poll() is None:
                        continue
                    if p is not None and cam not in retry_at:
                        log(f"{cam}: bot to'xtab qoldi (kod {p.returncode}), 30 soniyadan keyin qayta yoqiladi")
                        retry_at[cam] = time.time() + 30
                    if time.time() < retry_at.get(cam, 0):
                        continue
                    retry_at.pop(cam, None)
                    log(f"✅ {cam}: BOT ISHGA TUSHDI")
                    procs[cam] = subprocess.Popen(cmd(cam), cwd=ROOT)
                    time.sleep(5)  # modellar birdaniga yuklanib, xotira/protsessor to'lib qolmasin
            else:
                if any(p.poll() is None for p in procs.values()):
                    log(f"⏹ Soat {args.stop} - BARCHA SINF BOTLARI TO'XTATILDI")
                for p in procs.values():
                    stop_proc(p)
                procs.clear()
                retry_at.clear()
                group_i, used, break_said = -1, 0.0, False
                if not waiting_said:
                    log(f"💤 Ish vaqti emas. Botlar {next_start(start):%Y-%m-%d %H:%M} da yoqiladi.")
                    waiting_said = True
            time.sleep(5)
    except KeyboardInterrupt:
        log("Jadval to'xtatildi.")
    finally:
        for p in procs.values():
            stop_proc(p)


if __name__ == "__main__":
    main()
