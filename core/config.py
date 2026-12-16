from pathlib import Path
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"{path} topilmadi. config.example.yaml ni config.yaml ga nusxalab, "
            "kamera IP va parolini yozing."
        )
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rtsp_url(cam: dict) -> str:
    """Hikvision RTSP manzili. Parolda maxsus belgilar bo'lsa ham ishlaydi."""
    user = quote(str(cam.get("user", "admin")), safe="")
    pwd = quote(str(cam["password"]), safe="")
    port = cam.get("port", 554)
    channel = cam.get("channel", 101)
    return f"rtsp://{user}:{pwd}@{cam['ip']}:{port}/Streaming/Channels/{channel}"


def get_camera(cfg: dict, name: str | None) -> dict:
    cams = cfg["cameras"]
    if name is None:
        return cams[0]
    for c in cams:
        if c["name"] == name:
            return c
    raise SystemExit(f"'{name}' nomli kamera config.yaml da yo'q. Bor: {[c['name'] for c in cams]}")
