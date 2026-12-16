"""RTSP oqimni alohida oqimda (thread) o'qiydi va doim eng oxirgi kadrni beradi.
Shunda AI sekin ishlasa ham kechikish to'planib qolmaydi. Uzilsa o'zi qayta ulanadi."""
import os
import threading
import time

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402


class CameraStream:
    def __init__(self, url: str, name: str = "cam"):
        self.url = url
        self.name = name
        self._frame = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.connected = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _open(self):
        return cv2.VideoCapture(
            self.url,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 7000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 7000],
        )

    def _run(self):
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.connected = False
                print(f"[{self.name}] ulanib bo'lmadi, 3 soniyadan keyin qayta urinaman...")
                time.sleep(3)
                continue
            self.connected = True
            print(f"[{self.name}] ulandi")
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    print(f"[{self.name}] oqim uzildi, qayta ulanaman...")
                    break
                with self._lock:
                    self._frame = frame
                    self._ts = time.time()
            cap.release()
            self.connected = False

    def read(self):
        """(kadr, vaqt) qaytaradi. Kadr hali yo'q bo'lsa (None, 0)."""
        with self._lock:
            return self._frame, self._ts

    def wait_first_frame(self, timeout: float = 15.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.read()[0] is not None:
                return True
            time.sleep(0.1)
        return False

    def stop(self):
        self._stop.set()
