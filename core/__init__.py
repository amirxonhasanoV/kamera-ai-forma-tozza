"""Maxfiylik: kutubxonalar foydalanish statistikasini tashqariga yubormasin.
Bu o'zgaruvchilar ultralytics / huggingface import qilinishidan OLDIN o'rnatilishi shart."""
import os

os.environ["YOLO_OFFLINE"] = "true"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
