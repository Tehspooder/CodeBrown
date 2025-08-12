"""Minimal trail camera prototype script.

Captures an image using an attached Arducam 5 MP camera, runs YOLOv8
object detection, and transmits the detection results over an SX1278
LoRa radio. Designed for a Raspberry Pi Zero 2 W running Raspberry Pi
OS.
"""
from __future__ import annotations

import json
from time import sleep

from picamera import PiCamera
from ultralytics import YOLO

import board
import busio
import digitalio
import adafruit_rfm9x


IMAGE_PATH = "capture.jpg"
MODEL_PATH = "yolov8n.pt"  # small model for edge devices
LORA_FREQ_MHZ = 433.0


def capture_image(path: str) -> str:
    """Capture a single image and store it at *path*."""
    with PiCamera() as camera:
        camera.resolution = (1296, 972)
        sleep(2)  # allow camera to warm up
        camera.capture(path)
    return path


def detect_objects(path: str, model_path: str) -> list[dict[str, float]]:
    """Run YOLOv8 on the image at *path* and return detection summaries."""
    model = YOLO(model_path)
    results = model(path)[0]
    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])
        detections.append({"class": label, "confidence": round(conf, 2)})
    return detections


def send_lora(payload: str, freq_mhz: float) -> None:
    """Transmit *payload* via LoRa at *freq_mhz*."""
    spi = busio.SPI(board.SCK, MOSI=board.MOSI, MISO=board.MISO)
    cs = digitalio.DigitalInOut(board.CE1)
    reset = digitalio.DigitalInOut(board.D25)
    rfm9x = adafruit_rfm9x.RFM9x(spi, cs, reset, freq_mhz)
    rfm9x.send(payload.encode("utf-8"))


def main() -> None:
    image = capture_image(IMAGE_PATH)
    detections = detect_objects(image, MODEL_PATH)
    message = json.dumps({"detections": detections})
    send_lora(message, LORA_FREQ_MHZ)
    print(message)


if __name__ == "__main__":
    main()
