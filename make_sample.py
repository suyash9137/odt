"""Synthetic test clip: a real photo panned across the frame, with a moving occluder."""
from pathlib import Path
import cv2
import numpy as np
from ultralytics.utils import ASSETS
import vision

img = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (360, 480))
Path("samples").mkdir(exist_ok=True)
writer = None
for i in range(75):
    frame = np.full((480, 640, 3), 90, np.uint8)
    x = 20 + i * 3
    frame[:, x:x + 360] = img[:, :min(360, 640 - x)]
    if 30 <= i < 45:  # pole passing in front of the scene
        px = 150 + (i - 30) * 20
        frame[:, px:px + 35] = (40, 40, 40)
    writer = writer or vision.Writer("samples/sample.mp4", frame, 15)
    writer.write(frame)
writer.close()
