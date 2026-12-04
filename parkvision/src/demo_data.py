"""Crée un FAUX parking (images dessinées) pour vérifier que tout fonctionne.
Les scores obtenus sur ces données n'ont aucune valeur pour le rapport.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, decouper

rng = np.random.default_rng(42)
W, H = 640, 360
places = [[[x, y], [x + 70, y], [x + 70, y + 120], [x, y + 120]]
          for y in (50, 220) for x in range(30, 590, 75)]
config = {"taille": [W, H], "places": places}


def scene():
    img = np.full((H, W, 3), rng.integers(70, 130), np.uint8)
    etats = rng.integers(0, 2, len(places))
    for p, occ in zip(places, etats):
        x, y = p[0]
        cv2.rectangle(img, (x, y), (x + 70, y + 120), (200, 200, 200), 2)
        if occ:
            c = [int(v) for v in rng.integers(20, 255, 3)]
            dx, dy = (int(v) for v in rng.integers(-4, 5, 2))
            cv2.rectangle(img, (x + 12 + dx, y + 14 + dy), (x + 58 + dx, y + 106 + dy), c, -1)
            for yy in (32, 78):  # vitres
                cv2.rectangle(img, (x + 18 + dx, y + yy + dy), (x + 52 + dx, y + yy + 14 + dy),
                              (40, 30, 30), -1)
    bruit = rng.normal(0, 6, img.shape)
    return np.clip(img + bruit, 0, 255).astype(np.uint8), etats


base = Path("data")
for split, n in (("train", 40), ("val", 10), ("test", 10)):
    for c in CLASSES:
        (base / "demo" / split / c).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img, etats = scene()
        for j, (patch, e) in enumerate(zip(decouper(img, config), etats)):
            cv2.imwrite(str(base / "demo" / split / CLASSES[e] / f"{i}_{j}.jpg"), patch)
(base / "places_demo.json").write_text(json.dumps(config))
cv2.imwrite(str(base / "parking_demo.jpg"), scene()[0])
video = cv2.VideoWriter(str(base / "parking_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
for _ in range(5):
    img = scene()[0]
    for _ in range(20):
        video.write(img)
video.release()
print("Démo créée dans data/")
