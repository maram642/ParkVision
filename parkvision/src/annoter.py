"""Dessiner les places : 4 clics par place (dans l'ordre, en tournant).
Touches : u = annuler, s = sauvegarder et quitter, q = quitter.
Usage : python src/annoter.py mon_parking.jpg data/places.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
img = cv2.imread(sys.argv[1])
if img is None:
    raise SystemExit("Image introuvable")
if img.shape[1] > 1280:   # réduit les grandes photos pour qu'elles tiennent à l'écran
    img = cv2.resize(img, None, fx=1280 / img.shape[1], fy=1280 / img.shape[1])
places, points = [], []


def clic(evenement, x, y, *_):
    if evenement == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        if len(points) == 4:
            places.append(points.copy())
            points.clear()


cv2.namedWindow("annoter")
cv2.setMouseCallback("annoter", clic)
while True:
    vue = img.copy()
    for p in places:
        cv2.polylines(vue, [np.int32(p)], True, (0, 255, 255), 2)
    for p in points:
        cv2.circle(vue, tuple(p), 4, (0, 0, 255), -1)
    cv2.imshow("annoter", vue)
    k = cv2.waitKey(20) & 0xFF
    if k == ord("u"):
        if points:
            points.pop()
        elif places:
            places.pop()
    elif k == ord("s"):
        Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[2]).write_text(json.dumps(
            {"taille": [img.shape[1], img.shape[0]], "places": places}))
        print(len(places), "places sauvegardées")
        break
    elif k == ord("q"):
        break
cv2.destroyAllWindows()
