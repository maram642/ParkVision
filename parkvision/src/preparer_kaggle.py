"""Convertit le dataset Kaggle PKLot (format COCO) pour ce projet.

Usage : python src/preparer_kaggle.py CHEMIN_DU_DOSSIER_DECOMPRESSE

Crée :
  data/dataset/{train,val,test}/{libre,occupee}   (places découpées : classique, ML, CNN)
  data/yolo/ + data/yolo/data.yaml                (boîtes : YOLOv8)
La séparation est refaite PAR DATE (lue dans le nom des images).
"""
import argparse
import json
import random
import re
import shutil
from pathlib import Path

import cv2

from common import CLASSES

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("source")
ap.add_argument("--max", type=int, default=3000, help="places max par split et par classe")
ap.add_argument("--max-images", type=int, default=600, help="images YOLO max (train)")
a = ap.parse_args()
dataset, yolo = Path("data/dataset"), Path("data/yolo")
for d in (dataset, yolo):
    if d.exists():
        raise SystemExit(f"Supprimez d'abord le dossier {d}")

jours = {}   # date -> [(image, [(classe, boite)])]
for fichier in Path(a.source).rglob("_annotations.coco.json"):
    coco = json.loads(fichier.read_text())
    categories = {}
    for c in coco["categories"]:
        nom = c["name"].lower()
        if "empty" in nom:
            categories[c["id"]] = 0
        elif "occupied" in nom:
            categories[c["id"]] = 1
    boites = {}
    for an in coco["annotations"]:
        if an["category_id"] in categories:
            boites.setdefault(an["image_id"], []).append(
                (categories[an["category_id"]], [float(v) for v in an["bbox"]]))
    for im in coco["images"]:
        date = re.search(r"\d{4}-\d{2}-\d{2}", im["file_name"])
        chemin = fichier.parent / im["file_name"]
        if date and chemin.exists() and im["id"] in boites:
            jours.setdefault(date.group(), []).append((chemin, boites[im["id"]]))

if len(jours) < 3:
    raise SystemExit("Annotations COCO introuvables ou moins de 3 dates : vérifiez le chemin")
random.seed(0)
dates = sorted(jours)
random.shuffle(dates)
n = max(1, round(0.15 * len(dates)))
groupes = {"test": dates[:n], "val": dates[n:2 * n], "train": dates[2 * n:]}

for split, liste in groupes.items():
    images = [x for d in liste for x in jours[d]]
    random.shuffle(images)
    for classe in CLASSES:
        (dataset / split / classe).mkdir(parents=True, exist_ok=True)
    (yolo / "images" / split).mkdir(parents=True)
    (yolo / "labels" / split).mkdir(parents=True)
    compte = [0, 0]
    limite_images = a.max_images if split == "train" else max(1, a.max_images // 4)
    for i, (chemin, objets) in enumerate(images):
        if i >= limite_images and min(compte) >= a.max:
            break
        img = cv2.imread(str(chemin))
        if img is None:
            continue
        H, W = img.shape[:2]
        lignes = []
        # quelques places par image seulement, pour varier les jours et les heures
        pris = [0, 0]
        for j, (y, (x, yy, w, h)) in enumerate(random.sample(objets, len(objets))):
            lignes.append(f"{y} {(x + w / 2) / W:.6f} {(yy + h / 2) / H:.6f} "
                          f"{w / W:.6f} {h / H:.6f}")
            patch = img[max(0, int(yy)):int(yy + h), max(0, int(x)):int(x + w)]
            if patch.size and compte[y] < a.max and pris[y] < 10:
                cv2.imwrite(str(dataset / split / CLASSES[y] / f"{i}_{j}.jpg"), patch)
                compte[y] += 1
                pris[y] += 1
        if i < limite_images:
            shutil.copy(chemin, yolo / "images" / split / chemin.name)
            (yolo / "labels" / split / f"{chemin.stem}.txt").write_text("\n".join(lignes))
    print(f"{split}: {len(liste)} dates, {compte[0]} places libres, {compte[1]} occupées")

(yolo / "data.yaml").write_text(
    f"path: {yolo.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
    "test: images/test\nnames:\n  0: space-empty\n  1: space-occupied\n")
print("Terminé : data/dataset et data/yolo/data.yaml")
