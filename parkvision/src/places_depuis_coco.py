"""Crée le fichier des places d'une image PKLot à partir de ses annotations.
Usage : python src/places_depuis_coco.py "archive (2)" NOM_IMAGE.jpg
"""
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
source, nom = Path(sys.argv[1]), Path(sys.argv[2]).name

for fichier in source.rglob("_annotations.coco.json"):
    coco = json.loads(fichier.read_text())
    for image in coco["images"]:
        if image["file_name"] == nom:
            places = []
            for a in coco["annotations"]:
                if a["image_id"] == image["id"]:
                    x, y, w, h = (float(v) for v in a["bbox"])
                    places.append([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            Path("data").mkdir(exist_ok=True)
            Path("data/places.json").write_text(json.dumps(
                {"taille": [image["width"], image["height"]], "places": places}))
            raise SystemExit(f"{len(places)} places enregistrées dans data/places.json")
raise SystemExit("Image introuvable dans les annotations : vérifiez le nom et le dossier")
