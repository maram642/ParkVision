"""Convertit PKLot (segmenté) ou CNRPark-EXT (patches) au format du projet.
La séparation train/val/test se fait PAR DATE pour éviter les images quasi identiques.

PKLot   : python src/preparer_donnees.py CHEMIN/PKLotSegmented data/dataset
CNRPark : python src/preparer_donnees.py CHEMIN/PATCHES data/dataset --labels CHEMIN/LABELS/all.txt
"""
import argparse
import random
import re
import shutil
from pathlib import Path

from common import CLASSES

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("source")
ap.add_argument("sortie")
ap.add_argument("--labels", help="fichier CNRPark : 'chemin label' (0 libre, 1 occupée)")
ap.add_argument("--max", type=int, default=3000, help="images max par split et par classe")
a = ap.parse_args()
source, sortie = Path(a.source), Path(a.sortie)
if sortie.exists() and any(sortie.iterdir()):
    raise SystemExit(f"{sortie} n'est pas vide : choisissez un autre dossier")

items = []  # (fichier, label, date)
if a.labels:
    for ligne in Path(a.labels).read_text().splitlines():
        if ligne.strip():
            chemin, y = ligne.rsplit(maxsplit=1)
            items.append((source / chemin, int(y)))
else:
    noms = {"empty": 0, "occupied": 1}
    items = [(f, noms[f.parent.name.lower()]) for f in source.rglob("*.jpg")
             if f.parent.name.lower() in noms]

dates = {}
for f, y in items:
    d = re.search(r"\d{4}-\d{2}-\d{2}", str(f))
    if d and f.exists():
        dates.setdefault(d.group(), []).append((f, y))
jours = sorted(dates)
if len(jours) < 3:
    raise SystemExit("Moins de 3 dates trouvées : vérifiez les chemins")
random.seed(0)
random.shuffle(jours)
n = max(1, round(0.15 * len(jours)))
groupes = {"test": jours[:n], "val": jours[n:2 * n], "train": jours[2 * n:]}

for split, liste in groupes.items():
    for y, classe in enumerate(CLASSES):
        fichiers = [f for j in liste for f, lab in dates[j] if lab == y]
        random.shuffle(fichiers)
        dossier = sortie / split / classe
        dossier.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(fichiers[:a.max]):
            shutil.copy(f, dossier / f"{i:06d}_{f.name}")
        print(split, classe, min(len(fichiers), a.max))
