"""YOLOv8 : détecte les véhicules sur l'image entière, puis les associe aux places.

Image :        python src/yolo.py detecter --image photo.jpg --places data/places.json
Entraîner :    python src/yolo.py entrainer --data data.yaml --epochs 30
Évaluer mAP :  python src/yolo.py evaluer --data data.yaml --poids best.pt
"""
import argparse

import cv2
import numpy as np

from common import dessiner, lire_places

VEHICULES_COCO = [2, 3, 5, 7]   # voiture, moto, bus, camion


def occupation(boites, config, recouvrement_min=0.25):
    """Associe chaque détection à une place par son centre ou son recouvrement."""
    etats = [0] * len(config["places"])
    polygones = [np.asarray(p, dtype=np.float32) for p in config["places"]]

    for x1, y1, x2, y2 in boites:
        largeur, hauteur = float(x2 - x1), float(y2 - y1)
        aire_boite = largeur * hauteur
        if aire_boite <= 0:
            continue

        rectangle = np.float32([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2],
        ])
        centre = ((float(x1) + float(x2)) / 2, (float(y1) + float(y2)) / 2)
        dedans = [
            i for i, polygone in enumerate(polygones)
            if cv2.pointPolygonTest(polygone, centre, False) >= 0
        ]
        if dedans:
            aires_dedans = [
                cv2.intersectConvexConvex(polygones[i], rectangle)[0] for i in dedans
            ]
            etats[dedans[int(np.argmax(aires_dedans))]] = 1
            continue

        recouvrements = [
            cv2.intersectConvexConvex(polygone, rectangle)[0] / aire_boite
            for polygone in polygones
        ]
        if recouvrements:
            meilleur = int(np.argmax(recouvrements))
            if recouvrements[meilleur] >= recouvrement_min:
                etats[meilleur] = 1

    return etats


def predire_image(modele, image, config, conf=0.25, recouvrement_min=0.25):
    image = cv2.resize(image, tuple(config["taille"]))
    if len(modele.names) == 80:          # modèle pré-entraîné COCO
        classes = VEHICULES_COCO
    else:                                # modèle personnalisé : ignorer les classes "vide"
        classes = [i for i, n in modele.names.items()
                   if any(m in n.lower() for m in ("occup", "car", "voiture", "vehic"))]
    r = modele.predict(image, classes=classes, conf=conf, verbose=False)[0]
    return occupation(r.boxes.xyxy.cpu().numpy(), config, recouvrement_min)


if __name__ == "__main__":
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["detecter", "entrainer", "evaluer"])
    ap.add_argument("--poids", default="yolov8n.pt")
    ap.add_argument("--image")
    ap.add_argument("--places")
    ap.add_argument("--data")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    modele = YOLO(a.poids)
    if a.action == "detecter":
        image, config = cv2.imread(a.image), lire_places(a.places)
        etats = predire_image(modele, image, config)
        cv2.imwrite("resultat_yolo.jpg", dessiner(image, config, etats))
        print(f"{len(etats) - sum(etats)} places libres -> resultat_yolo.jpg")
    elif a.action == "entrainer":
        modele.train(data=a.data, epochs=a.epochs, imgsz=640)
    else:
        r = modele.val(data=a.data, split="test")
        print(f"mAP@0.5={r.box.map50:.3f}  mAP@0.5:0.95={r.box.map:.3f}")
