"""Fonctions partagées : prétraitement, places, dataset, métriques."""
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

TAILLE = 128                      # chaque place est redressée en 128x128
CLASSES = ["libre", "occupee"]    # 0 = libre, 1 = occupée


def pretraiter(img_bgr):
    """Gris -> égalisation adaptative (CLAHE) -> filtre gaussien."""
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4)).apply(gris)
    return cv2.GaussianBlur(gris, (5, 5), 0)


def lire_places(chemin):
    """JSON : {"taille": [largeur, hauteur], "places": [[[x,y] x4], ...]}"""
    return json.loads(Path(chemin).read_text())


def decouper(image, config):
    """Redresse chaque place (transformation perspective)."""
    w, h = config["taille"]
    if (image.shape[1], image.shape[0]) != (w, h):
        image = cv2.resize(image, (w, h))
    dst = np.float32([[0, 0], [TAILLE, 0], [TAILLE, TAILLE], [0, TAILLE]])
    return [cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.float32(p), dst),
                                (TAILLE, TAILLE)) for p in config["places"]]


def recaler(image, reference):
    """Corrige un petit mouvement de caméra avec ORB + homographie (RANSAC)."""
    orb = cv2.ORB_create(1500)
    k1, d1 = orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None:
        return image
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2),
               key=lambda x: x.distance)[:200]
    if len(m) < 10:
        return image
    src = np.float32([k1[x.queryIdx].pt for x in m])
    dst = np.float32([k2[x.trainIdx].pt for x in m])
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return image
    return cv2.warpPerspective(image, H, (reference.shape[1], reference.shape[0]))


def charger_split(racine, split, limite=None):
    """Lit racine/split/{libre,occupee}/*. limite = nombre max d'images par classe."""
    images, labels = [], []
    for y, classe in enumerate(CLASSES):
        fichiers = sorted(p for p in (Path(racine) / split / classe).glob("*")
                          if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if limite and len(fichiers) > limite:
            choix = np.random.default_rng(0).choice(len(fichiers), limite, replace=False)
            fichiers = [fichiers[i] for i in choix]
        for f in fichiers:
            img = cv2.imread(str(f))
            if img is not None:
                images.append(cv2.resize(img, (TAILLE, TAILLE)))
                labels.append(y)
    if len(set(labels)) < 2:
        raise SystemExit(f"Il faut des images des deux classes dans {racine}/{split}")
    return images, np.array(labels)


def metriques(y_vrai, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_vrai, y_pred, average="binary", zero_division=0)
    return {"accuracy": float(accuracy_score(y_vrai, y_pred)), "precision": float(p),
            "rappel": float(r), "f1": float(f),
            "confusion": confusion_matrix(y_vrai, y_pred, labels=[0, 1]).tolist()}


def afficher(nom, m, ms):
    print(f"{nom:<24} acc={m['accuracy']:.3f} P={m['precision']:.3f} R={m['rappel']:.3f} "
          f"F1={m['f1']:.3f} {ms:.2f} ms/place  confusion={m['confusion']}")


def sauver_resultat(nom, m, ms):
    f = Path("resultats/resultats.json")
    f.parent.mkdir(exist_ok=True)
    d = json.loads(f.read_text()) if f.exists() else {}
    d[nom] = {**m, "ms_par_place": ms}
    f.write_text(json.dumps(d, indent=2))


def dessiner(image, config, etats):
    """Places vertes (libres) ou rouges (occupées) + compteur."""
    w, h = config["taille"]
    out = cv2.resize(image, (w, h))
    for i, (p, e) in enumerate(zip(config["places"], etats), 1):
        pts = np.int32(p)
        couleur = (0, 0, 255) if e else (0, 200, 0)
        cv2.polylines(out, [pts], True, couleur, 2)
        cv2.putText(out, str(i), tuple(map(int, pts.mean(0))), 0, 0.5, couleur, 1)
    cv2.rectangle(out, (0, 0), (230, 32), (0, 0, 0), -1)
    cv2.putText(out, f"Libres : {len(etats) - sum(etats)} / {len(etats)}", (8, 23), 0, 0.7,
                (255, 255, 255), 2)
    return out


class Stabilisateur:
    """Change l'état d'une place seulement après n images consécutives concordantes."""

    def __init__(self, n=5):
        self.n, self.etats, self.compteurs = n, None, None

    def maj(self, nouveaux):
        if self.etats is None:
            self.etats, self.compteurs = list(nouveaux), [0] * len(nouveaux)
        for i, e in enumerate(nouveaux):
            self.compteurs[i] = self.compteurs[i] + 1 if e != self.etats[i] else 0
            if self.compteurs[i] >= self.n:
                self.etats[i], self.compteurs[i] = e, 0
        return list(self.etats)
