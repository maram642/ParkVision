"""Méthodes classiques : une voiture crée beaucoup de contours, une place vide peu.
Le seuil est appris sur train ; la méthode se choisit sur val ; le score final est sur test.
Usage : python src/classique.py --data data/demo
"""
import argparse
import time

import cv2
import joblib
import numpy as np

from common import afficher, charger_split, metriques, pretraiter, sauver_resultat


def densite_canny(img):
    bords = cv2.Canny(pretraiter(img), 80, 160)
    return float((bords[10:-10, 10:-10] > 0).mean())   # on ignore les lignes au sol


def densite_adaptative(img):
    binaire = cv2.adaptiveThreshold(pretraiter(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 25, 12)
    binaire = cv2.morphologyEx(binaire, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return float((binaire[10:-10, 10:-10] > 0).mean())


METHODES = {"canny": densite_canny, "adaptatif": densite_adaptative}


def predire(modele, patches):
    f = METHODES[modele["methode"]]
    return [int(f(p) > modele["seuil"]) for p in patches]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/demo")
    ap.add_argument("--limite", type=int, default=2000)
    a = ap.parse_args()
    (xtr, ytr), (xva, yva), (xte, yte) = [charger_split(a.data, s, a.limite)
                                          for s in ("train", "val", "test")]
    meilleur = None
    for nom, f in METHODES.items():
        s = np.array([f(x) for x in xtr])
        seuil = max(np.quantile(s, np.linspace(0, 1, 201)),
                    key=lambda t: ((s > t) == ytr).mean())
        modele = {"methode": nom, "seuil": float(seuil)}
        acc = (np.array(predire(modele, xva)) == yva).mean()
        t = time.perf_counter()
        pred = predire(modele, xte)
        ms = 1000 * (time.perf_counter() - t) / len(xte)
        m = metriques(yte, pred)
        afficher(nom, m, ms)
        sauver_resultat(f"classique_{nom}", m, ms)
        if meilleur is None or acc > meilleur[0]:
            meilleur = (acc, modele)
    joblib.dump(meilleur[1], "resultats/classique.joblib")
    print("Retenu (sur val) :", meilleur[1])
