"""Apprentissage automatique : {HOG, LBP, couleur HSV} x {KNN, SVM, RF}.
Usage : python src/ml.py --data data/demo
"""
import argparse
import time

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import afficher, charger_split, metriques, pretraiter, sauver_resultat


def f_hog(img):
    return hog(cv2.resize(pretraiter(img), (64, 64)), orientations=9,
               pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def f_lbp(img):
    lbp = local_binary_pattern(pretraiter(img), P=8, R=1, method="uniform")
    # un histogramme par quart d'image pour garder un peu d'information spatiale
    blocs = [b for ligne in np.array_split(lbp, 2) for b in np.array_split(ligne, 2, axis=1)]
    return np.concatenate([np.histogram(b, bins=10, range=(0, 10), density=True)[0] for b in blocs])


def f_couleur(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return h / h.sum()


DESCRIPTEURS = {"hog": f_hog, "lbp": f_lbp, "couleur": f_couleur}


def modeles():
    return {"knn": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
            "svm": make_pipeline(StandardScaler(), SVC(C=10)),
            "rf": RandomForestClassifier(200, random_state=0)}


def predire(modele, patches):
    f = DESCRIPTEURS[modele["descripteur"]]
    return [int(v) for v in modele["clf"].predict(np.array([f(p) for p in patches]))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/demo")
    ap.add_argument("--limite", type=int, default=2000)
    a = ap.parse_args()
    (xtr, ytr), (xva, yva), (xte, yte) = [charger_split(a.data, s, a.limite)
                                          for s in ("train", "val", "test")]
    meilleur = None
    for nd, f in DESCRIPTEURS.items():
        Xtr = np.array([f(x) for x in xtr])
        for nc, clf in modeles().items():
            modele = {"descripteur": nd, "clf": clf.fit(Xtr, ytr)}
            acc = (np.array(predire(modele, xva)) == yva).mean()
            t = time.perf_counter()
            pred = predire(modele, xte)       # temps = extraction + classification
            ms = 1000 * (time.perf_counter() - t) / len(xte)
            m = metriques(yte, pred)
            afficher(f"{nd}+{nc}", m, ms)
            sauver_resultat(f"ml_{nd}_{nc}", m, ms)
            if meilleur is None or acc > meilleur[0]:
                meilleur = (acc, modele, f"{nd}+{nc}")
    joblib.dump(meilleur[1], "resultats/ml.joblib")
    print("Retenu (sur val) :", meilleur[2])
