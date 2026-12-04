"""Deep learning : transfer learning (ResNet18 ou EfficientNet-B0).
Usage : python src/dl.py --data data/demo --modele resnet18 --epochs 5
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

from common import afficher, charger_split, metriques, sauver_resultat

APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"


def construire(nom, preentraine=True):
    if nom == "resnet18":
        m = models.resnet18(weights="DEFAULT" if preentraine else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        tete = m.fc
    else:
        m = models.efficientnet_b0(weights="DEFAULT" if preentraine else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        tete = m.classifier
    if preentraine:                      # on gèle tout sauf la nouvelle tête
        for p in m.parameters():
            p.requires_grad = False
        for p in tete.parameters():
            p.requires_grad = True
    return m.to(APPAREIL)


def en_tenseur(patches):
    x = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in patches])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    moy = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - moy) / std).to(APPAREIL)


def charger_modele(chemin):
    d = torch.load(chemin, map_location=APPAREIL, weights_only=True)
    m = construire(d["nom"], preentraine=False)
    m.load_state_dict(d["poids"])
    return m.eval()


@torch.no_grad()
def predire(modele, patches):
    modele.eval()
    sorties = [modele(en_tenseur(patches[i:i + 64])).argmax(1).cpu()
               for i in range(0, len(patches), 64)]
    return torch.cat(sorties).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/demo")
    ap.add_argument("--modele", choices=["resnet18", "efficientnet_b0"], default="resnet18")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limite", type=int, default=2000)
    ap.add_argument("--sans-preentrainement", action="store_true",
                    help="seulement pour tester le code sans Internet")
    a = ap.parse_args()
    torch.manual_seed(0)
    (xtr, ytr), (xva, yva), (xte, yte) = [charger_split(a.data, s, a.limite)
                                          for s in ("train", "val", "test")]
    pre = not a.sans_preentrainement
    modele = construire(a.modele, pre)
    opt = torch.optim.Adam([p for p in modele.parameters() if p.requires_grad], lr=1e-3)
    perte_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(0)
    meilleur = -1.0
    Path("resultats").mkdir(exist_ok=True)
    for ep in range(a.epochs):
        modele.train()
        if pre:
            modele.apply(lambda c: c.eval() if isinstance(c, nn.BatchNorm2d) else None)
        total = 0.0
        ordre = rng.permutation(len(xtr))
        for i in range(0, len(ordre), 32):
            idx = ordre[i:i + 32]
            # augmentation : luminosité et contraste aléatoires
            lot = [cv2.convertScaleAbs(xtr[j], alpha=rng.uniform(0.7, 1.3),
                                       beta=rng.uniform(-30, 30)) for j in idx]
            opt.zero_grad()
            perte = perte_fn(modele(en_tenseur(lot)), torch.tensor(ytr[idx], dtype=torch.long).to(APPAREIL))
            perte.backward()
            opt.step()
            total += perte.item() * len(idx)
        acc = (np.array(predire(modele, xva)) == yva).mean()
        print(f"époque {ep + 1}: perte={total / len(xtr):.3f} val_acc={acc:.3f}")
        if acc > meilleur:
            meilleur = acc
            torch.save({"nom": a.modele, "poids": modele.state_dict()}, "resultats/dl.pt")
    modele = charger_modele("resultats/dl.pt")
    t = time.perf_counter()
    pred = predire(modele, xte)
    ms = 1000 * (time.perf_counter() - t) / len(xte)
    m = metriques(yte, pred)
    afficher(a.modele, m, ms)
    sauver_resultat(f"dl_{a.modele}", m, ms)
