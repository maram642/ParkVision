# ParkVision : parking intelligent

À partir d'une caméra fixe, indiquer si chaque place est **libre** ou **occupée**,
et comparer méthodes classiques, apprentissage automatique et apprentissage profond.

Pour une explication détaillée de l’architecture, des modèles, du format des
données et du parcours d’une analyse, consulter le [guide du code](docs/ARCHITECTURE.md).

## 1. Les fichiers

| Fichier | Rôle | Concepts du cours |
|---|---|---|
| `src/common.py` | prétraitement, découpage, métriques, stabilisation | gris, CLAHE, filtre gaussien, ORB, homographie |
| `src/annoter.py` | dessiner les places à la souris | zones d'intérêt |
| `src/demo_data.py` | faux parking pour tester le code | |
| `src/preparer_donnees.py` | convertir PKLot / CNRPark | séparation train/val/test |
| `src/classique.py` | méthodes sans apprentissage de modèle | Canny, seuillage adaptatif, ouverture |
| `src/ml.py` | 3 descripteurs x 3 classifieurs | HOG, LBP, histogramme HSV, KNN, SVM, RF |
| `src/dl.py` | classification par CNN | transfer learning ResNet18 / EfficientNet |
| `src/yolo.py` | détection des véhicules | YOLOv8, IoU, mAP |
| `app.py` | interface de démonstration | |

## 2. Installation (une fois)

Installer Python 3.10 ou plus récent et VS Code, puis ouvrir un terminal dans le dossier `parkvision` :

    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Mac / Linux)
    pip install -r requirements.txt

Toutes les commandes se lancent depuis le dossier `parkvision`.
Internet est nécessaire la première fois (poids de ResNet et de YOLO).

## 3. Étape A : tester avec la démo

    python src/demo_data.py
    python src/classique.py --data data/demo
    python src/ml.py --data data/demo
    python src/dl.py --data data/demo --epochs 2
    streamlit run app.py

Dans le tableau de bord, choisir le moteur et charger `data/parking_demo.jpg` ou
`data/parking_demo.mp4`. L’image affiche le statut de chaque place et les compteurs
de disponibilité ; pour les vidéos, une barre de progression et les compteurs se
mettent à jour pendant l’analyse.

**Attention :** ce parking est dessiné par ordinateur. Des scores proches de 100 % sont normaux
et ne doivent PAS figurer dans le rapport. YOLO ne reconnaît pas ces rectangles comme des voitures.

## 4. Étape B : les vraies données

Télécharger UN des deux jeux (vérifier ses conditions d'utilisation et le citer) :
- PKLot : https://web.inf.ufpr.br/vri/databases/parking-lot-database/ (environ 4,6 Go)
- CNRPark-EXT : http://cnrpark.it/ (patches d'environ 450 Mo + fichiers de labels)

Décompresser, puis :

    python src/preparer_donnees.py CHEMIN/PKLotSegmented data/dataset
    ou
    python src/preparer_donnees.py CHEMIN/PATCHES data/dataset --labels CHEMIN/all.txt

Chaque ligne du fichier de labels doit avoir la forme `chemin/image.jpg 0` (0 libre, 1 occupée),
avec un chemin relatif à `CHEMIN/PATCHES`.

Ensuite relancer les entraînements avec `--data data/dataset`
(ajouter `--limite 500` pour un premier essai rapide).
Sans carte graphique, `dl.py` peut être lent : utiliser Google Colab avec GPU.
Pour comparer un second CNN : `--modele efficientnet_b0`
(`resultats/dl.pt` garde le dernier modèle entraîné).

### Version Kaggle de PKLot (format COCO)
Pour https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset :

    python src/preparer_kaggle.py CHEMIN_DU_DOSSIER_DECOMPRESSE
    python src/classique.py --data data/dataset
    python src/ml.py --data data/dataset
    python src/dl.py --data data/dataset --epochs 5
    python src/yolo.py entrainer --data data/yolo/data.yaml --epochs 20
    python src/yolo.py evaluer --data data/yolo/data.yaml --poids CHEMIN/best.pt

Les places sont ici découpées avec des boîtes rectangulaires.

## 5. Étape C : votre propre parking

1. Filmer un parking avec un téléphone **fixe**, depuis un point haut (avec autorisation ;
   éviter visages et plaques lisibles).
2. Extraire une image, puis dessiner les places :
   `python src/annoter.py mon_parking.jpg data/places.json`
   (4 clics par place, `u` annule, `s` sauvegarde).
3. Dans l'interface, indiquer `data/places.json` comme fichier des places.

## 6. YOLOv8

Modèle pré-entraîné, sur une vraie photo :

    python src/yolo.py detecter --image mon_parking.jpg --places data/places.json

Une place est occupée si le centre d'un véhicule détecté tombe dedans.
En vue très plongeante, le modèle pré-entraîné peut manquer des voitures.

Pour mesurer IoU/mAP, il faut des images annotées avec des boîtes au format YOLO et un
fichier `data.yaml` (par exemple une version YOLO de PKLot sur Roboflow, ou vos annotations) :

    python src/yolo.py entrainer --data data.yaml --epochs 30
    python src/yolo.py evaluer --data data.yaml --poids runs/detect/train/weights/best.pt

(Le chemin exact de `best.pt` est affiché à la fin de l'entraînement.)

Dans l’application, le moteur YOLO utilise `yolov8n.pt` par défaut, un modèle générique
qui peut manquer les véhicules vus de haut. Après entraînement, saisir le chemin vers
`runs/detect/train/weights/best.pt` dans le réglage **Fichier de poids YOLO**. Ajuster
ensuite les seuils de confiance et de recouvrement sur des images annotées du parking visé.)

## 7. Évaluation et rapport

Les résultats sont dans `resultats/resultats.json`. Supprimer ce dossier avant de passer
de la démo aux vraies données. La méthode est choisie sur **val**, le score annoncé est sur **test**.

À mettre dans le rapport :
1. Problème et objectif
2. Données et séparation par date
3. Prétraitement
4. Les trois approches
5. Tableau : accuracy, précision, rappel, F1, temps par place
6. Matrices de confusion et exemples d'erreurs (ombres, pluie, occlusions)
7. Test sur un parking jamais vu
8. Limites et améliorations (U-Net pour segmenter les véhicules, détection automatique des places)

U-Net n'est pas inclus : il demande des masques annotés pixel par pixel.

## 8. Répartition et planning

| Semaine | Personne A | Personne B |
|---|---|---|
| 1 | installation, données | annotation des places |
| 2 | prétraitement | méthodes classiques |
| 3 | HOG/LBP + SVM/RF | ResNet / EfficientNet |
| 4 | tests de robustesse | YOLOv8 |
| 5 | comparaison | interface |
| 6 | rapport (ensemble) | présentation (ensemble) |

Chacun doit pouvoir expliquer tout le code à l'oral.
