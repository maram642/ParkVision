# ParkVision — guide du code et de l’architecture

Ce document décrit l’implémentation actuelle de ParkVision : comment les données
sont préparées, comment les quatre moteurs estiment l’occupation des places et
comment l’application affiche les résultats. Il complète le guide d’installation
et de lancement du [README](../README.md).

## 1. Objectif et périmètre

ParkVision analyse une image ou une vidéo d’un parking filmé par une caméra fixe.
Le parking est décrit à l’avance par des polygones correspondant aux places.
Pour chaque place, l’application produit un état binaire :

| Valeur | Signification | Classe des jeux d’images |
|---|---|---|
| `0` | Place libre | `libre` |
| `1` | Place occupée | `occupee` |

Trois moteurs classifient séparément l’image de chaque place : une méthode
classique basée sur les contours, des modèles de machine learning et des réseaux
convolutifs pré-entraînés. Le quatrième moteur, YOLOv8, détecte des objets dans
l’image complète puis associe les boîtes aux places annotées.

Le projet est un prototype de démonstration et d’expérimentation : il n’inclut
pas de flux caméra réseau permanent, de base de données, ni de détection
automatique des limites du parking. Les données et modèles sont lus localement.

## 2. Vue d’ensemble

```text
Jeux d’images ──> préparation / découpage par date ──> train, val, test
                         │
                         ├── images de places ──> Classique / ML / CNN
                         └── annotations de boîtes ──> entraînement YOLO

Image ou vidéo importée
        │
        ├── configuration JSON des places
        │
        ├── Classique / ML / CNN
        │      └── redressement de chaque place ──> prédiction par place
        │
        └── YOLOv8
               └── détection sur l’image complète ──> association aux places
        │
        └── affichage des états, compteurs et disponibilité dans Streamlit
```

Le code applicatif se trouve dans `app.py` et `src/`. Les commandes sont à
lancer depuis le dossier `parkvision`, car les chemins de données et de poids
sont relatifs au dossier courant.

## 3. Organisation des fichiers

| Fichier | Responsabilité |
|---|---|
| `app.py` | Interface Streamlit, chargement des modèles, traitement des images/vidéos et affichage des statistiques. |
| `src/common.py` | Fonctions partagées : lecture de la configuration, prétraitement, découpe en places, stabilisation vidéo, métriques et rendu. |
| `src/classique.py` | Classification par densité de contours, avec seuil appris sur les données. |
| `src/ml.py` | Descripteurs HOG/LBP/couleur HSV et classifieurs KNN/SVM/Random Forest. |
| `src/dl.py` | Transfer learning avec ResNet18 ou EfficientNet-B0 via PyTorch et torchvision. |
| `src/yolo.py` | Détection YOLOv8, association des boîtes aux places, entraînement et évaluation mAP. |
| `src/preparer_donnees.py` | Conversion des données PKLot segmentées ou CNRPark-EXT au format de classification du projet. |
| `src/preparer_kaggle.py` | Conversion des annotations COCO PKLot vers des patches de classification et des étiquettes YOLO. |
| `src/annoter.py` | Outil OpenCV pour définir manuellement les polygones d’un parking. |
| `src/places_depuis_coco.py` | Génération d’une configuration de places à partir des boîtes COCO d’une image. |
| `src/demo_data.py` | Création d’un faux parking synthétique pour vérifier les pipelines. |
| `resultats/` | Modèles entraînés et métriques sauvegardées. Les jeux de données générés sont généralement placés dans `data/`. |
| `requirements.txt` | Dépendances Python du projet. |

## 4. Configuration géométrique des places

L’application a besoin d’un JSON qui décrit la résolution de l’image de
référence et quatre coins pour chacune des places :

```json
{
  "taille": [1920, 1080],
  "places": [
    [[100, 200], [220, 190], [235, 330], [110, 340]],
    [[240, 190], [360, 185], [375, 325], [255, 330]]
  ]
}
```

Les quatre points doivent suivre le contour de la place dans un ordre cohérent :
coin supérieur gauche, supérieur droit, inférieur droit, inférieur gauche. Les
coordonnées sont exprimées dans le repère de l’image dont la taille est
`taille`. Si la résolution de l’image analysée diffère, `common.decouper` et le
moteur YOLO redimensionnent l’image à la taille de référence.

Pour annoter une image fixe :

```text
python src/annoter.py mon_parking.jpg data/places.json
```

Cliquer quatre fois par place dans l’ordre autour de celle-ci. `u` annule un
point ou une place complète, `s` sauvegarde et `q` quitte sans sauvegarder. Si
l’image fait plus de 1280 pixels de large, l’outil la réduit avant annotation
et enregistre la taille réduite ; il faut donc conserver cette configuration
avec ce repère de coordonnées.

## 5. Fonctions partagées (`src/common.py`)

### Découpe des places

`decouper(image, config)` redimensionne d’abord l’image à la résolution de
référence, puis applique à chaque quadrilatère une transformation perspective
OpenCV. Chaque place devient un patch carré de `128 × 128` pixels. Cela ramène
les méthodes de classification à une entrée de taille fixe malgré la
perspective de la caméra.

### Prétraitement classique et ML

`pretraiter` convertit l’image BGR d’OpenCV en niveaux de gris, applique CLAHE
(égalisation adaptative du contraste), puis un flou gaussien `5 × 5` pour
atténuer le bruit. Cette fonction est utilisée par le moteur classique et les
descripteurs HOG/LBP. Le descripteur couleur HSV utilise l’image couleur.

### Stabilisation vidéo et recalage

`Stabilisateur` ne change l’état d’une place qu’après avoir reçu le même nouvel
état sur `n` prédictions consécutives. Cela réduit le scintillement des
prédictions ; le paramètre de l’interface est un nombre d’images **analysées**,
pas nécessairement un nombre d’images vidéo successives.

L’option « Stabiliser les mouvements de caméra (ORB) » appelle `recaler`. Ce
dernier détecte des points ORB, les apparie avec ceux de la première image,
estime une homographie avec RANSAC puis reprojette l’image courante. Si les
descripteurs, les correspondances ou l’homographie ne sont pas disponibles,
l’image est conservée sans recalage.

### Évaluation et rendu

`metriques` calcule l’accuracy, la précision, le rappel, le F1 et une matrice
de confusion ordonnée selon `[libre, occupee]`. Les classes positives pour
précision/rappel/F1 sont donc les places occupées (`1`).

`dessiner` affiche les contours des places en vert (libre) ou rouge (occupée),
leur numéro et le nombre de places libres. `sauver_resultat` ajoute les
métriques et le temps par place dans `resultats/resultats.json`.

## 6. Les quatre moteurs d’analyse

### 6.1 Méthode classique — `src/classique.py`

Cette méthode ne stocke pas de réseau neuronal ou d’arbre de décision. Elle
suppose qu’une voiture crée plus de contours qu’une place vide et compare une
mesure d’image à un seuil :

1. Prétraitement niveaux de gris + CLAHE + flou gaussien.
2. Calcul de la densité de pixels de contour avec l’une des méthodes :
   - **Canny** avec seuils 80 et 160 ;
   - **seuillage adaptatif gaussien**, suivi d’une ouverture morphologique
     `3 × 3`.
3. Exclusion d’une bordure de 10 pixels autour du patch, afin de moins tenir
   compte des marquages au sol.
4. Classement en occupé si la densité dépasse le seuil du modèle.

Le seuil est choisi parmi des quantiles des valeurs calculées sur `train`, en
maximisant l’accuracy de cet ensemble. Les variantes sont comparées sur `val` ;
la meilleure y est sauvegardée dans `resultats/classique.joblib`. Les métriques
sur `test` sont calculées et enregistrées pour chaque variante.

**Atouts :** rapide, simple à expliquer, peu coûteuse. **Limites :** ombres,
pluie, éclairage, marquages ou objets au sol peuvent perturber la densité des
contours.

### 6.2 Machine learning — `src/ml.py`

Le programme teste le produit de trois descripteurs et trois classifieurs,
soit neuf combinaisons :

| Descripteur | Idée |
|---|---|
| **HOG** | Histogrammes d’orientations de gradients sur l’image prétraitée redimensionnée en `64 × 64` ; décrit les formes et contours. |
| **LBP** | Motifs locaux de texture (`P=8`, `R=1`, `uniform`) ; un histogramme est calculé dans chacun des quatre quadrants pour conserver une information spatiale grossière. |
| **Couleur HSV** | Histogramme 3D HSV avec `8 × 4 × 4` cases, normalisé par le nombre de pixels. |

| Classifieur | Paramètres principaux |
|---|---|
| **KNN** | 5 voisins, précédé d’une standardisation. |
| **SVM** | SVC avec `C=10`, précédé d’une standardisation. |
| **Random Forest (RF)** | 200 arbres, graine aléatoire fixée à 0. |

Chaque modèle est entraîné sur `train`, évalué sur `val` pour sélectionner la
combinaison à conserver, puis testé sur `test`. Le pipeline gagnant est écrit
dans `resultats/ml.joblib`. Le temps mesuré comprend l’extraction du descripteur
et la classification.

### 6.3 Deep learning — `src/dl.py`

Le moteur CNN prend un patch couleur et utilise PyTorch/torchvision. Deux
architectures sont prises en charge :

- **ResNet18** (`resnet18`) ;
- **EfficientNet-B0** (`efficientnet_b0`).

Par défaut, les poids pré-entraînés ImageNet sont utilisés (ils peuvent être
téléchargés par torchvision). La tête de classification est remplacée par une
couche à deux sorties : libre et occupée. En transfer learning, les couches
pré-entraînées sont gelées et seule la nouvelle tête est optimisée. La
normalisation RGB suit les moyennes et écarts-types ImageNet. Pendant
l’entraînement, des variations aléatoires de luminosité et de contraste
servent d’augmentation.

L’optimiseur est Adam (`lr=1e-3`), la perte est `CrossEntropyLoss`, la taille de
lot est 32 et l’entraînement se fait sur CUDA si disponible, sinon sur CPU.
L’accuracy de validation sélectionne le meilleur état ; le checkpoint est
enregistré dans `resultats/dl.pt`. L’inférence traite les patches par lots de
64. L’option `--sans-preentrainement` sert à tester sans télécharger de poids,
mais ne correspond pas au transfer learning habituel.

### 6.4 Détection — YOLOv8 (`src/yolo.py`)

Contrairement aux classifieurs précédents, YOLO travaille sur l’image entière
et retourne des boîtes avec classes et scores de confiance. La fonction
`occupation` associe chaque boîte à une place :

1. Si le centre de la boîte est à l’intérieur d’une ou plusieurs places, la
   boîte est affectée à celle dont l’intersection avec elle est la plus grande.
2. Sinon, le rapport entre l’intersection boîte/place et l’aire de la boîte est
   calculé ; si le meilleur rapport atteint le seuil de recouvrement, la place
   correspondante est déclarée occupée.

Une place est occupée dès qu’au moins une boîte admissible lui est associée.
Pour le modèle COCO générique, les classes conservées sont voiture, moto, bus
et camion (identifiants COCO 2, 3, 5, 7). Pour un modèle personnalisé, le code
retient les classes dont le nom contient `occup`, `car`, `voiture` ou `vehic`.
Le modèle YOLO pré-entraîné par défaut peut manquer des véhicules dans une vue
plongeante ; un modèle entraîné avec des données de parking est souvent plus
adapté.

L’entraînement YOLO nécessite des annotations de boîtes au format YOLO et un
fichier `data.yaml`. L’évaluation affiche mAP@0.5 et mAP@0.5:0.95. La conversion
COCO fournie produit notamment des classes de places `space-empty` et
`space-occupied`, et non une segmentation pixel par pixel.

## 7. Interface et parcours d’une analyse (`app.py`)

1. Streamlit affiche les options : moteur, fichier JSON des places, poids YOLO
   si nécessaire, seuils YOLO, stabilisation et recalage.
2. L’application vérifie l’existence du fichier de poids et de la configuration
   des places. Si l’un manque, elle affiche un avertissement et arrête
   l’exécution de la page.
3. L’utilisateur importe un fichier JPG/PNG ou MP4/AVI.
4. Le moteur sélectionné est chargé une fois par ressource via
   `st.cache_resource`. Les modèles Classique, ML et CNN chargent leurs
   checkpoints depuis `resultats/`; YOLO charge le fichier de poids configuré.
5. Pour une image, OpenCV décode le fichier, le moteur produit un état par place
   et l’interface dessine le résultat, compte les places libres/occupées et
   calcule la disponibilité.
6. Pour une vidéo, le fichier importé est temporairement écrit sur disque,
   OpenCV lit les images et le modèle analyse une image sur cinq. L’option ORB
   peut aligner chaque image sur la première ; les prédictions passent ensuite
   par le stabilisateur. Image annotée, compteurs et progression sont mis à
   jour pendant la lecture. La vidéo et le fichier temporaire sont libérés à
   la fin.

Les moteurs non-YOLO reçoivent les patches obtenus en découpant chaque place.
YOLO reçoit l’image redimensionnée en entier. Pour une image fixe, le taux de
disponibilité correspond aux places libres divisées par le nombre total de
places.

## 8. Données, préparation et entraînement

### Format de classification

`common.charger_split` lit les images dans cette structure :

```text
data/dataset/
├── train/
│   ├── libre/
│   └── occupee/
├── val/
│   ├── libre/
│   └── occupee/
└── test/
    ├── libre/
    └── occupee/
```

Les images valides sont JPG/JPEG/PNG ; elles sont redimensionnées en `128 ×
128`. La limite `--limite` restreint le nombre maximal d’images par classe lors
du chargement. Les trois splits doivent contenir les deux classes.

`preparer_donnees.py` accepte PKLot segmenté ou CNRPark-EXT. Pour CNRPark, le
fichier de labels doit fournir sur chaque ligne un chemin relatif et une classe
(`0` libre, `1` occupée). Le script extrait une date au format `AAAA-MM-JJ`
du chemin, puis répartit les **dates entières** entre train, validation et
test. Cette séparation réduit le risque d’avoir dans les différents ensembles
des images presque identiques prises à des instants proches.

`preparer_kaggle.py` lit des annotations COCO PKLot et crée à la fois les
patches de classification et les images/étiquettes YOLO. Il limite les patches
par classe et par split (`--max`) et le nombre d’images YOLO
(`--max-images`). Les deux scripts utilisent une graine fixe pour rendre la
répartition reproductible. Il faut vérifier que les annotations et leurs noms
de classes correspondent au format attendu par le script choisi.

### Commandes principales

Depuis `parkvision` :

```text
# Générer les exemples synthétiques de démonstration
python src/demo_data.py

# Entraîner / comparer les modèles de classification sur la démo
python src/classique.py --data data/demo
python src/ml.py --data data/demo
python src/dl.py --data data/demo --epochs 2

# Lancer l’application
streamlit run app.py
```

Pour les vrais jeux de données, voir les commandes détaillées de téléchargement
et de conversion dans le [README](../README.md). Le programme YOLO propose les
actions `detecter`, `entrainer` et `evaluer` ; ses exemples d’usage sont
également indiqués dans ce README.

## 9. Résultats et interprétation

Pour les classifieurs, `resultats/resultats.json` contient accuracy, précision,
rappel, F1, matrice de confusion et millisecondes par place. Les poids retenus
sont `resultats/classique.joblib`, `resultats/ml.joblib` et `resultats/dl.pt`.
YOLO conserve ses résultats d’entraînement dans les répertoires créés par
Ultralytics.

Les métriques dépendent du jeu de données et du split utilisé ; les valeurs
présentes dans un fichier de résultats ne sont pas une garantie de performance
sur un autre parking. En particulier, `demo_data.py` génère des rectangles
synthétiques très faciles à distinguer : ses scores servent uniquement à
vérifier le fonctionnement technique et ne doivent pas être présentés comme
une évaluation réelle.

Pour une comparaison honnête, évaluer sur des jours ou un parking non vus à
l’entraînement, inspecter la matrice de confusion et les erreurs (ombres,
pluie, occlusions, changement de caméra), et préciser les données, la
configuration et les seuils employés. Les métriques de classification
évaluent l’état des places ; les mAP YOLO évaluent des détections de boîtes :
ce ne sont pas des mesures directement interchangeables.

## 10. Limites et pistes d’évolution

- La configuration des places est manuelle ou dérivée d’annotations existantes ;
  il n’y a pas de détection automatique du parking.
- Les performances sont sensibles à l’angle, au cadrage, aux changements de
  résolution et aux conditions d’éclairage.
- Le recalage ORB convient aux petits mouvements et peut échouer si l’image
  contient trop peu de points visuels distinctifs.
- L’analyse vidéo saute quatre images sur cinq : un changement très bref peut
  ne pas être observé.
- Le seuil de confiance et le recouvrement YOLO doivent être ajustés et validés
  sur le parking visé.
- U-Net ou une autre segmentation pourrait mieux isoler les véhicules, mais
  exige des masques annotés ; ce modèle n’est pas implémenté.
- Une caméra réellement mobile, plusieurs caméras, le suivi des véhicules,
  l’historique, une API et le déploiement ne font pas partie du code actuel.

## 11. Dépendances conceptuelles

- **OpenCV** : lecture/écriture d’images et vidéo, transformations
  géométriques, contours et primitives de vision.
- **NumPy** : tableaux et calculs numériques.
- **scikit-learn** : métriques, KNN, SVM, Random Forest et standardisation.
- **scikit-image** : extraction HOG et LBP.
- **PyTorch / torchvision** : entraînement et inférence des CNN.
- **Ultralytics** : YOLOv8 et ses outils d’entraînement/évaluation.
- **joblib** : sauvegarde/chargement des modèles sklearn.
- **Streamlit** : interface web locale.

Les versions installées doivent correspondre à `requirements.txt`. Le matériel
CUDA améliore généralement l’entraînement des CNN, mais l’inférence et
l’entraînement peuvent aussi fonctionner sur CPU, avec un temps d’exécution
plus élevé.
