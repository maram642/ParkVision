"""Interface : streamlit run app.py"""
import sys
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="ParkVision | Smart parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

sys.path.insert(0, str(Path(__file__).parent / "src"))
import classique
import ml
from common import Stabilisateur, decouper, dessiner, lire_places, recaler


@st.cache_resource
def charger(methode, date_fichier, chemin_yolo):
    if methode == "Classique":
        m = joblib.load("resultats/classique.joblib")
        return lambda img, cfg: classique.predire(m, decouper(img, cfg))
    if methode == "ML":
        m = joblib.load("resultats/ml.joblib")
        return lambda img, cfg: ml.predire(m, decouper(img, cfg))
    if methode == "ResNet / EfficientNet":
        import dl
        m = dl.charger_modele("resultats/dl.pt")
        return lambda img, cfg: dl.predire(m, decouper(img, cfg))
    from ultralytics import YOLO
    return YOLO(chemin_yolo)


FICHIERS = {
    "Classique": "resultats/classique.joblib",
    "ML": "resultats/ml.joblib",
    "ResNet / EfficientNet": "resultats/dl.pt",
    "YOLOv8": None,
}
CONFIGURATION_PAR_DEFAUT = (
    "data/places_demo.json"
    if Path("data/places_demo.json").exists()
    else "data/places.json"
)
POIDS_YOLO_PAR_DEFAUT = "yolov8n.pt"

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(0, 224, 190, .10), transparent 34%),
            radial-gradient(ellipse at 0% 40%, rgba(56, 117, 255, .09), transparent 32%),
            #080d18;
        color: #e8eef8;
    }
    header[data-testid="stHeader"] {
        background: rgba(8, 13, 24, .9);
    }
    [data-testid="stToolbar"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1625 0%, #0a101c 100%);
        border-right: 1px solid rgba(148, 171, 205, .14);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #a7b5ca;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .eyebrow {
        color: #51e4c2;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .18em;
        text-transform: uppercase;
    }
    .hero-title {
        color: #f3f7ff;
        font-size: clamp(2.2rem, 5vw, 3.6rem);
        font-weight: 750;
        letter-spacing: -.055em;
        line-height: 1.06;
        margin: .45rem 0 .65rem;
    }
    .hero-copy {
        color: #9eacc2;
        font-size: 1.02rem;
        max-width: 700px;
    }
    .section-label {
        color: #dce7f6;
        font-size: 1.05rem;
        font-weight: 650;
        margin: .6rem 0 .25rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(20, 33, 52, .9), rgba(13, 23, 38, .82));
        border: 1px solid rgba(128, 160, 197, .17);
        border-radius: 14px;
        padding: 18px 20px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #95a8c1;
    }
    div[data-testid="stMetricValue"] {
        color: #f2f7ff;
    }
    [data-testid="stFileUploader"] section {
        background: rgba(15, 27, 44, .7);
        border: 1px dashed rgba(81, 228, 194, .42);
        border-radius: 16px;
    }
    .stAlert {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🅿️ ParkVision")
    st.caption("CENTRE DE CONTRÔLE · VISION IA")
    st.divider()
    st.markdown("### Configuration")
    methode = st.selectbox("Moteur d’analyse", list(FICHIERS))
    chemin_places = st.text_input("Configuration des places", CONFIGURATION_PAR_DEFAUT)
    st.caption("Le fichier JSON contient les coordonnées des places du parking.")

    chemin_yolo = POIDS_YOLO_PAR_DEFAUT
    confiance_yolo = 0.25
    recouvrement_yolo = 0.25
    if methode == "YOLOv8":
        st.markdown("### Réglages YOLO")
        chemin_yolo = st.text_input("Fichier de poids YOLO", POIDS_YOLO_PAR_DEFAUT)
        confiance_yolo = st.slider(
            "Confiance minimale",
            min_value=0.05,
            max_value=0.9,
            value=0.25,
            step=0.05,
            help="Augmenter ce seuil réduit les fausses détections, mais peut manquer des véhicules.",
        )
        recouvrement_yolo = st.slider(
            "Recouvrement minimal avec une place",
            min_value=0.05,
            max_value=0.8,
            value=0.25,
            step=0.05,
            help="Seuil utilisé quand le centre de la boîte ne tombe dans aucune place.",
        )

    st.markdown("### Vidéo")
    n_stable = st.slider("Images concordantes avant changement", 1, 10, 3)
    aligner = st.checkbox("Stabiliser les mouvements de caméra (ORB)")
    st.divider()
    st.caption("Les analyses sont exécutées localement avec les modèles du projet.")

st.markdown('<div class="eyebrow">PARKVISION · SMART PARKING</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Une vue claire de<br>votre parking.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-copy">Analysez une image ou une vidéo pour visualiser en temps réel '
    'les places libres et occupées.</div>',
    unsafe_allow_html=True,
)
st.write("")

modele_requis = FICHIERS[methode] or chemin_yolo
if modele_requis and not Path(modele_requis).exists():
    st.warning(f"Poids du modèle introuvables : {modele_requis}")
    st.stop()
if not Path(chemin_places).exists():
    st.warning("Configuration des places introuvable. Vérifiez le chemin dans le panneau latéral.")
    st.stop()

col_upload, col_info = st.columns([1.7, 1], gap="large")
with col_upload:
    st.markdown('<div class="section-label">Source à analyser</div>', unsafe_allow_html=True)
    fichier = st.file_uploader(
        "Importez une image ou une vidéo",
        type=["jpg", "jpeg", "png", "mp4", "avi"],
        help="Formats acceptés : JPG, PNG, MP4 et AVI.",
        label_visibility="collapsed",
    )
with col_info:
    st.markdown('<div class="section-label">Moteur sélectionné</div>', unsafe_allow_html=True)
    st.info(f"**{methode}**\n\nLes résultats sont affichés sur l’image avec le statut de chaque place.")
    if methode == "Classique":
        st.warning(
            "La méthode classique se base sur les contours : les ombres, la pluie et "
            "les changements de luminosité peuvent modifier ses prédictions."
        )
    elif methode == "YOLOv8" and chemin_yolo == POIDS_YOLO_PAR_DEFAUT:
        st.warning(
            "YOLOv8n est un modèle générique (COCO) : il peut manquer des voitures "
            "dans une vue plongeante. Pour de meilleurs résultats, entraînez vos poids "
            "sur les données de parking et indiquez le fichier best.pt dans le panneau latéral."
        )

if fichier is None:
    st.markdown("")
    st.info("Ajoutez une image ou une vidéo pour lancer l’analyse du parking.")
    st.stop()

config = lire_places(chemin_places)
with st.spinner(f"Chargement du moteur {methode}…"):
    modele = charger(methode, Path(modele_requis).stat().st_mtime, chemin_yolo)
if methode == "YOLOv8":
    import yolo
    predire = lambda img, cfg: yolo.predire_image(
        modele,
        img,
        cfg,
        conf=confiance_yolo,
        recouvrement_min=recouvrement_yolo,
    )
else:
    predire = modele

st.divider()
st.markdown('<div class="section-label">Résultat de l’analyse</div>', unsafe_allow_html=True)

if fichier.name.lower().endswith((".mp4", ".avi")):
    with tempfile.NamedTemporaryFile(suffix=Path(fichier.name).suffix, delete=False) as tmp:
        tmp.write(fichier.getvalue())
        chemin_temp = Path(tmp.name)

    video = cv2.VideoCapture(str(chemin_temp))
    zone_image = st.empty()
    zone_stats = st.empty()
    barre_progression = st.progress(0, text="Préparation de la vidéo…")
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    stabilisateur = Stabilisateur(n_stable)
    reference, index_frame, nombre_analyse = None, 0, 0
    etats = None

    try:
        while True:
            ok, image = video.read()
            if not ok:
                break
            if index_frame % 5 == 0:
                if reference is None:
                    reference = image.copy()
                if aligner:
                    image = recaler(image, reference)
                etats = stabilisateur.maj(predire(image, config))
                nombre_analyse += 1
                zone_image.image(dessiner(image, config, etats), channels="BGR", use_container_width=True)
                libres = len(etats) - sum(etats)
                with zone_stats.container():
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Places libres", f"{libres} / {len(etats)}")
                    m2.metric("Places occupées", sum(etats))
                    m3.metric("Images analysées", nombre_analyse)
                if total_frames > 0:
                    progression = min(index_frame / total_frames, 1.0)
                    barre_progression.progress(progression, text=f"Analyse vidéo · {progression:.0%}")
            index_frame += 1
    finally:
        video.release()
        chemin_temp.unlink(missing_ok=True)

    if etats is None:
        st.error("Impossible de lire cette vidéo. Vérifiez le fichier puis réessayez.")
    else:
        barre_progression.progress(1.0, text="Analyse terminée")
        st.success(f"Analyse terminée · {nombre_analyse} images traitées")
else:
    image = cv2.imdecode(np.frombuffer(fichier.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Impossible de lire cette image. Vérifiez le fichier puis réessayez.")
        st.stop()

    etats = predire(image, config)
    libres = len(etats) - sum(etats)
    occupes = sum(etats)
    taux = libres / len(etats) if etats else 0

    resultat_col, stats_col = st.columns([1.6, 1], gap="large")
    with resultat_col:
        st.image(dessiner(image, config, etats), channels="BGR", use_container_width=True)
    with stats_col:
        st.markdown("#### État du parking")
        m1, m2 = st.columns(2)
        m1.metric("Places libres", f"{libres} / {len(etats)}")
        m2.metric("Occupées", occupes)
        st.metric("Disponibilité", f"{taux:.0%}")
        if taux >= 0.5:
            st.success("Bonne disponibilité — plusieurs places sont libres.")
        elif taux > 0:
            st.warning("Disponibilité limitée — peu de places restent libres.")
        else:
            st.error("Parking complet — aucune place libre détectée.")
