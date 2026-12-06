import sys, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))              # pour importer config.py à la racine
from config import IMG_SIZE             # ex. (224, 224)

MODEL_PATH = ROOT / "models" / "plantcare_mobilenetv2.keras"
CLASSES_PATH = ROOT / "class_names.json"
REF_PATH = ROOT / "models" / "reference_stats.npz"

CONF_THRESHOLD = 0.60   # à aligner avec threshold.py de ton ami
MIN_MARGIN = 0.15       # écart minimum entre la 1re et la 2e prédiction
DOMAIN_OFFSET = 0.0     # augmente (ex. 0.05) pour rejeter plus d'images hors sujet


def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


def load_reference():
    """Charge les statistiques de référence, ou None si le fichier n'existe pas."""
    if not REF_PATH.exists():
        return None
    d = np.load(REF_PATH)
    return {"centroids": d["centroids"], "global_mean": d["global_mean"],
            "threshold": float(d["threshold"])}


def preprocess(image: Image.Image) -> np.ndarray:
    """Retourne (1, H, W, 3) en float32, valeurs 0-255 (le modèle fait le rescale)."""
    img = image.convert("RGB").resize(IMG_SIZE)
    return np.expand_dims(np.array(img, dtype="float32"), axis=0)


def get_features(model, batch: np.ndarray) -> np.ndarray:
    """Vecteurs de caractéristiques (N, 1280) : sortie de la base MobileNetV2 moyennée."""
    x = model.get_layer("rescale")(tf.convert_to_tensor(batch))
    f = model.get_layer("mobilenetv2_base")(x, training=False)
    return tf.reduce_mean(f, axis=(1, 2)).numpy()


def domain_check(model, image: Image.Image, ref):
    """Vérifie que l'image est proche des feuilles connues du modèle.
    Retourne (ok, score, seuil)."""
    f = get_features(model, preprocess(image))[0] - ref["global_mean"]
    f = f / (np.linalg.norm(f) + 1e-8)
    score = float((ref["centroids"] @ f).max())
    threshold = ref["threshold"] + DOMAIN_OFFSET
    return score >= threshold, score, threshold


def looks_like_leaf(image: Image.Image, min_ratio=0.15):
    """Heuristique : part de pixels verts / jaune-vert dans l'image."""
    hsv = np.array(image.convert("RGB").resize((128, 128)).convert("HSV"))
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]   # valeurs PIL de 0 à 255
    green = (h >= 30) & (h <= 110) & (s > 40) & (v > 40)
    ratio = float(green.mean())
    return ratio >= min_ratio, ratio


def predict_top3(model, class_names, image: Image.Image):
    batch = preprocess(image)
    probs = model.predict(batch, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    results = [(class_names[i], float(probs[i])) for i in top]

    margin = results[0][1] - results[1][1]
    is_confident = results[0][1] >= CONF_THRESHOLD and margin >= MIN_MARGIN
    return results, is_confident, int(top[0])


def pretty_name(raw: str):
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')"""
    plant, _, disease = raw.partition("___")
    return plant.replace("_", " "), disease.replace("_", " ")