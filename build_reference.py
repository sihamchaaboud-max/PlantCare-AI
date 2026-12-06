"""Calcule les statistiques de référence (centroïdes de classes) pour détecter
les images hors du domaine du modèle. À lancer une seule fois :
    python build_reference.py
"""
import sys
import random
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
from inference import load_model_and_classes, get_features, IMG_SIZE, REF_PATH

DATA_DIR = ROOT / "data" / "raw"
N_PER_CLASS = 60        # images utilisées par classe
N_CALIB = 20            # dont images réservées au calibrage du seuil
PERCENTILE = 2          # seuil = 2e percentile des scores "normaux"
EXTS = {".jpg", ".jpeg", ".png"}


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def find_class_dir(data_dir: Path, name: str):
    for p in data_dir.rglob(name):
        if p.is_dir():
            return p
    return None


def load_batch(paths):
    arrs = [np.array(Image.open(p).convert("RGB").resize(IMG_SIZE), dtype="float32")
            for p in paths]
    return np.stack(arrs)


def main():
    model, class_names = load_model_and_classes()
    random.seed(42)

    fit_by_class, cal_all = {}, []
    for name in class_names:
        d = find_class_dir(DATA_DIR, name)
        if d is None:
            print(f"[!] Dossier introuvable pour la classe : {name}")
            continue
        files = [p for p in d.iterdir() if p.suffix.lower() in EXTS]
        random.shuffle(files)
        files = files[:N_PER_CLASS]
        if len(files) < 10:
            print(f"[!] Trop peu d'images pour {name} ({len(files)})")
            continue

        feats = get_features(model, load_batch(files))
        n_cal = min(N_CALIB, len(files) // 3)
        cal_all.append(feats[:n_cal])
        fit_by_class[name] = feats[n_cal:]
        print(f"OK {name} : {len(files)} images")

    if not fit_by_class:
        raise SystemExit("Aucune classe trouvée. Vérifie DATA_DIR.")

    # Moyenne globale (centrage) : rend la similarité cosinus plus discriminante
    global_mean = np.concatenate(list(fit_by_class.values())).mean(axis=0)
    centroids = np.stack([l2((f - global_mean).mean(axis=0)) for f in fit_by_class.values()])

    cal = l2(np.concatenate(cal_all) - global_mean)
    sims = (cal @ centroids.T).max(axis=1)
    threshold = float(np.percentile(sims, PERCENTILE))

    print(f"\nScores de calibrage : min={sims.min():.3f}  moyenne={sims.mean():.3f}")
    print(f"Seuil retenu (percentile {PERCENTILE}) : {threshold:.3f}")

    np.savez(REF_PATH, centroids=centroids, global_mean=global_mean, threshold=threshold)
    print(f"Sauvegardé dans {REF_PATH}")


if __name__ == "__main__":
    main()