from pathlib import Path

DATA_DIR = Path("data/PlantVillage-Dataset/raw/color")
IMG_SIZE = (128, 128)      # passer à (224, 224) si un GPU est disponible
BATCH_SIZE = 32
SEED = 42
CONF_THRESHOLD = 0.80      
MODEL_PATH = "models/plantcare_mobilenetv2.keras"
CLASS_NAMES_PATH = "class_names.json"