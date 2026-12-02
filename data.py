import json, random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from config import *

AUTOTUNE = tf.data.AUTOTUNE

def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img.set_shape((*IMG_SIZE, 3))
    return img, label

def make_ds(p, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((p, y))
    if training:
        ds = ds.shuffle(len(p), seed=SEED)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

def get_datasets():
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

    class_names = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    paths, labels = [], []
    for idx, cls in enumerate(class_names):
        for f in (DATA_DIR / cls).iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(str(f)); labels.append(idx)

    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    train_p, tmp_p, train_y, tmp_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    val_p, test_p, val_y, test_y = train_test_split(
        tmp_p, tmp_y, test_size=0.50, stratify=tmp_y, random_state=SEED)
    print(f"{len(class_names)} classes | train={len(train_p)} val={len(val_p)} test={len(test_p)}")

    return (make_ds(train_p, train_y, True), make_ds(val_p, val_y),
            make_ds(test_p, test_y), class_names)