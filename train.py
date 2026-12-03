import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MODEL_PATH
from data import get_datasets
from model import build_model

EPOCHS_P1 = 8          # tête seule
EPOCHS_P2 = 10         # fine-tuning
UNFREEZE_LAST = 50     # nombre de couches de la base à dégeler

train_ds, val_ds, test_ds, class_names = get_datasets()
model, base, head = build_model(len(class_names))

def compile_model(lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

def callbacks(path):
    return [
        tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True,
                                         monitor="val_accuracy"),
        tf.keras.callbacks.ModelCheckpoint(path, save_best_only=True,
                                           monitor="val_accuracy"),
    ]

# Phase 1 : entraîner uniquement la tête
print("\n=== PHASE 1 : tête seule ===")
compile_model(1e-3)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_P1,
          callbacks=callbacks("phase1.keras"))

# Phase 2 : fine-tuning des dernières couches (learning rate très petit)
print("\n=== PHASE 2 : fine-tuning ===")
base.trainable = True
for layer in base.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
compile_model(1e-4)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_P2,
          callbacks=callbacks(MODEL_PATH))

# Évaluation sur le jeu de test (jamais vu pendant l'entraînement)
print("\n=== ÉVALUATION TEST ===")
best = tf.keras.models.load_model(MODEL_PATH)
loss, acc = best.evaluate(test_ds, verbose=0)
print(f"Test accuracy : {acc:.4f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(best.predict(test_ds, verbose=0), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(9, 8))
plt.imshow(cm, cmap="Blues"); plt.colorbar()
plt.xticks(range(len(class_names)), range(len(class_names)))
plt.yticks(range(len(class_names)), [f"{i}: {c[:25]}" for i, c in enumerate(class_names)], fontsize=7)
plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title("Matrice de confusion")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
print("Matrice sauvegardée : confusion_matrix.png")