import numpy as np
import tensorflow as tf
from config import MODEL_PATH
from data import get_datasets

_, val_ds, test_ds, class_names = get_datasets()
model = tf.keras.models.load_model(MODEL_PATH)

def predict_all(ds):
    probs = model.predict(ds, verbose=0)
    y_true = np.concatenate([y.numpy() for _, y in ds])
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    return conf, correct

val_conf, val_ok = predict_all(val_ds)
test_conf, test_ok = predict_all(test_ds)

print("\nSeuil | Couverture | Précision des prédictions acceptées")
print("------|------------|------------------------------------")
for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    m = val_conf >= t
    print(f" {t:.2f} |   {m.mean():6.1%}   |  {val_ok[m].mean():.1%}")

print("\nConfiance moyenne : prédictions justes = %.3f | fausses = %.3f"
      % (val_conf[val_ok].mean(), val_conf[~val_ok].mean()))

# Vérification finale sur le test avec un seuil choisi
T = 0.80
m = test_conf >= T
print(f"\n[TEST] seuil {T}: couverture {m.mean():.1%}, précision acceptées {test_ok[m].mean():.1%}")