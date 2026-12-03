# PlantCare-AI : partie modèle (Personne A)

## Résultats
- Modèle : MobileNetV2 (transfer learning + fine-tuning), augmentation de données
- Données : PlantVillage, 10 classes de tomate, images 128x128
- Accuracy test : **94,86 %** (macro F1 0,934)
- Point faible : Tomato___Early_blight (rappel 0,687)
- Seuil de confiance : **0,80** (couverture 92,7 %, précision 97,9 % sur le test)

## Contrat du modèle
- Fichier : `plantcare_mobilenetv2.keras` (fourni à part, non versionné)
- Entrée : image RGB **128x128, pixels bruts 0-255** (ne PAS diviser par 255)
- Sortie : softmax sur 10 classes, dans l'ordre de `class_names.json`
- Couches nommées : `rescale`, `mobilenetv2_base`, `head`
- Seuil : `CONF_THRESHOLD` dans `config.py`

## Pour Grad-CAM
Le prétraitement est dans la couche `rescale` (pas de preprocess_input) :

    rescale = model.get_layer("rescale")
    base = model.get_layer("mobilenetv2_base")
    head = model.get_layer("head")
    x = rescale(img[None, ...].astype("float32"))
    conv_out = base(x, training=False)
    preds = head(conv_out)

## Limites connues
- Entraîné sur des photos de laboratoire (fond uniforme) : performances
  possiblement plus faibles sur des photos au champ.
- Une image qui n'est pas une feuille de tomate peut recevoir une confiance élevée.
- 10 classes seulement (tomate).

## Reproduire
    pip install -r requirements.txt
    python train.py
    python threshold.py

## Intégration dans l'app existante (app/prediction.py)
Le nouveau modèle remplace l'ancien (EfficientNetB0, 224x224, 38 classes) :
- Chemin : models/plantcare_mobilenetv2.keras
- Taille d'entrée : 128x128 (au lieu de 224x224)
- Classes : les 10 de class_names.json (tomate), pas 38
- Prétraitement : pixels bruts 0-255, ne pas diviser par 255
- Vérifier que les noms de class_names.json correspondent aux clés de disease_info.py