# 🌿 PlantCare AI

An AI-powered web application for detecting tomato leaf diseases using Deep Learning. Users can upload or capture a leaf image to identify the disease, see the top predictions with their confidence, visualize where the model looked (Grad-CAM), and read disease descriptions, symptoms and prevention tips.

> This project extends the original [PlantCare AI](https://github.com/Anshika-Gangwar/PlantCare-AI) by Anshika Gangwar (course assignment: improve an existing project).

---

## 📌 Project Overview

Plant diseases significantly impact crop quality and agricultural productivity. Early detection helps growers take timely action to reduce crop losses.

**PlantCare AI** is built with **TensorFlow/Keras** and **Streamlit**. The model is a **MobileNetV2** (transfer learning) trained on the **PlantVillage** dataset.

---

## 🛠️ Our Contributions

The work was split between two people.

### Person A: Model
- Transfer learning with MobileNetV2
- Data augmentation (flip, rotation, zoom, contrast, brightness)
- Confidence threshold selection (`threshold.py`)
- Before/after metrics comparison (see Model Performance)

### Person B: Application and explainability
| Improvement | Before | After |
|---|---|---|
| Image source | Upload only | Upload or camera |
| Result | Single prediction | Top-3 predictions with probabilities |
| Reliability | No warning | Low-confidence alert (threshold + gap between top classes) |
| Explainability | None | Grad-CAM heatmap |
| Out-of-domain images | A wrong diagnosis with high confidence | Rejected by a domain check |
| Disease information | Always shown | Tabs, shown only when the result is reliable |
| Supported plants list | Hard-coded | Generated from `class_names.json` |

#### Out-of-domain detection
The model only knows 10 tomato classes. Without a safeguard, a leaf from another plant can receive a wrong diagnosis with very high confidence (98.9 % observed on a non-tomato leaf). Two safeguards were added:

1. **Green-pixel check**: rejects images that are clearly not leaf-like.
2. **Feature-space similarity**: `build_reference.py` computes the centroid of each class from MobileNetV2 features. At inference, the image is rejected if its cosine similarity to the closest centroid is below a calibrated threshold (`DOMAIN_OFFSET` in `app/inference.py` fine-tunes it).

---

## ✨ Features

- 🌿 Tomato leaf disease detection
- 📷 Image upload or camera capture
- 🏆 Top-3 predictions with confidence
- ⚠️ Low-confidence and out-of-domain alerts
- 🔥 Grad-CAM heatmap
- 📖 Disease description, symptoms and prevention tips
- 🎨 Clean Streamlit interface

---

## 🌱 Supported Plants and Classes

The current model supports **tomato** only, with **10 classes**:

- Bacterial spot
- Early blight
- Late blight
- Leaf mold
- Septoria leaf spot
- Spider mites (two-spotted spider mite)
- Target spot
- Tomato yellow leaf curl virus
- Tomato mosaic virus
- Healthy

> **Note**
> Leaves from other plants are outside the model's knowledge. The app tries to reject them, but no heuristic is perfect.

---

## 🧠 Model Information

| Item | Details |
|------|---------|
| Architecture | MobileNetV2 (ImageNet weights) + GlobalAveragePooling + Dropout + Dense |
| Framework | TensorFlow / Keras |
| Input size | Defined by `IMG_SIZE` in `config.py` |
| Preprocessing | Built into the model (`Rescaling` layer: 0-255 → [-1, 1]) |
| Dataset | PlantVillage (tomato classes) |
| Output | Plant name, disease name, confidence score |

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Baseline CNN | [..] | [..] | [..] | [..] |
| MobileNetV2 + augmentation | [..] | [..] | [..] | [..] |

Detailed reports are in `reports/evaluation/`, and the confusion matrix is in `confusion_matrix.png`.

---

## 📂 Project Structure

```text
PlantCare-AI/
│
├── app/
│   ├── app.py              # Streamlit interface
│   ├── inference.py        # Preprocessing, top-3, confidence, domain check
│   ├── gradcam.py          # Grad-CAM heatmap
│   └── disease_info.py     # Descriptions, symptoms, prevention
│
├── models/
│   ├── best_model.keras
│   ├── plantcare_mobilenetv2.keras
│   └── reference_stats.npz # Out-of-domain reference statistics
│
├── notebooks/
├── reports/
├── assets/screenshots/
├── data/                   # raw/ and processed/ are not versioned
│
├── config.py
├── data.py
├── model.py
├── train.py
├── threshold.py
├── build_reference.py
├── class_names.json
├── requirements.txt
└── README.md
```

> **Note**
> `data/raw`, `data/processed` and `.venv/` are excluded from the repository by `.gitignore`. Download the dataset separately and create your own virtual environment.

---

## 🚀 Installation

Python 3.12 is recommended.

```bash
git clone https://github.com/sihamchaaboud-max/PlantCare-AI.git
cd PlantCare-AI
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Build the out-of-domain reference (once)

Put the 10 tomato class folders (PlantVillage, color version) in `data/raw/`, then run:

```bash
python build_reference.py
```

This creates `models/reference_stats.npz`. Without this file, the app still works but skips the domain check.

---

## ▶️ Run the Application

```bash
python -m streamlit run app/app.py
```

The application opens in your default web browser.

---

## 📸 Application Screenshots

### 🏠 Home Page
![Home Page](assets/screenshots/home.png)
![Home Page](assets/screenshots/home1.png)
### 📷 Camera / Upload
![Camera](assets/screenshots/camera.png)

### 🔍 Prediction and Top-3
![Prediction Results](assets/screenshots/result-top3.png)

### 🔥 Grad-CAM
![Grad-CAM](assets/screenshots/gradcam.png)

### ⚠️ Low-Confidence Alert
![Low confidence](assets/screenshots/low-confidence.png)

### 🚫 Out-of-Domain Image Rejected
![Out of domain](assets/screenshots/out-of-domain.png)

### 📖 Disease Information
![Disease Information](assets/screenshots/disease-info.png)
![Disease Information](assets/screenshots/disease-info1.png)
![Disease Information](assets/screenshots/disease-info2.png)

---

## 🖼️ Sample Prediction

| Plant | Disease | Confidence |
|--------|----------|------------|
| Tomato | Early Blight | 75.64% |

---

## ⚠️ Known Limitations

- The model only knows 10 tomato classes.
- The safeguards (green-pixel check, similarity threshold) are heuristics: unusual photos (background, lighting) may be rejected, and some non-tomato images may pass.
- A cleaner solution would be a dedicated "Not a leaf / Other" class trained in the model.

---

## 🔮 Future Improvements

- Add a "Not a leaf / Other" class to the model
- Support more plant species (the full 38 PlantVillage classes)
- Multi-language support
- Batch prediction and downloadable report
- Mobile application

---

## 👥 Authors
- **[cherradi salma]**: model (transfer learning, augmentation, threshold)
- **[chaaboud siham]**: application and explainability (Grad-CAM, top-3, camera, domain check)

---

## ⭐ Acknowledgements

- PlantVillage Dataset
- TensorFlow
- Streamlit
- Open Source Community