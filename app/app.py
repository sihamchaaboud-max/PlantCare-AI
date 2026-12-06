import streamlit as st
from PIL import Image

from inference import (load_model_and_classes, load_reference, predict_top3,
                       preprocess, looks_like_leaf, domain_check, pretty_name,
                       CONF_THRESHOLD)
from gradcam import make_gradcam, overlay_heatmap
from disease_info import DISEASE_INFO

# Page configuration
st.set_page_config(page_title="PlantCare AI", page_icon="🌿", layout="centered")


@st.cache_resource
def get_model():
    return load_model_and_classes()


@st.cache_resource
def get_reference():
    return load_reference()


model, class_names = get_model()
reference = get_reference()
supported_plants = sorted({pretty_name(c)[0] for c in class_names})

# Header
st.title("🌿 PlantCare AI")
st.subheader("Plant Disease Detection Using Deep Learning")
st.write("""
Upload or capture an image of a plant leaf, and the AI model will predict
the disease affecting the plant.
""")

st.info(
    "📌 **Supported Plants**\n\n"
    + "\n".join(f"• {p}" for p in supported_plants)
    + "\n\n⚠️ This model only knows the plants listed above. A leaf from another "
      "plant may still receive a wrong diagnosis with a high confidence score. "
      "Please provide a clear photo of a single leaf on a plain background."
)

st.divider()

# Image source: upload or camera
source = st.radio("Image source", ["📤 Upload", "📷 Camera"], horizontal=True)

if source == "📤 Upload":
    file = st.file_uploader("📤 Upload a Leaf Image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("📷 Take a photo of the leaf")

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Leaf image", use_container_width=True)

    if st.button("🔍 Predict Disease"):

        # Garde-fou 1 : l'image est-elle verte comme une feuille ?
        leaf_ok, green_ratio = looks_like_leaf(image)
        if not leaf_ok:
            st.error(
                "🚫 This image does not look like a leaf "
                f"({green_ratio * 100:.0f}% green pixels). "
                "Please upload a clear photo of a leaf."
            )
            st.stop()

        # Garde-fou 2 : l'image est-elle proche des feuilles connues du modèle ?
        if reference is not None:
            in_domain, score, thr = domain_check(model, image, reference)
            if not in_domain:
                st.error(
                    "🚫 This leaf does not look like one of the plants this model "
                    f"knows ({', '.join(supported_plants)}). The diagnosis would be "
                    "unreliable, so no prediction is shown."
                )
                st.caption(f"Similarity score: {score:.3f} (required: {thr:.3f})")
                st.stop()

        with st.spinner("Analyzing the leaf..."):
            top3, is_confident, idx = predict_top3(model, class_names, image)
            heatmap = make_gradcam(model, preprocess(image), idx)

        class_name, prob = top3[0]
        plant, disease = pretty_name(class_name)

        # Result + confidence alert
        st.subheader("🌿 Prediction Results")
        if is_confident:
            st.success("Prediction completed!")
        else:
            st.warning(
                f"⚠️ Low confidence (below {CONF_THRESHOLD * 100:.0f}% or too close "
                "to another class). The result may be wrong. Try a sharper photo "
                "of a single leaf on a plain background."
            )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### 🌿 Plant")
            st.write(plant)
        with col2:
            st.markdown("##### 📊 Confidence")
            st.write(f"{prob * 100:.2f}%")

        st.markdown("##### 🦠 Disease")
        st.write(disease)

        if reference is not None:
            st.caption(f"Domain similarity: {score:.3f} (threshold {thr:.3f})")

        # Top-3
        st.subheader("🏆 Top 3 Predictions")
        for name, p in top3:
            pl, ds = pretty_name(name)
            st.progress(min(int(p * 100), 100), text=f"{pl}: {ds}  ({p * 100:.1f}%)")

        # Grad-CAM
        st.subheader("🔥 Where the model looked")
        c1, c2 = st.columns(2)
        c1.image(image, caption="Original", use_container_width=True)
        c2.image(overlay_heatmap(image, heatmap),
                 caption="Grad-CAM heatmap", use_container_width=True)
        st.caption("Red areas had the strongest influence on the prediction.")

        # Disease information (only when the result is reliable)
        info = DISEASE_INFO.get(class_name)
        if info and is_confident:
            st.divider()
            tab1, tab2, tab3 = st.tabs(
                ["📝 Description", "⚠️ Symptoms", "🌱 Prevention"]
            )
            with tab1:
                st.write(info["description"])
            with tab2:
                for symptom in info["symptoms"]:
                    st.write(f"• {symptom}")
            with tab3:
                for tip in info["prevention"]:
                    st.write(f"• {tip}")
        elif not info:
            st.caption("No detailed information available for this class yet.")