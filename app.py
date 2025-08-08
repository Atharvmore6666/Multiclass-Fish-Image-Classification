import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import pandas as pd

# -----------------------
# Page Config
# -----------------------
st.set_page_config(
    page_title="🐟 Fish Species Classifier",
    page_icon="🐠",
    layout="wide"
)

# -----------------------
# Custom CSS Styling
# -----------------------
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to bottom right, #e0f7fa, #ffffff);
    }
    .title {
        font-size: 36px;
        color: #00796b;
        text-align: center;
        font-weight: bold;
    }
    .subtitle {
        font-size: 20px;
        text-align: center;
        color: #004d40;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------
# Load Model
# -----------------------
@st.cache_resource
def load_fish_model():
    model = load_model("mobilenet_fish_model_optimized.h5")
    return model

model = load_fish_model()

# -----------------------
# Class Labels
# -----------------------
CLASS_NAMES = [
    'animal fish',
    'animal fish bass',
    'fish sea_food black_sea_sprat',
    'fish sea_food gilt_head_bream',
    'fish sea_food hourse_mackerel',
    'fish sea_food red_mullet',
    'fish sea_food red_sea_bream',
    'fish sea_food sea_bass',
    'fish sea_food shrimp',
    'fish sea_food striped_red_mullet',
    'fish sea_food trout'
]

# -----------------------
# Sidebar
# -----------------------
st.sidebar.header("🐠 About This App")
st.sidebar.write("""
This app uses **MobileNetV2** (optimized)  
to classify fish species from uploaded images.  
Upload your image and get instant predictions.
""")
st.sidebar.info("💡 Tip: Use clear, high-quality images for better results.")

# -----------------------
# Main Title
# -----------------------
st.markdown('<div class="title">🐟 Multiclass Fish Image Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Deep Learning Model powered by MobileNetV2</div>', unsafe_allow_html=True)
st.write("---")

# -----------------------
# Image Upload
# -----------------------
uploaded_file = st.file_uploader("📤 Upload a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show image in the center
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

    # -----------------------
    # Preprocess Image
    # -----------------------
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # -----------------------
    # Predict
    # -----------------------
    preds = model.predict(img_array)
    pred_class = np.argmax(preds, axis=1)[0]
    confidence = np.max(preds) * 100

    # Display Prediction
    st.success(f"✅ **Prediction:** {CLASS_NAMES[pred_class]}")
    st.info(f"🎯 Confidence: **{confidence:.2f}%**")

    # -----------------------
    # Probability Chart
    # -----------------------
    st.subheader("📊 Class Probabilities")
    prob_df = pd.DataFrame({
        "Fish Species": CLASS_NAMES,
        "Probability (%)": preds[0] * 100
    }).sort_values(by="Probability (%)", ascending=False)

    st.bar_chart(prob_df.set_index("Fish Species"))

    # Show raw table too
    with st.expander("🔍 See detailed probabilities"):
        st.dataframe(prob_df.style.format({"Probability (%)": "{:.2f}"}))
else:
    st.warning("⬆️ Please upload an image to get started.")
