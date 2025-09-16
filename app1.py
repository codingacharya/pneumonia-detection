import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
import pandas as pd
import io

# Load pretrained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("xray_model.h5")

model = load_model()
classes = ["Normal", "Pneumonia"]

st.title("🩻 Chest X-Ray Classification (Pneumonia Detection)")

uploaded_files = st.file_uploader(
    "Upload one or more Chest X-ray Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

def preprocess(img):
    img_resized = img.resize((224, 224))
    x = image.img_to_array(img_resized)
    x = np.expand_dims(x, axis=0) / 255.0
    return x

results = []

if uploaded_files:
    for file in uploaded_files:
        img = Image.open(file).convert("RGB")
        x = preprocess(img)

        preds = model.predict(x)
        pred_class = classes[np.argmax(preds)]
        confidence = np.max(preds) * 100

        # Store result
        results.append({
            "Filename": file.name,
            "Prediction": pred_class,
            "Normal_Prob": float(preds[0][0]),
            "Pneumonia_Prob": float(preds[0][1]),
            "Confidence (%)": round(confidence, 2)
        })

    # Convert results to DataFrame
    df = pd.DataFrame(results)

    st.subheader("📊 Prediction Results")
    st.dataframe(df, use_container_width=True)

    # Download CSV
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️ Download Results as CSV",
        data=csv_buffer.getvalue(),
        file_name="xray_predictions.csv",
        mime="text/csv"
    )
