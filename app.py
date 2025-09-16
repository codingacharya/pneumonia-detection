import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
import matplotlib.pyplot as plt
import io

# Load pretrained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("xray_model.h5")
    return model

model = load_model()
classes = ["Normal", "Pneumonia"]

st.title("🩻 Chest X-Ray Classification (Pneumonia Detection)")

uploaded_file = st.file_uploader("Upload a Chest X-ray Image", type=["jpg", "jpeg", "png"])

# Function: Grad-CAM
def get_gradcam(model, img_array, layer_name="Conv_1"):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, np.argmax(predictions[0])]
    grads = tape.gradient(loss, conv_outputs)[0]
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
    return heatmap

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded X-Ray", use_container_width=True)

    # Preprocess image
    img_resized = img.resize((224, 224))
    x = image.img_to_array(img_resized)
    x = np.expand_dims(x, axis=0) / 255.0

    # Predict
    preds = model.predict(x)
    pred_class = classes[np.argmax(preds)]
    confidence = np.max(preds) * 100

    st.subheader(f"🔍 Prediction: {pred_class}")
    st.write(f"Confidence: {confidence:.2f}%")

    # Show confidence chart
    st.bar_chart({classes[0]: preds[0][0], classes[1]: preds[0][1]})

    # Grad-CAM Visualization
    st.subheader("🧠 Explainability (Grad-CAM)")
    heatmap = get_gradcam(model, x)

    heatmap = np.uint8(255 * heatmap)
    heatmap = Image.fromarray(heatmap).resize((img.size[0], img.size[1]))
    heatmap = np.array(heatmap)

    # Overlay heatmap on image
    fig, ax = plt.subplots()
    ax.imshow(img, alpha=0.7)
    ax.imshow(heatmap, cmap='jet', alpha=0.3)
    ax.axis("off")
    st.pyplot(fig)






