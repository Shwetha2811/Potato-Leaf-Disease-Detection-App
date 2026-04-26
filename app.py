import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ================= LOAD MODEL =================
model = tf.keras.models.load_model("potato_model.keras")

# Class names (same order as training)
class_names = ['Early Blight', 'Late Blight', 'Healthy']

# ================= STREAMLIT UI =================
st.title("🥔 Potato Leaf Disease Detection")

st.write("Upload a potato leaf image to predict the disease.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    confidence = np.max(prediction)
    predicted_class = class_names[np.argmax(prediction)]

    # Output
    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}")