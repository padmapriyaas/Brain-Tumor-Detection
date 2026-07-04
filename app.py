import streamlit as st
import pickle
import numpy as np
from PIL import Image

# Load Saved Files
model = pickle.load(open("brain_tumor_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
pca = pickle.load(open("pca.pkl", "rb"))

# Class Names
class_names = ["glioma", "meningioma", "notumor", "pituitary"]

# Title
st.title("Brain Tumor Detection System")

st.write(
    "Upload an MRI brain scan image to detect the presence of a brain tumor."
)

# Upload Image
uploaded_file = st.file_uploader(
    " Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display Image
    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded MRI Image",
        use_container_width=True
    )

    # Preprocessing (same as training)
    img = image.convert("RGB")
    img = img.resize((64, 64))

    img = np.array(img)
    img = img.flatten().reshape(1, -1)

    img = scaler.transform(img)
    img = pca.transform(img)

    # Prediction
    prediction = model.predict(img)[0]

    result = class_names[prediction]

    # Confidence Score
    try:
        probabilities = model.predict_proba(img)
        confidence = np.max(probabilities) * 100
    except:
        confidence = None

    st.markdown("---")

    # Result Display
    if result == "notumor":

        st.success("✅ No Brain Tumor Detected")

        st.write(
            "The MRI scan does not indicate the presence of a brain tumor."
        )

        if confidence:
            st.write(f"### Confidence Score: {confidence:.2f}%")


    else:

        st.error("⚠️ Brain Tumor Detected")

        st.write(
            "The MRI scan indicates the presence of a brain tumor."
        )

        st.write(f"### Tumor Type: {result.upper()}")

        if confidence:
            st.write(f"### Confidence Score: {confidence:.2f}%")