import streamlit as st
import pandas as pd
import joblib
import re

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("hazard_product_classifier.pkl")

model = load_model()

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    return text

# App UI
st.set_page_config(page_title="Hazard & Product Classifier", page_icon="⚠️")
st.title("🧠 Hazard & Product Category Classifier")
st.write("Enter incident description below to predict its hazard type and associated product category.")

# User input
user_input = st.text_area("📄 Incident Description", height=200)

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(user_input)
        pred = model.predict([cleaned])[0]
        hazard, product = pred[0], pred[1]

        st.success("✅ Prediction Result")
        st.write(f"**Hazard Type:** `{hazard}`")
        st.write(f"**Product Category:** `{product}`")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ for competition use. [GitHub Repo](https://github.com/yourusername/yourrepo)")
