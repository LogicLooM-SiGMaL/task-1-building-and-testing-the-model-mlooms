import streamlit as st
import joblib
import re

# Load model
model = joblib.load("hazard_product_classifier.pkl")

# Preprocess text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    return text

# Streamlit UI
st.title("Hazard Category Predictor")

user_input = st.text_area("Enter incident description")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    prediction = model.predict([cleaned])
    hazard = prediction[0][0]
    product = prediction[0][1]
    
    st.success(f"Hazard Type: **{hazard}**")
    st.info(f"Product Category: **{product}**")
