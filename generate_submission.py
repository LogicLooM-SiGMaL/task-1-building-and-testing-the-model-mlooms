import pandas as pd
import joblib
import re

# Load test data
df_test = pd.read_csv("Hazards_UNLABELLED_TEST.csv")

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    return text

df_test['clean_text'] = df_test['text'].apply(clean_text)

# Load model
model = joblib.load("hazard_product_classifier.pkl")

# Predict hazard-type only
predictions = model.predict(df_test['clean_text'])
df_test['hazard'] = predictions[:, 0]

# Generate final submission CSV
submission = df_test[['ID', 'hazard']]
submission.to_csv("final_submission.csv", index=False)

print("✅ final_submission.csv generated successfully!")
