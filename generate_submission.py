import pandas as pd
import re
import joblib

# Load trained pipeline
pipeline = joblib.load("hazard_product_classifier.pkl")

# Load test data (replace path if needed)
test_df = pd.read_csv("Hazards_UNLABELLED_TEST.csv")

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    return text

# Apply cleaning
test_df['clean_text'] = test_df['text'].apply(clean_text)

# Predict using the trained model
predictions = pipeline.predict(test_df['clean_text'])

# Create submission DataFrame
submission = pd.DataFrame({
    'ID': test_df['ID'],
    'hazard': predictions[:, 0],
    'product': predictions[:, 1]
})

# Save submission file
submission.to_csv("final_submission.csv", index=False)
print("✅ Submission file saved as 'final_submission.csv'")
