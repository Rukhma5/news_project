import joblib
import pandas as pd

# Load your saved model
model = joblib.load("fake_news_model.pkl")

# Example input data
sample_data = pd.DataFrame({
    "text": ["This is a fake news example", "This is a real news example"]
})

# Assuming your model has a 'predict' method
predictions = model.predict(sample_data["text"])

print(predictions)
