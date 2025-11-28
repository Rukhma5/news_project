import requests
from bs4 import BeautifulSoup
import pandas as pd
import joblib
import re, string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Download NLTK data
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Load saved model & vectorizer
model = joblib.load("fake_news_model.joblib")
tfidf = joblib.load("tfidf_vectorizer.joblib")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def preprocess(text):
    tokens = word_tokenize(clean_text(text))
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

def predict_news(text):
    processed = preprocess(text)
    vector = tfidf.transform([processed])
    pred = model.predict(vector)[0]
    return "REAL NEWS" if pred == 1 else "FAKE NEWS"

# ---------------------------------------
# Step 1: Scrape BBC News headlines
# ---------------------------------------
url = "https://www.bbc.com/news"
response = requests.get(url)
soup = BeautifulSoup(response.content, "html.parser")

# Example: BBC headlines are often in <h3> tags with class "gs-c-promo-heading__title"
headlines = [h.get_text() for h in soup.find_all("h3") if h.get_text().strip() != ""]

# Convert to DataFrame
df = pd.DataFrame(headlines, columns=["headline"])

# Step 2: Predict FAKE/REAL for each headline
df["prediction"] = df["headline"].apply(predict_news)

# Step 3: Save to CSV
df.to_csv("bbc_news_predictions.csv", index=False)

print("✅ Scraping and prediction done!")
print(df.head(10))  # Show first 10 results
