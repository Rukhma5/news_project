import pandas as pd
import pickle
import nltk
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Load model + vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def preprocess(text):
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

def predict_news(text):
    cleaned = clean_text(text)
    processed = preprocess(cleaned)
    vector = tfidf.transform([processed])
    pred = model.predict(vector)[0]
    return "REAL" if pred == 1 else "FAKE"

# Load BBC scraped headlines
df = pd.read_csv("bbc_news_50.csv")

df["Prediction"] = df["Headline"].apply(predict_news)

print(df.head())
df.to_csv("bbc_predicted.csv", index=False)
print("\nSaved predictions to bbc_predicted.csv")