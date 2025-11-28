import joblib
import re, string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Load model & vectorizer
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

# Test
sample = "Government announces new education reforms today."
print("Prediction:", predict_news(sample))
