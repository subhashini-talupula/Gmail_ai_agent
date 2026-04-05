import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "emails.csv")

# Features and labels
X = data['text']
y = data['label']

# Convert text to numbers
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Save model
pickle.dump(model, open(BASE_DIR / "model.pkl", "wb"))
pickle.dump(vectorizer, open(BASE_DIR / "vectorizer.pkl", "wb"))

print("Model trained and saved!")