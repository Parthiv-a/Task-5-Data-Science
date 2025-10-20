import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

model = joblib.load('models/logistic_regression_model.pkl') 
tfidf = joblib.load('models/tfidf_vectorizer.pkl')

new_complaints = [
    "I am being harassed by my debt collection agency.",
    "My mortgage application was rejected incorrectly."
]

new_vec = tfidf.transform(new_complaints)
predictions = model.predict(new_vec)
print("Predictions:", predictions)
