import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

if not os.path.exists('models'):
    os.makedirs('models')

df = pd.read_csv('data/processed/complaints_processed.csv')

df = df.dropna(subset=['clean_text'])
df = df[df['clean_text'].str.strip() != '']

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_tfidf = tfidf.fit_transform(df['clean_text'])

joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
print("TF-IDF vectorizer saved!")

df['text_length'] = df['clean_text'].apply(lambda x: len(x.split()))
df['avg_word_length'] = df['clean_text'].apply(lambda x: np.mean([len(word) for word in x.split()]))

features = pd.DataFrame(X_tfidf.toarray(), columns=tfidf.get_feature_names_out())
features['text_length'] = df['text_length']
features['avg_word_length'] = df['avg_word_length']
features['label'] = df['label']

features.to_csv('data/processed/features.csv', index=False)
print("Features saved successfully!")
