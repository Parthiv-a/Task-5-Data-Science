# src/train_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

if not os.path.exists('models'):
    os.makedirs('models')

df = pd.read_csv('data/processed/complaints_processed.csv')

df = df.dropna(subset=['clean_text'])
df = df[df['clean_text'].str.strip() != '']

X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

tfidf_path = 'models/tfidf_vectorizer.pkl'
if not os.path.exists(tfidf_path):
    raise FileNotFoundError("TF-IDF vectorizer not found. Run feature_engineering.py first.")
tfidf = joblib.load(tfidf_path)

X_train_vec = tfidf.transform(X_train)
X_test_vec = tfidf.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=500),
    'Multinomial NB': MultinomialNB()
}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    print(f"\nModel: {name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    model_filename = f"models/{name.lower().replace(' ', '_')}_model.pkl"
    joblib.dump(model, model_filename)
    print(f"{name} saved to {model_filename}")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
