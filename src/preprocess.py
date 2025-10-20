import pandas as pd
import nltk
from nltk.corpus import stopwords
import re

nltk.download('stopwords')

df = pd.read_csv('data/raw/consumer_complaints.csv')

df = df[['Product', 'Consumer complaint narrative']].dropna()
df = df.rename(columns={'Consumer complaint narrative':'text'})

category_map = {
    'Credit reporting, credit repair services, or other': 0,
    'Debt collection': 1,
    'Consumer Loan': 2,
    'Mortgage': 3
}
df['label'] = df['Product'].map(category_map)
df = df.dropna()

df.to_csv('data/processed/complaints_processed.csv', index=False)
print("Preprocessing done!")

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)  # remove punctuation/numbers
    text = text.lower()
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['clean_text'] = df['text'].apply(clean_text)
df.to_csv('data/processed/complaints_processed.csv', index=False)
print("Text cleaning completed!")
