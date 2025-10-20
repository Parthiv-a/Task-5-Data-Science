## 📘 Project Overview

This project demonstrates an **end-to-end NLP and Machine Learning pipeline** for **multi-class text classification** using the **Consumer Financial Protection Bureau (CFPB) Consumer Complaints dataset**.  
The objective is to classify customer complaints into categories based on the content of their text.

The workflow includes:
1. Text Preprocessing  
2. Feature Engineering (TF-IDF)  
3. Model Selection and Training  
4. Model Evaluation and Comparison  
5. Prediction on New Complaints  

##  Project Structure

Data/
│
├── data/
│ ├── raw/
│ │ └── consumer_complaints.csv.zip
│ ├── processed/
│ │ └── complaints_processed.csv
│
├── models/
│ ├── tfidf_vectorizer.pkl
│ ├── logreg_model.pkl
│ └── nb_model.pkl
│
├── src/
│ ├── preprocess.py
│ ├── feature_engineering.py
│ ├── train_model.py
│ └── predict.py
│
└── README.md


## Step-by-Step Description

| Step | Script | Description |
|------|---------|-------------|
| **1. Text Pre-Processing** | `src/preprocess.py` | Cleans raw text — removes punctuation, converts to lowercase, removes stopwords, performs lemmatization, and saves as `complaints_processed.csv`. |
| **2. Feature Engineering** | `src/feature_engineering.py` | Transforms cleaned text into numerical features using TF-IDF vectorization and saves the vectorizer as `tfidf_vectorizer.pkl`. |
| **3. Model Selection** | `src/train_model.py` | Trains **Logistic Regression** and **Multinomial Naive Bayes** models for classification. |
| **4. Model Comparison** | `src/train_model.py` | Compares models based on accuracy and F1-scores. |
| **5. Model Evaluation** | `src/train_model.py` | Displays **classification reports** and **confusion matrices** for each model. |
| **6. Prediction** | `src/predict.py` | Uses the trained model and TF-IDF vectorizer to predict complaint categories for new unseen text. |

---

## Models Used

- **TF-IDF Vectorizer** – Converts text into numerical form.  
- **Logistic Regression** – Achieved the best performance.  
- **Multinomial Naive Bayes** – Used for comparison.

---

## How to Run the Project

### 1️ Clone the repository
```bash
git clone https://github.com/<Parthiv-a>/Task-5-Data-Science.git
cd Task-5-Data-Science

pip install -r requirements.txt


2️ Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

3️ Install dependencies
```bash
pip install -r requirements.txt

4️ Run preprocessing
```bash
python src/preprocess.py

5️ Run feature engineering
```bash
python src/feature_engineering.py

6️ Train the models
```bash
python src/train_model.py

7️ Run predictions
```bash
python src/predict.py

##Conclusion

This project successfully implements a complete NLP pipeline to classify consumer complaints with high accuracy.
The trained model can help automate customer support systems by categorizing complaints and routing them to relevant departments.