# ==========================================
# FAKE NEWS DETECTION USING MACHINE LEARNING
# ==========================================

import pandas as pd
import re
import string
import nltk

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords (only first time)
nltk.download('stopwords')

# ==========================================
# LOAD DATASET FROM YOUR COMPUTER
# ==========================================

fake = pd.read_csv(r"C:\Users\jskav\OneDrive\Documents\Fake.csv")
real = pd.read_csv(r"C:\Users\jskav\OneDrive\Documents\True.csv")

# ==========================================
# CREATE LABELS
# ==========================================

fake["label"] = 0     # Fake News
real["label"] = 1     # Real News

# ==========================================
# MERGE DATASETS
# ==========================================

data = pd.concat([fake, real], ignore_index=True)

# Shuffle the data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Remove missing values
data = data.dropna()

# Combine title and text
data["content"] = data["title"] + " " + data["text"]

# ==========================================
# TEXT CLEANING
# ==========================================

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
data["content"] = data["content"].apply(clean_text)

# ==========================================
# FEATURES AND LABELS
# ==========================================

X = data["content"]
y = data["label"]

# ==========================================
# SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1,2),
    min_df=2
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# ==========================================
# TRAIN MODEL
# ==========================================

model = LogisticRegression(max_iter=2000)

model.fit(X_train, y_train)

# ==========================================
# MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print("MODEL PERFORMANCE")
print("================================")

print(f"\nAccuracy : {accuracy*100:.2f}%")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("Confusion Matrix")
print(confusion_matrix(y_test, y_pred))

## ==========================================
# USER PREDICTION
# ==========================================

print("\n" + "="*70)
print("             NEWS AUTHENTICITY PREDICTION")
print("="*70)
print("Instructions:")
print("• Enter a news headline or complete news article.")
print("• Type 'exit' to close the application.")
print("="*70)

while True:

    news = input("\n📝 Enter News : ")

    if news.lower() == "exit":
        print("\nThank you for using the Fake News Detection System.")
        print("="*70)
        break

    news = clean_text(news)

    news_vector = vectorizer.transform([news])

    prediction = model.predict(news_vector)

    probability = model.predict_proba(news_vector)

    print("\n" + "-"*70)
    print("                 PREDICTION RESULT")
    print("-"*70)

    if prediction[0] == 0:
        print("❌ News Status : FAKE NEWS")
        print(f"📈 Confidence  : {probability[0][0]*100:.2f}%")
        print("⚠ Recommendation : Verify this news using trusted sources.")
    else:
        print("✅ News Status : REAL NEWS")
        print(f"📈 Confidence  : {probability[0][1]*100:.2f}%")
        print("✔ Recommendation : This news appears to be authentic.")

    print("-"*70)
