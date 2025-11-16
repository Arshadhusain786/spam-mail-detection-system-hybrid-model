import pandas as pd
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Define input/output paths
RAW_DATA_PATH = "data/raw/emails.csv"   # 👈 your dataset path
PROCESSED_DATA_PATH = "data/processed/"

# Ensure output folder exists
os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

# Step 1: Load dataset
def load_data():
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(
            f"❌ Dataset not found at {RAW_DATA_PATH}. Please make sure 'emails.csv' exists there."
        )

    data = pd.read_csv(RAW_DATA_PATH)

    # Try to auto-detect text/label columns
    possible_text_cols = ["text", "message", "email", "content"]
    possible_label_cols = ["label", "target", "spam", "category"]

    text_col = next((c for c in possible_text_cols if c in data.columns), None)
    label_col = next((c for c in possible_label_cols if c in data.columns), None)

    if not text_col or not label_col:
        raise KeyError(
            f"❌ Could not find text or label columns. Found columns: {list(data.columns)}"
        )

    data = data.dropna(subset=[text_col, label_col])
    data = data.rename(columns={text_col: "text", label_col: "label"})

    print(f"✅ Loaded dataset with {len(data)} rows.")
    return data

# Step 2: Clean text
def clean_text(text):
    text = re.sub(r"http\S+", "", text)        # remove URLs
    text = re.sub(r"<.*?>", "", text)          # remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)    # keep only letters
    text = text.lower().strip()
    return text

# Step 3: Preprocess and split
def preprocess_and_split(data):
    print("🧹 Cleaning text...")
    data["clean_text"] = data["text"].astype(str).apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"], data["label"], test_size=0.2, random_state=42
    )

    print("🔠 Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Save vectorizer and dataset
    joblib.dump(vectorizer, os.path.join(PROCESSED_DATA_PATH, "tfidf_vectorizer.pkl"))
    joblib.dump((X_train_vec, X_test_vec, y_train, y_test),
                os.path.join(PROCESSED_DATA_PATH, "dataset.pkl"))

    print("✅ Data preprocessing complete.")
    print("📁 Saved processed data in:", PROCESSED_DATA_PATH)

if __name__ == "__main__":
    data = load_data()
    preprocess_and_split(data)
