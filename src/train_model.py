import joblib 
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Bidirectional, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
import pandas as pd

# -----------------------------------------------------
# Paths
# -----------------------------------------------------
DATA_PATH = "data/processed/dataset.pkl"
MODEL_PATH = "models/"
os.makedirs(MODEL_PATH, exist_ok=True)

# -----------------------------------------------------
# Load processed data
# -----------------------------------------------------
(X_train_vec, X_test_vec, y_train, y_test) = joblib.load(DATA_PATH)

# Clean missing labels
y_train = y_train.dropna()
y_test = y_test.dropna()
X_train_vec = X_train_vec[:len(y_train)]
X_test_vec = X_test_vec[:len(y_test)]

print(f"✅ Cleaned missing labels. Training samples: {len(y_train)}, Test samples: {len(y_test)}")
print("✅ Data loaded successfully!")

# -----------------------------------------------------
# Label Mapping
# -----------------------------------------------------
unique_labels = [str(lbl) for lbl in y_train.unique() if pd.notna(lbl)]
label_map = {lbl: idx for idx, lbl in enumerate(unique_labels)}
reverse_map = {v: k for k, v in label_map.items()}

print("✅ Label mapping:", label_map)

# Convert labels to numeric
y_train_num = [label_map[str(y)] for y in y_train]
y_test_num = [label_map[str(y)] for y in y_test]

# -----------------------------------------------------
# 🧩 PART 1 — Classical ML baseline (Logistic Regression)
# -----------------------------------------------------
print("\n⚙️ Training Logistic Regression baseline...")
log_reg = LogisticRegression(max_iter=200)
log_reg.fit(X_train_vec, y_train_num)
y_pred_lr = log_reg.predict(X_test_vec)

print("\n📊 Logistic Regression Results:")
print(classification_report(y_test_num, y_pred_lr, target_names=list(label_map.keys())))

joblib.dump((log_reg, label_map, reverse_map), os.path.join(MODEL_PATH, "logistic_model.pkl"))
print("✅ Logistic Regression model saved.\n")

# -----------------------------------------------------
# 🧠 PART 2 — Deep Learning Model (BiLSTM)
# -----------------------------------------------------
print("⚙️ Training BiLSTM deep learning model...")

# Load raw dataset again for text input
data = pd.read_csv("data/raw/emails.csv")

# Ensure clean text and labels
data = data.dropna(subset=["text", "label"])
texts = data["text"].astype(str).values
labels = data["label"].astype(str).map(label_map).values

# Tokenization
max_words = 5000
max_len = 100
tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
X_seq = tokenizer.texts_to_sequences(texts)
X_pad = pad_sequences(X_seq, maxlen=max_len, padding="post")

# Split train/test
split_idx = int(0.8 * len(X_pad))
X_train_dl, X_test_dl = X_pad[:split_idx], X_pad[split_idx:]
y_train_dl, y_test_dl = labels[:split_idx], labels[split_idx:]

# Define BiLSTM model
model = Sequential([
    Embedding(max_words, 128, input_length=max_len),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.5),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(len(label_map), activation="softmax")
])

model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
history = model.fit(X_train_dl, y_train_dl, epochs=5, batch_size=32, validation_split=0.2, verbose=1)

# Evaluate
loss, acc = model.evaluate(X_test_dl, y_test_dl, verbose=0)
print(f"\n✅ BiLSTM Test Accuracy: {acc:.3f}")

# Save model and tokenizer
model.save(os.path.join(MODEL_PATH, "bilstm_model.h5"))
joblib.dump(tokenizer, os.path.join(MODEL_PATH, "tokenizer.pkl"))
print("✅ BiLSTM model and tokenizer saved.")
