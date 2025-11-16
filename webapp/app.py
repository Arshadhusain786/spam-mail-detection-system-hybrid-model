from flask import Flask, render_template, request
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Initialize Flask
app = Flask(__name__)

# --- Load models and tools ---
print("🔧 Loading models and vectorizer...")
log_reg, label_map, reverse_map = joblib.load("../models/logistic_model.pkl")
vectorizer = joblib.load("../data/processed/tfidf_vectorizer.pkl")
tokenizer = joblib.load("../models/tokenizer.pkl")
bilstm_model = load_model("../models/bilstm_model.h5")



# --- Parameters ---
MAX_LEN = 100  # Adjust according to your training config
SPAM_THRESHOLD = 0.5  # Default threshold for classification

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    message = ""
    reason = ""
    probability = None

    if request.method == "POST":
        message = request.form["message"].strip()

        if not message:
            result = "⚠️ Please enter a message."
        else:
            # --- 1️⃣ Logistic Regression Prediction ---
            X_tfidf = vectorizer.transform([message])
            log_prob = log_reg.predict_proba(X_tfidf)[0][1]

            # --- 2️⃣ BiLSTM Prediction ---
            seq = tokenizer.texts_to_sequences([message])
            padded = pad_sequences(seq, maxlen=MAX_LEN)
            lstm_prob = float(bilstm_model.predict(padded, verbose=0)[0][0])

            # --- 3️⃣ Combine both probabilities (weighted ensemble) ---
            hybrid_prob = (0.6 * log_prob) + (0.4 * lstm_prob)
            is_spam = hybrid_prob >= SPAM_THRESHOLD

            # --- 4️⃣ Rule-based analysis ---
            lower_msg = message.lower()
            spam_patterns = {
                "🎁 Promotional or Lottery Scam": ["win", "won", "prize", "lottery", "reward", "gift", "rupees"],
                "🔐 Phishing Attempt": ["click here", "verify account", "password", "bank", "login", "update info"],
                "⏰ Urgency Manipulation": ["urgent", "act now", "limited offer", "only today"],
                "💰 Financial Fraud": ["transfer", "credit card", "loan", "emi", "debit", "payment link"]
            }

            matched_category = None
            for category, words in spam_patterns.items():
                if any(w in lower_msg for w in words):
                    matched_category = category
                    break

            # --- 5️⃣ Final Decision ---
            if is_spam or matched_category:
                result = "🚨 This message is likely SPAM!"
                reason = matched_category if matched_category else "📩 Generic spam or unsolicited message."
            else:
                result = "✅ This message looks SAFE."
                reason = "No suspicious keywords or spam patterns detected."

            # --- 6️⃣ Probability Display ---
            probability = round(hybrid_prob * 100, 1)

    return render_template(
        "index.html",
        result=result,
        reason=reason,
        message=message,
        probability=probability
    )

if __name__ == "__main__":
    app.run(debug=True)
