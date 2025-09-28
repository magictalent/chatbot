import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load intents.json
with open(os.path.join(BASE_DIR, "../data/intents.json"), encoding="utf-8") as f:
    intents = json.load(f)

# Prepare training data
texts = []
labels = []

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        texts.append(pattern)
        labels.append(intent["tag"])

df = pd.DataFrame({"text": texts, "intent": labels})

# Split train/test sets
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["intent"], test_size=0.2, random_state=42, stratify=df["intent"]
)

# Vectorize text
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# Evaluation
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

# Save model & vectorizer
os.makedirs(os.path.join(BASE_DIR, "../models"), exist_ok=True)
joblib.dump(model, os.path.join(BASE_DIR, "../models/intent_model.pkl"))
joblib.dump(vectorizer, os.path.join(BASE_DIR, "../models/vectorizer.pkl"))

print("\n✅ Model retrained, evaluated, and saved in models/")
