import random
import json
import joblib
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load intents
with open(os.path.join(BASE_DIR, "../data/intents.json"), encoding="utf-8") as f:
    intents = json.load(f)

# Load ML model
model = joblib.load(os.path.join(BASE_DIR, "../models/intent_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "../models/vectorizer.pkl"))

def log_unknown_input(user_input):
    """Log unrecognized inputs for future dataset expansion"""
    log_file = os.path.join(BASE_DIR, "../logs/unknown_inputs.txt")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now()} - {user_input}\n")

def get_rule_based_response(user_input):
    user_input_lower = user_input.lower()
    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            if pattern.lower() in user_input_lower:
                return random.choice(intent["responses"])
    return None

def get_ml_response(user_input):
    X = vectorizer.transform([user_input])
    intent = model.predict(X)[0]
    for i in intents["intents"]:
        if i["tag"] == intent:
            return random.choice(i["responses"])
    # If nothing matched, log it
    log_unknown_input(user_input)
    return "Sorry, I didn’t understand 🤔"

def chatbot_response(user_input):
    # Rule-based first
    response = get_rule_based_response(user_input)
    if response:
        return response

    # Then ML
    return get_ml_response(user_input)
