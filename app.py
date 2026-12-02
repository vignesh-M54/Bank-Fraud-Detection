import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Ensure necessary directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Load trained model and scaler
model_path = "models/fraud_model.pkl"
scaler_path = "models/scaler.pkl"
feature_columns_path = "models/feature_columns.pkl"

if not os.path.exists(model_path) or not os.path.exists(scaler_path) or not os.path.exists(feature_columns_path):
    raise FileNotFoundError("Required model files are missing. Please train the model first.")

model = pickle.load(open(model_path, "rb"))
scaler = pickle.load(open(scaler_path, "rb"))
feature_columns = pickle.load(open(feature_columns_path, "rb"))

# Load label encoders
label_encoders = {}
label_encoders_dir = "models/label_encoders"
for column in ["location", "transaction_type"]:
    encoder_path = f"{label_encoders_dir}/{column}_encoder.pkl"
    if os.path.exists(encoder_path):
        with open(encoder_path, "rb") as f:
            label_encoders[column] = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        user_input = pd.DataFrame([{col: data[col] for col in feature_columns}])

        # Convert types
        user_input["user_id"] = user_input["user_id"].astype(int)
        user_input["amount"] = user_input["amount"].astype(float)

        # Encode categorical variables
        for column in label_encoders:
            user_input[column] = label_encoders[column].transform([user_input[column].values[0]])

        # Standardize features
        user_input_scaled = scaler.transform(user_input[feature_columns])

        # Predict
        prediction = model.predict(user_input_scaled)[0]
        result = "Fraudulent" if prediction == 1 else "Legitimate"
        
        return render_template('index.html', prediction_text=f'Transaction is {result}')
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
