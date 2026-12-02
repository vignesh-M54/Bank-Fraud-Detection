import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Ensure necessary directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
os.makedirs("models/label_encoders", exist_ok=True)

# Generate synthetic dataset
data = pd.DataFrame({
    "user_id": np.random.randint(1, 1000, 5000),
    "amount": np.random.uniform(10, 5000, 5000),
    "location": np.random.choice(["New York", "London", "Tokyo", "Delhi"], 5000),
    "transaction_type": np.random.choice(["Online", "ATM", "POS"], 5000),
    "is_fraud": np.random.choice([0, 1], 5000, p=[0.95, 0.05])
})

# Save dataset
data.to_csv("data/transactions.csv", index=False)

# Encode categorical features
label_encoders = {}
for column in ["location", "transaction_type"]:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le
    pickle.dump(le, open(f"models/label_encoders/{column}_encoder.pkl", "wb"))

# Define feature columns
feature_columns = ["user_id", "amount", "location", "transaction_type"]
X = data[feature_columns]
y = data["is_fraud"]

# Standardize numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and scaler
pickle.dump(model, open("models/fraud_model.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))
pickle.dump(feature_columns, open("models/feature_columns.pkl", "wb"))

print("✅ Model training complete. Files saved in 'models/' directory.")
