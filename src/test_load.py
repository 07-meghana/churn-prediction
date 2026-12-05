import json
import joblib
import pandas as pd

model = joblib.load("models/churn_model.joblib")
with open("models/threshold.json") as f:
    threshold = json.load(f)["threshold"]

customer = pd.DataFrame([{
    "gender": "Male", "SeniorCitizen": 1, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "Yes",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.1, "TotalCharges": 95.1,
}])

proba = model.predict_proba(customer)[0, 1]
print("Churn probability:", round(proba, 3))
print("Threshold:", threshold)
print("Prediction:", "WILL LIKELY CHURN" if proba >= threshold else "likely to stay")
