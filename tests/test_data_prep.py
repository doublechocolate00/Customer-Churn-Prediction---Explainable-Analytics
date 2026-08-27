import pandas as pd
from src.data_prep import load_and_clean


def test_cleaning_creates_target_and_engineered_features(tmp_path):
    raw = pd.DataFrame({
        "customerID": ["A", "B"],
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "No"],
        "tenure": [1, 24],
        "PhoneService": ["Yes", "Yes"],
        "MultipleLines": ["No", "Yes"],
        "InternetService": ["DSL", "Fiber optic"],
        "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["No", "Yes"],
        "DeviceProtection": ["No", "Yes"],
        "TechSupport": ["No", "Yes"],
        "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "Yes"],
        "Contract": ["Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check"],
        "MonthlyCharges": [29.8, 90.0],
        "TotalCharges": ["29.8", "2160"],
        "Churn": ["Yes", "No"]
    })
    path = tmp_path / "data.csv"
    raw.to_csv(path, index=False)

    out = load_and_clean(path)
    assert "customerID" not in out.columns
    assert "services_count" in out.columns
    assert set(out["Churn"]) == {0, 1}
