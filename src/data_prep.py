from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = ROOT / "data" / "processed" / "churn_clean.csv"


def load_and_clean(path: Path = RAW) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download WA_Fn-UseC_-Telco-Customer-Churn.csv and place it in data/raw/."
        )

    df = pd.read_csv(path)

    # TotalCharges contains blank strings in the original dataset.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    # Remove the identifier: it is not a behavioral predictor.
    df = df.drop(columns=["customerID"], errors="ignore")

    # Rows with unusable target or core numerical values are not useful for modeling.
    df = df.dropna(subset=["Churn", "tenure", "MonthlyCharges"])

    # For brand-new customers TotalCharges can be unavailable. Their total
    # accumulated charge is logically zero at tenure zero.
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["MonthlyCharges"] * df["tenure"]
    )

    # Binary target.
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    # Feature engineering.
    df["tenure_years"] = df["tenure"] / 12.0
    df["monthly_to_total_ratio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1.0)
    df["avg_monthly_spend"] = df["TotalCharges"] / np.maximum(df["tenure"], 1)
    df["services_count"] = (
        (df["PhoneService"] == "Yes").astype(int)
        + (df["MultipleLines"] == "Yes").astype(int)
        + (df["OnlineSecurity"] == "Yes").astype(int)
        + (df["OnlineBackup"] == "Yes").astype(int)
        + (df["DeviceProtection"] == "Yes").astype(int)
        + (df["TechSupport"] == "Yes").astype(int)
        + (df["StreamingTV"] == "Yes").astype(int)
        + (df["StreamingMovies"] == "Yes").astype(int)
    )

    bins = [-1, 6, 12, 24, 48, np.inf]
    labels = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels)

    return df


def main():
    df = load_and_clean()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows to {OUT}")
    print(df["Churn"].value_counts(normalize=True).rename("share"))


if __name__ == "__main__":
    main()
