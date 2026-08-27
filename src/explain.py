from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "churn_clean.csv"
MODEL_DIR = ROOT / "models"
OUT = ROOT / "reports" / "figures"


def main():
    model_path = MODEL_DIR / "xgboost.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Run `python src/train.py` first.")

    df = pd.read_csv(DATA)
    X = df.drop(columns=["Churn"])

    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()

    # TreeExplainer works directly with the fitted XGBoost estimator.
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_transformed)

    # Mean absolute SHAP importance.
    importance = np.abs(explanation.values).mean(axis=0)
    imp = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": importance
    }).sort_values("mean_abs_shap", ascending=False)

    OUT.mkdir(parents=True, exist_ok=True)
    imp.to_csv(ROOT / "reports" / "shap_feature_importance.csv", index=False)

    top = imp.head(20).sort_values("mean_abs_shap")
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Mean |SHAP value|")
    plt.title("Top Global SHAP Features — XGBoost")
    plt.tight_layout()
    plt.savefig(OUT / "shap_global_importance.png", dpi=180)
    plt.close()

    # Save a compact SHAP sample for repository reproducibility.
    sample_idx = np.linspace(0, len(X) - 1, min(300, len(X)), dtype=int)
    np.save(ROOT / "models" / "shap_sample_values.npy", explanation.values[sample_idx])

    print("SHAP analysis complete.")


if __name__ == "__main__":
    main()
