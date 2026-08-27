from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "churn_clean.csv"
MODEL_DIR = ROOT / "models"
METRICS = ROOT / "reports" / "model_metrics.json"

st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📉",
    layout="wide"
)

st.title("📉 Customer Churn Prediction & Explainable Analytics")
st.caption("Interactive analysis of telecom customer churn using classical ML and explainable AI.")


@st.cache_data
def load_data():
    return pd.read_csv(DATA)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "xgboost.joblib")


@st.cache_data
def load_metrics():
    return json.loads(METRICS.read_text(encoding="utf-8"))


if not DATA.exists() or not (MODEL_DIR / "xgboost.joblib").exists():
    st.error("Artifacts are missing. Run data_prep.py and train.py before launching the dashboard.")
    st.stop()

df = load_data()
model = load_model()
metadata = load_metrics()

tab1, tab2, tab3 = st.tabs(["Overview", "Model Comparison", "Customer Prediction"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{df['Churn'].mean()*100:.1f}%")
    c3.metric("Median tenure", f"{df['tenure'].median():.0f} months")
    c4.metric("Best model", metadata["best_model"].replace("_", " ").title())

    st.subheader("Explore churn patterns")
    col1, col2 = st.columns(2)

    with col1:
        feature = st.selectbox(
            "Categorical feature",
            ["Contract", "InternetService", "PaymentMethod", "TechSupport",
             "OnlineSecurity", "SeniorCitizen", "Partner", "Dependents"]
        )
        rate = (
            df.groupby(feature, observed=False)["Churn"]
            .mean()
            .reset_index(name="Churn rate")
        )

        rate["Churn rate"] *= 100
        fig = px.bar(rate, x=feature, y="Churn rate", title=f"Churn rate by {feature}")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df, x="MonthlyCharges", color="Churn",
            nbins=40, marginal="box",
            title="Monthly charges by churn status"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tenure vs. monthly charges")
    fig = px.scatter(
        df.sample(min(2500, len(df)), random_state=42),
        x="tenure", y="MonthlyCharges", color="Churn",
        hover_data=["Contract", "InternetService"],
        title="Customer distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    rows = []
    for name, vals in metadata["metrics"].items():
        rows.append({
            "Model": name.replace("_", " ").title(),
            "Precision": vals["precision"],
            "Recall": vals["recall"],
            "F1": vals["f1"],
            "ROC-AUC": vals["roc_auc"]
        })
    scores = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    st.dataframe(scores.style.format("{:.3f}", subset=scores.columns[1:]), use_container_width=True)

    fig = px.bar(
        scores.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1", "ROC-AUC"]),
        x="Model", y="value", color="variable", barmode="group",
        title="Model performance comparison"
    )
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Individual customer prediction")

    raw = {}
    cols = st.columns(3)

    def select(label, options, idx=0):
        return st.selectbox(label, options, index=idx)

    raw["gender"] = select("Gender", ["Female", "Male"])
    raw["SeniorCitizen"] = st.selectbox("Senior citizen", [0, 1])
    raw["Partner"] = select("Partner", ["No", "Yes"])
    raw["Dependents"] = select("Dependents", ["No", "Yes"])
    raw["tenure"] = st.slider("Tenure (months)", 0, 72, 12)
    raw["PhoneService"] = select("Phone service", ["No", "Yes"])
    raw["MultipleLines"] = select("Multiple lines", ["No phone service", "No", "Yes"])
    raw["InternetService"] = select("Internet service", ["DSL", "Fiber optic", "No"])
    raw["OnlineSecurity"] = select("Online security", ["No internet service", "No", "Yes"])
    raw["OnlineBackup"] = select("Online backup", ["No internet service", "No", "Yes"])
    raw["DeviceProtection"] = select("Device protection", ["No internet service", "No", "Yes"])
    raw["TechSupport"] = select("Tech support", ["No internet service", "No", "Yes"])
    raw["StreamingTV"] = select("Streaming TV", ["No internet service", "No", "Yes"])
    raw["StreamingMovies"] = select("Streaming movies", ["No internet service", "No", "Yes"])
    raw["Contract"] = select("Contract", ["Month-to-month", "One year", "Two year"])
    raw["PaperlessBilling"] = select("Paperless billing", ["No", "Yes"])
    raw["PaymentMethod"] = select(
        "Payment method",
        ["Bank transfer (automatic)", "Credit card (automatic)",
         "Electronic check", "Mailed check"]
    )
    raw["MonthlyCharges"] = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0)
    raw["TotalCharges"] = st.number_input("Total charges", min_value=0.0, max_value=10000.0, value=840.0)

    # Recreate engineered features exactly as in data preparation.
    raw["tenure_years"] = raw["tenure"] / 12.0
    raw["monthly_to_total_ratio"] = raw["MonthlyCharges"] / (raw["TotalCharges"] + 1.0)
    raw["avg_monthly_spend"] = raw["TotalCharges"] / max(raw["tenure"], 1)
    raw["services_count"] = sum(
        raw[x] == "Yes"
        for x in ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                  "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    )
    if raw["tenure"] <= 6:
        raw["tenure_group"] = "0-6m"
    elif raw["tenure"] <= 12:
        raw["tenure_group"] = "7-12m"
    elif raw["tenure"] <= 24:
        raw["tenure_group"] = "13-24m"
    elif raw["tenure"] <= 48:
        raw["tenure_group"] = "25-48m"
    else:
        raw["tenure_group"] = "49m+"

    input_df = pd.DataFrame([raw])
    input_df = input_df[df.drop(columns=["Churn"]).columns]

    if st.button("Predict churn risk", type="primary"):
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = int(probability >= 0.5)

        a, b = st.columns(2)
        a.metric("Predicted churn probability", f"{probability*100:.1f}%")
        b.metric("Prediction", "Likely to churn" if prediction else "Likely to stay")

        st.progress(min(max(probability, 0.0), 1.0))

        st.subheader("Local explanation")
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        transformed = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()

        explainer = shap.TreeExplainer(estimator)
        explanation = explainer(transformed)

        values = explanation.values[0]
        contribution = pd.DataFrame({
            "feature": feature_names,
            "SHAP contribution": values
        })
        contribution["absolute"] = contribution["SHAP contribution"].abs()
        contribution = contribution.sort_values("absolute", ascending=False).head(12)
        contribution = contribution.sort_values("SHAP contribution")

        fig = px.bar(
            contribution, x="SHAP contribution", y="feature",
            orientation="h",
            title="Top factors affecting this prediction"
        )
        st.plotly_chart(fig, use_container_width=True)
