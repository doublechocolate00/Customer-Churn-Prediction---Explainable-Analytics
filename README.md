# Customer Churn Prediction & Explainable Analytics

An end-to-end machine-learning project for predicting telecom customer churn and explaining model decisions.

## What this project demonstrates

- Data cleaning and customer-level exploratory analysis
- Feature engineering for telecom behavior and tenure
- Class-imbalance-aware model training
- Comparison of Logistic Regression, Random Forest and XGBoost
- Precision, recall, F1-score and ROC-AUC evaluation
- SHAP-based global and local explainability
- Interactive Streamlit dashboard for:
  - churn-pattern exploration
  - model comparison
  - individual customer risk prediction
  - local SHAP explanations

## Dataset

This repository does **not** redistribute the raw dataset. Download the IBM/Kaggle Telco Customer Churn CSV and place it at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The commonly used dataset contains 7,043 customers and 21 columns, with `Churn` as the target.

Dataset source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Project structure

```text
customer_churn_explainable/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── data_prep.py
│   ├── eda.py
│   ├── train.py
│   └── explain.py
├── tests/
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the complete workflow:

```bash
python src/data_prep.py
python src/eda.py
python src/train.py
python src/explain.py
```

Launch the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Modeling choices

The target is encoded as:

- `1` = churn
- `0` = retained

The split is stratified so that the minority churn class is represented in both training and testing sets.

Models:

1. Logistic Regression — interpretable linear baseline
2. Random Forest — nonlinear ensemble baseline
3. XGBoost — boosted-tree model

Class imbalance is addressed using class weighting for Logistic Regression and Random Forest, and an appropriate positive-class weighting factor for XGBoost.

The primary comparison uses ROC-AUC together with precision, recall and F1 rather than accuracy alone.

## Explainability

The XGBoost model is explained using SHAP TreeExplainer. The workflow produces:

- global feature importance
- mean absolute SHAP importance
- per-customer local explanations

The dashboard exposes both the predicted probability and the strongest factors pushing a prediction toward churn or retention.

## Reproducibility

A fixed random seed of `42` is used throughout the modeling workflow.

The raw dataset is intentionally excluded from GitHub. Generated models and processed data are also ignored by Git so the repository remains lightweight and reproducible.
