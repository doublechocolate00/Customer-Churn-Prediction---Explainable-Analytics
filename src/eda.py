from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "churn_clean.csv"
OUT = ROOT / "reports" / "figures"


def main():
    if not DATA.exists():
        raise FileNotFoundError("Run `python src/data_prep.py` first.")

    df = pd.read_csv(DATA)
    OUT.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # Overall churn rate.
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Churn")
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.tight_layout()
    plt.savefig(OUT / "churn_distribution.png", dpi=180)
    plt.close()

    # Churn by contract.
    contract_rate = df.groupby("Contract", observed=False)["Churn"].mean().sort_values()
    plt.figure(figsize=(8, 5))
    contract_rate.plot(kind="bar")
    plt.ylabel("Churn rate")
    plt.title("Churn Rate by Contract Type")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUT / "churn_by_contract.png", dpi=180)
    plt.close()

    # Tenure relationship.
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="tenure")
    plt.title("Tenure Distribution by Churn Status")
    plt.tight_layout()
    plt.savefig(OUT / "tenure_vs_churn.png", dpi=180)
    plt.close()

    # Monthly charges.
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="MonthlyCharges", hue="Churn", kde=True, element="step")
    plt.title("Monthly Charges and Churn")
    plt.tight_layout()
    plt.savefig(OUT / "monthly_charges_vs_churn.png", dpi=180)
    plt.close()

    print(f"EDA figures saved to {OUT}")


if __name__ == "__main__":
    main()
