import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  FRAUD DETECTION — EDA")
print("="*55)

df = pd.read_csv("data/credit_card_fraud_10k.csv")

print(f"\n Total rows    : {len(df):,}")
print(f" Total columns : {df.shape[1]}")

print("\n── Column Types ──────────────────────────────────────")
print(df.dtypes)

print("\n── First 5 Rows ──────────────────────────────────────")
print(df.head())

print("\n── Statistical Summary ───────────────────────────────")
print(df.describe().round(2))

print("\n── Null Values ───────────────────────────────────────")
nulls = df.isnull().sum()
print(nulls)
if nulls.sum() == 0:
    print(" No nulls found — clean dataset!")

print("\n── Fraud vs Legitimate ───────────────────────────────")
counts    = df["is_fraud"].value_counts()
fraud_pct = counts[1] / len(df) * 100
legit_pct = counts[0] / len(df) * 100
print(f" Legitimate : {counts[0]:,}  ({legit_pct:.1f}%)")
print(f" Fraud      : {counts[1]:,}  ({fraud_pct:.1f}%)")
print(f"\n WARNING: Only {fraud_pct:.1f}% fraud — class imbalance!")
print(          "          Will be fixed with SMOTE in Phase 3")

print("\n── Fraud Rate by Merchant Category ───────────────────")
cat_fraud = df.groupby("merchant_category")["is_fraud"].agg(
    Total="count", Frauds="sum"
)
cat_fraud["Fraud_Rate_%"] = (
    cat_fraud["Frauds"] / cat_fraud["Total"] * 100
).round(2)
print(cat_fraud.sort_values("Fraud_Rate_%", ascending=False))

print("\n Generating charts...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Fraud Detection — EDA", fontsize=16, fontweight="bold")

counts = df["is_fraud"].value_counts()
axes[0, 0].bar(["Legitimate", "Fraud"], [counts[0], counts[1]],
               color=["#1D9E75", "#E24B4A"])
axes[0, 0].set_title("Class Distribution")
axes[0, 0].set_ylabel("Count")
for i, v in enumerate([counts[0], counts[1]]):
    axes[0, 0].text(i, v + 50, str(v), ha="center", fontweight="bold")

fraud_df = df[df["is_fraud"] == 1]
legit_df = df[df["is_fraud"] == 0]

axes[0, 1].boxplot(
    [legit_df["amount"], fraud_df["amount"]],
    labels=["Legitimate", "Fraud"],
    patch_artist=True,
    boxprops=dict(facecolor="#1D9E75"),
)
axes[0, 1].set_title("Transaction Amount")
axes[0, 1].set_ylabel("Amount ($)")

axes[0, 2].hist(legit_df["transaction_hour"], bins=24,
                alpha=0.6, color="#1D9E75", label="Legitimate")
axes[0, 2].hist(fraud_df["transaction_hour"], bins=24,
                alpha=0.8, color="#E24B4A", label="Fraud")
axes[0, 2].set_title("Transaction Hour")
axes[0, 2].set_xlabel("Hour (0–23)")
axes[0, 2].legend()

cat_fraud_sorted = cat_fraud.sort_values("Fraud_Rate_%", ascending=False)
bars = axes[1, 0].bar(cat_fraud_sorted.index,
                      cat_fraud_sorted["Fraud_Rate_%"],
                      color="#378ADD")
axes[1, 0].set_title("Fraud Rate by Category (%)")
axes[1, 0].set_ylabel("Fraud %")
axes[1, 0].tick_params(axis="x", rotation=15)
for bar, val in zip(bars, cat_fraud_sorted["Fraud_Rate_%"]):
    axes[1, 0].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.05,
                    f"{val:.1f}%", ha="center", fontsize=9)

axes[1, 1].hist(legit_df["device_trust_score"], bins=20,
                alpha=0.6, color="#1D9E75", label="Legitimate")
axes[1, 1].hist(fraud_df["device_trust_score"], bins=20,
                alpha=0.8, color="#E24B4A", label="Fraud")
axes[1, 1].set_title("Device Trust Score")
axes[1, 1].set_xlabel("Trust Score (0–100)")
axes[1, 1].legend()

numeric_cols = ["amount", "transaction_hour", "foreign_transaction",
                "location_mismatch", "device_trust_score",
                "velocity_last_24h", "cardholder_age", "is_fraud"]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1, 2], linewidths=0.5, annot_kws={"size": 8})
axes[1, 2].set_title("Correlation Heatmap")
axes[1, 2].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("outputs/eda_charts.png", dpi=150, bbox_inches="tight")
print(" Charts saved → outputs/eda_charts.png")
plt.show()

print("\n EDA Complete! Next: python phase3_preprocessing.py")