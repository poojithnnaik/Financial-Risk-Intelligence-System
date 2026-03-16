import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  CREDIT SCORE — EDA")
print("="*55)

df = pd.read_csv("data/Credit_Score_Classification_Dataset.csv")

print(f"\n Total rows    : {len(df):,}")
print(f" Total columns : {df.shape[1]}")

print("\n── Column Types ──────────────────────────────────────")
print(df.dtypes)

print("\n── First 5 Rows ──────────────────────────────────────")
print(df.head())

print("\n── Statistical Summary ───────────────────────────────")
print(df.describe(include="all").round(2))

print("\n── Null Values ───────────────────────────────────────")
nulls = df.isnull().sum()
print(nulls)
if nulls.sum() == 0:
    print(" No nulls found — clean dataset!")
else:
    print(f" WARNING: {nulls.sum()} null values found — will handle in preprocessing")

print("\n── Credit Score Distribution ─────────────────────────")
counts = df["Credit Score"].value_counts()
print(counts)
total  = len(df)
for label, count in counts.items():
    print(f" {label:<10}: {count:>4}  ({count/total*100:.1f}%)")

print("\n── Numeric Feature Summary by Credit Score ───────────")
numeric_cols = df.select_dtypes(include="number").columns.tolist()
if numeric_cols:
    print(df.groupby("Credit Score")[numeric_cols].mean().round(2))

print("\n── Categorical Columns ───────────────────────────────")
cat_cols = df.select_dtypes(include="object").columns.tolist()
cat_cols = [c for c in cat_cols if c != "Credit Score"]
for col in cat_cols:
    print(f"\n {col}:")
    print(df[col].value_counts())

print("\n Generating charts...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Credit Score Classification — EDA", fontsize=16, fontweight="bold")

colors = ["#E24B4A", "#EF9F27", "#1D9E75"]
labels = counts.index.tolist()
values = counts.values.tolist()
axes[0, 0].bar(labels, values, color=colors[:len(labels)])
axes[0, 0].set_title("Credit Score Distribution")
axes[0, 0].set_ylabel("Count")
for i, v in enumerate(values):
    axes[0, 0].text(i, v + 1, str(v), ha="center", fontweight="bold")

if "Age" in df.columns:
    for i, (label, color) in enumerate(zip(counts.index, colors)):
        subset = df[df["Credit Score"] == label]["Age"]
        axes[0, 1].hist(subset, bins=15, alpha=0.6,
                        color=color, label=label)
    axes[0, 1].set_title("Age Distribution by Credit Score")
    axes[0, 1].set_xlabel("Age")
    axes[0, 1].legend()

if "Income" in df.columns:
    groups = [df[df["Credit Score"] == label]["Income"].values
              for label in counts.index]
    axes[0, 2].boxplot(groups, tick_labels=counts.index.tolist(),
                       patch_artist=True)
    axes[0, 2].set_title("Income by Credit Score")
    axes[0, 2].set_ylabel("Income ($)")

if "Education" in df.columns:
    edu_score = df.groupby(["Education", "Credit Score"]).size().unstack(fill_value=0)
    edu_score.plot(kind="bar", ax=axes[1, 0], color=colors[:len(edu_score.columns)])
    axes[1, 0].set_title("Education vs Credit Score")
    axes[1, 0].tick_params(axis="x", rotation=20)
    axes[1, 0].legend(fontsize=8)

if "Home Ownership" in df.columns:
    home_score = df.groupby(["Home Ownership", "Credit Score"]).size().unstack(fill_value=0)
    home_score.plot(kind="bar", ax=axes[1, 1], color=colors[:len(home_score.columns)])
    axes[1, 1].set_title("Home Ownership vs Credit Score")
    axes[1, 1].tick_params(axis="x", rotation=15)
    axes[1, 1].legend(fontsize=8)

if numeric_cols:
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[1, 2], linewidths=0.5, annot_kws={"size": 9})
    axes[1, 2].set_title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("outputs/credit_eda_charts.png", dpi=150, bbox_inches="tight")
print(" Charts saved → outputs/credit_eda_charts.png")
plt.show()

print("\n EDA Complete! Next: python phase3_credit_preprocessing.py")