import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  LOAN APPROVAL — EDA")
print("="*55)

df = pd.read_csv("data/loan_approval_dataset.csv")
print(f"\n Total rows    : {len(df):,}")
print(f" Total columns : {df.shape[1]}")

print("\n── Column Types ──────────────────────────────────────")
print(df.dtypes)

print("\n── First 5 Rows ──────────────────────────────────────")
print(df.head())

print("\n── Null Values ───────────────────────────────────────")
nulls = df.isnull().sum()
print(nulls)
if nulls.sum() == 0:
    print(" No nulls — clean dataset!")

print("\n── Loan Approval Distribution ────────────────────────")
counts = df["loan_approved"].value_counts()
print(f" Approved : {counts[1]:,} ({counts[1]/len(df)*100:.1f}%)")
print(f" Rejected : {counts[0]:,} ({counts[0]/len(df)*100:.1f}%)")

print("\n── Numeric Averages by Approval Status ───────────────")
numeric_cols = ["applicant_income","loan_amount","employment_years",
                "existing_debt","num_dependents"]
print(df.groupby("loan_approved")[numeric_cols].mean().round(0))

print("\n── Categorical Breakdown ─────────────────────────────")
for col in ["education","self_employed","property_area","credit_history"]:
    print(f"\n {col}:")
    print(df.groupby(col)["loan_approved"].mean().round(3))

print("\n Generating charts...")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Loan Approval — EDA", fontsize=16, fontweight="bold")

axes[0,0].bar(["Approved","Rejected"],[counts[1],counts[0]],
              color=["#1D9E75","#E24B4A"])
axes[0,0].set_title("Approval Distribution")
for i,v in enumerate([counts[1],counts[0]]):
    axes[0,0].text(i, v+5, str(v), ha="center", fontweight="bold")

approved = df[df["loan_approved"]==1]
rejected = df[df["loan_approved"]==0]
axes[0,1].hist(rejected["applicant_income"],bins=30,alpha=0.6,
               color="#E24B4A",label="Rejected")
axes[0,1].hist(approved["applicant_income"],bins=30,alpha=0.6,
               color="#1D9E75",label="Approved")
axes[0,1].set_title("Income Distribution")
axes[0,1].legend()

axes[0,2].hist(rejected["loan_amount"],bins=30,alpha=0.6,
               color="#E24B4A",label="Rejected")
axes[0,2].hist(approved["loan_amount"],bins=30,alpha=0.6,
               color="#1D9E75",label="Approved")
axes[0,2].set_title("Loan Amount Distribution")
axes[0,2].legend()

ch = df.groupby("credit_history")["loan_approved"].mean()
axes[1,0].bar(["No History","Has History"],[ch[0],ch[1]],
              color=["#E24B4A","#1D9E75"])
axes[1,0].set_title("Approval Rate by Credit History")
axes[1,0].set_ylabel("Approval Rate")

edu = df.groupby("education")["loan_approved"].mean()
axes[1,1].bar(edu.index, edu.values, color=["#378ADD","#1D9E75"])
axes[1,1].set_title("Approval Rate by Education")
axes[1,1].set_ylabel("Approval Rate")

numeric = ["applicant_income","loan_amount","employment_years",
           "existing_debt","credit_history","loan_approved"]
sns.heatmap(df[numeric].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", ax=axes[1,2], annot_kws={"size":8})
axes[1,2].set_title("Correlation Heatmap")
axes[1,2].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("outputs/loan_eda_charts.png", dpi=150, bbox_inches="tight")
print(" Saved → outputs/loan_eda_charts.png")
plt.show()
print("\n EDA done! Next: python phase3_loan_preprocessing.py")