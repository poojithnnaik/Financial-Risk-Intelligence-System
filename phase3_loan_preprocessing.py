import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

os.makedirs("models", exist_ok=True)

print("\n" + "="*55)
print("  LOAN APPROVAL — PREPROCESSING")
print("="*55)

df = pd.read_csv("data/loan_approval_dataset.csv")
print(f"\n Loaded {len(df):,} rows")

print("\n── Step 2: Encoding categorical columns ──────────────")
le_dict = {}
for col in ["education", "property_area"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f" {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

print("\n── Step 3: Feature Engineering ───────────────────────")
df["debt_to_income"] = (df["existing_debt"] / df["applicant_income"]).round(4)
df["loan_to_income"] = (df["loan_amount"]   / df["applicant_income"]).round(4)
print(" Created: debt_to_income ratio")
print(" Created: loan_to_income ratio")

print("\n── Step 4: Splitting Features & Target ───────────────")
X = df.drop(columns=["loan_approved"])
y = df["loan_approved"]
print(f" Features : {list(X.columns)}")
print(f" X shape  : {X.shape}")

print("\n── Step 5: Train / Test Split ────────────────────────")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f" Training : {X_train.shape[0]} rows")
print(f" Test     : {X_test.shape[0]} rows")

print("\n── Step 6: Scaling ───────────────────────────────────")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print(" Scaled all features")

print("\n── Step 7: SMOTE for class imbalance ─────────────────")
print(f" Before: Approved={sum(y_train==1)} | Rejected={sum(y_train==0)}")
smote = SMOTE(random_state=42, sampling_strategy=0.5)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print(f" After : Approved={sum(y_train_res==1)} | Rejected={sum(y_train_res==0)}")

print("\n── Step 8: Saving ────────────────────────────────────")
joblib.dump(X_train_res,       "models/loan_X_train.pkl")
joblib.dump(X_test_scaled,     "models/loan_X_test.pkl")
joblib.dump(y_train_res,       "models/loan_y_train.pkl")
joblib.dump(y_test,            "models/loan_y_test.pkl")
joblib.dump(scaler,            "models/loan_scaler.pkl")
joblib.dump(le_dict,           "models/loan_encoders.pkl")
joblib.dump(list(X.columns),   "models/loan_feature_names.pkl")
print(" All files saved to models/")

print("\n Preprocessing done!")
print(" Next: python phase4_loan_training.py")