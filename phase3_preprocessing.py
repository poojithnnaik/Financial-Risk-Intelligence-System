import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

os.makedirs("models", exist_ok=True)

print("\n" + "="*55)
print("  FRAUD DETECTION — PREPROCESSING")
print("="*55)

df = pd.read_csv("data/credit_card_fraud_10k.csv")
print(f"\n Loaded {len(df):,} rows")

print("\n── Step 2: Dropping transaction_id ───────────────────")
df = df.drop(columns=["transaction_id"])
print(" Dropped: transaction_id")

print("\n── Step 3: Encoding merchant_category ────────────────")
le = LabelEncoder()
df["merchant_category"] = le.fit_transform(df["merchant_category"])
mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print(f" Categories mapped: {mapping}")

print("\n── Step 4: Splitting Features & Target ───────────────")
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]
print(f" Features (X) shape : {X.shape}")
print(f" Target  (y) shape  : {y.shape}")
print(f" Feature columns    : {list(X.columns)}")

print("\n── Step 5: Train / Test Split (80% / 20%) ────────────")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f" Training set : {X_train.shape[0]:,} rows")
print(f" Test set     : {X_test.shape[0]:,} rows")
print(f" Train fraud  : {y_train.sum()} ({y_train.mean()*100:.1f}%)")
print(f" Test fraud   : {y_test.sum()}  ({y_test.mean()*100:.1f}%)")

print("\n── Step 6: Scaling Features ──────────────────────────")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print(" Scaled all numeric features")
print(" fit_transform on train only — no data leakage")

print("\n── Step 7: Applying SMOTE ────────────────────────────")
print(f" Before SMOTE — Legit: {sum(y_train==0):,} | Fraud: {sum(y_train==1)}")
smote = SMOTE(random_state=42, sampling_strategy=0.3)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print(f" After SMOTE  — Legit: {sum(y_train_res==0):,} | Fraud: {sum(y_train_res==1):,}")
print(" SMOTE applied to training data ONLY")

print("\n── Step 8: Saving Everything ─────────────────────────")
joblib.dump(X_train_res,       "models/X_train.pkl")
joblib.dump(X_test_scaled,     "models/X_test.pkl")
joblib.dump(y_train_res,       "models/y_train.pkl")
joblib.dump(y_test,            "models/y_test.pkl")
joblib.dump(scaler,            "models/fraud_scaler.pkl")
joblib.dump(le,                "models/fraud_encoder.pkl")
joblib.dump(list(X.columns),   "models/feature_names.pkl")

print(" Saved: X_train, X_test, y_train, y_test")
print(" Saved: fraud_scaler.pkl, fraud_encoder.pkl")
print(" Saved: feature_names.pkl")

print("\n Preprocessing complete!")
print(" Next step: python phase4_training.py")