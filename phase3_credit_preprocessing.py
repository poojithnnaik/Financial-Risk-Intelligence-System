import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

os.makedirs("models", exist_ok=True)

print("\n" + "="*55)
print("  CREDIT SCORE — PREPROCESSING")
print("="*55)

df = pd.read_csv("data/Credit_Score_Classification_Dataset.csv")
print(f"\n Loaded {len(df):,} rows")

print("\n── Step 2: Encoding categorical columns ──────────────")
le_dict = {}
cat_cols = ["Gender", "Education", "Marital Status", "Home Ownership"]
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f" {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

print("\n── Step 3: Encoding target column ───────────────────")
le_target = LabelEncoder()
df["Credit Score"] = le_target.fit_transform(df["Credit Score"])
print(f" Target mapping: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

print("\n── Step 4: Splitting Features & Target ───────────────")
X = df.drop(columns=["Credit Score"])
y = df["Credit Score"]
print(f" Features : {list(X.columns)}")
print(f" X shape  : {X.shape}")
print(f" y shape  : {y.shape}")

print("\n── Step 5: Train / Test Split (80% / 20%) ────────────")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f" Training set : {X_train.shape[0]} rows")
print(f" Test set     : {X_test.shape[0]} rows")

print("\n── Step 6: Scaling Features ──────────────────────────")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print(" Scaled all numeric features")

print("\n── Step 7: Saving Everything ─────────────────────────")
joblib.dump(X_train_scaled,      "models/credit_X_train.pkl")
joblib.dump(X_test_scaled,       "models/credit_X_test.pkl")
joblib.dump(y_train,             "models/credit_y_train.pkl")
joblib.dump(y_test,              "models/credit_y_test.pkl")
joblib.dump(scaler,              "models/credit_scaler.pkl")
joblib.dump(le_dict,             "models/credit_encoders.pkl")
joblib.dump(le_target,           "models/credit_target_encoder.pkl")
joblib.dump(list(X.columns),     "models/credit_feature_names.pkl")

print(" Saved all model files to models/")
print("\n Preprocessing complete!")
print(" Next: python phase4_credit_training.py")