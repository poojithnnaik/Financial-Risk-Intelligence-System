import pandas as pd
import joblib

print("\n" + "="*55)
print("  FRAUD DETECTION — PREDICTIONS")
print("="*55)

model         = joblib.load("models/fraud_model.pkl")
scaler        = joblib.load("models/fraud_scaler.pkl")
le            = joblib.load("models/fraud_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")

print(" Model loaded successfully!")

def predict_transaction(amount, hour, merchant_category,
                        foreign, location_mismatch,
                        device_trust, velocity, age):
    row = pd.DataFrame([{
        "amount":              amount,
        "transaction_hour":    hour,
        "merchant_category":   merchant_category,
        "foreign_transaction": foreign,
        "location_mismatch":   location_mismatch,
        "device_trust_score":  device_trust,
        "velocity_last_24h":   velocity,
        "cardholder_age":      age
    }])
    row["merchant_category"] = le.transform(row["merchant_category"])
    row_scaled = scaler.transform(row[feature_names])
    proba = model.predict_proba(row_scaled)[0][1]
    label = "FRAUD" if proba >= 0.5 else "LEGITIMATE"
    if proba >= 0.80:   risk = "CRITICAL"
    elif proba >= 0.50: risk = "HIGH"
    elif proba >= 0.20: risk = "MEDIUM"
    else:               risk = "LOW"
    return label, round(proba * 100, 2), risk

def print_result(label, prob, risk, desc):
    bar    = "█" * int(prob / 5)
    status = "ALERT" if label == "FRAUD" else "SAFE "
    print(f"\n  [{status}] {desc}")
    print(f"          Result      : {label}")
    print(f"          Probability : {prob:.1f}%  {bar}")
    print(f"          Risk Level  : {risk}")

print("\n── Test Predictions ───────────────────────────────────")

label, prob, risk = predict_transaction(
    amount=950.0, hour=2, merchant_category="Electronics",
    foreign=1, location_mismatch=1,
    device_trust=15, velocity=9, age=31
)
print_result(label, prob, risk,
    "Late night $950 Electronics | foreign + location mismatch + untrusted device")

label, prob, risk = predict_transaction(
    amount=45.0, hour=13, merchant_category="Grocery",
    foreign=0, location_mismatch=0,
    device_trust=85, velocity=2, age=45
)
print_result(label, prob, risk,
    "Afternoon $45 Grocery | local + matched + trusted device")

label, prob, risk = predict_transaction(
    amount=300.0, hour=22, merchant_category="Travel",
    foreign=1, location_mismatch=0,
    device_trust=55, velocity=4, age=28
)
print_result(label, prob, risk,
    "Evening $300 Travel | foreign but location matched")

print("\n── Batch Prediction on Full Dataset ───────────────────")
df = pd.read_csv("data/credit_card_fraud_10k.csv")
df_batch = df.drop(columns=["transaction_id", "is_fraud"]).copy()
df_batch["merchant_category"] = le.transform(df_batch["merchant_category"])
X_all  = scaler.transform(df_batch[feature_names])
probas = model.predict_proba(X_all)[:, 1]

df["fraud_probability"] = (probas * 100).round(2)
df["prediction"]        = ["FRAUD" if p >= 0.5 else "LEGITIMATE" for p in probas]
df["risk_level"]        = pd.cut(
    probas,
    bins=[-0.01, 0.20, 0.50, 0.80, 1.01],
    labels=["Low", "Medium", "High", "Critical"]
)

print(f" Total transactions  : {len(df):,}")
print(f" Flagged as FRAUD    : {(df['prediction']=='FRAUD').sum()}")
print(f" Actual fraud in data: {df['is_fraud'].sum()}")
print(f"\n Risk Level Breakdown:")
print(df["risk_level"].value_counts().to_string())

df[["transaction_id", "amount", "merchant_category",
    "is_fraud", "fraud_probability", "prediction", "risk_level"]]\
    .to_csv("outputs/predictions.csv", index=False)
print(f"\n Predictions saved → outputs/predictions.csv")

print("\n" + "="*55)
print("  ALL 6 PHASES COMPLETE!")
print("="*55)
print("""
  What you built:
    Phase 2 — Explored 10,000 transactions
    Phase 3 — Balanced data with SMOTE
    Phase 4 — Trained XGBoost (AUC 0.9995)
    Phase 5 — 100% fraud recall, 0 missed
    Phase 6 — Live predictions working

  Saved files:
    models/fraud_model.pkl
    outputs/eda_charts.png
    outputs/feature_importance.png
    outputs/evaluation_charts.png
    outputs/predictions.csv

  Next: Build the Streamlit dashboard!
""")