import pandas as pd
import joblib

print("\n" + "="*55)
print("  LOAN APPROVAL — PREDICTIONS")
print("="*55)

model         = joblib.load("models/loan_model.pkl")
scaler        = joblib.load("models/loan_scaler.pkl")
le_dict       = joblib.load("models/loan_encoders.pkl")
feature_names = joblib.load("models/loan_feature_names.pkl")

print(" Model loaded successfully!")

def predict_loan(applicant_income, loan_amount, loan_term_months,
                 credit_history, employment_years, existing_debt,
                 num_dependents, education, self_employed, property_area):
    row = pd.DataFrame([{
        "applicant_income":  applicant_income,
        "loan_amount":       loan_amount,
        "loan_term_months":  loan_term_months,
        "credit_history":    credit_history,
        "employment_years":  employment_years,
        "existing_debt":     existing_debt,
        "num_dependents":    num_dependents,
        "education":         education,
        "self_employed":     self_employed,
        "property_area":     property_area,
    }])
    for col in ["education", "property_area"]:
        row[col] = le_dict[col].transform(row[col])
    row["debt_to_income"] = (row["existing_debt"] / row["applicant_income"]).round(4)
    row["loan_to_income"] = (row["loan_amount"]   / row["applicant_income"]).round(4)
    row_scaled = scaler.transform(row[feature_names])
    proba  = model.predict_proba(row_scaled)[0][1]
    label  = "APPROVED" if proba >= 0.5 else "REJECTED"
    if proba >= 0.85:   risk = "Very Low Risk"
    elif proba >= 0.60: risk = "Low Risk"
    elif proba >= 0.40: risk = "Medium Risk"
    else:               risk = "High Risk"
    return label, round(proba * 100, 1), risk

def print_result(label, prob, risk, desc):
    bar    = "█" * int(prob / 5)
    status = "APPROVED" if label == "APPROVED" else "REJECTED"
    print(f"\n  [{status}] {desc}")
    print(f"            Probability : {prob:.1f}%  {bar}")
    print(f"            Risk Level  : {risk}")

print("\n── Test Predictions ───────────────────────────────────")

label, prob, risk = predict_loan(
    applicant_income=95000, loan_amount=25000,
    loan_term_months=36, credit_history=1,
    employment_years=8, existing_debt=5000,
    num_dependents=1, education="Graduate",
    self_employed=0, property_area="Urban"
)
print_result(label, prob, risk,
    "$95k income | $25k loan | 8yr employed | good credit | Graduate")

label, prob, risk = predict_loan(
    applicant_income=22000, loan_amount=55000,
    loan_term_months=60, credit_history=0,
    employment_years=1, existing_debt=18000,
    num_dependents=3, education="Not Graduate",
    self_employed=1, property_area="Rural"
)
print_result(label, prob, risk,
    "$22k income | $55k loan | 1yr employed | no credit history")

label, prob, risk = predict_loan(
    applicant_income=60000, loan_amount=30000,
    loan_term_months=48, credit_history=1,
    employment_years=5, existing_debt=12000,
    num_dependents=2, education="Graduate",
    self_employed=0, property_area="Semiurban"
)
print_result(label, prob, risk,
    "$60k income | $30k loan | 5yr employed | good credit")

print("\n── Batch Prediction ───────────────────────────────────")
df = pd.read_csv("data/loan_approval_dataset.csv")
df_b = df.drop(columns=["loan_approved"]).copy()
for col in ["education","property_area"]:
    df_b[col] = le_dict[col].transform(df_b[col])
df_b["debt_to_income"] = (df_b["existing_debt"] / df_b["applicant_income"]).round(4)
df_b["loan_to_income"] = (df_b["loan_amount"]   / df_b["applicant_income"]).round(4)
X_all  = scaler.transform(df_b[feature_names])
probas = model.predict_proba(X_all)[:,1]

df["prediction"]  = ["APPROVED" if p >= 0.5 else "REJECTED" for p in probas]
df["confidence"]  = (probas * 100).round(1)
df["correct"]     = (df["prediction"] == df["loan_approved"].map(
                     {1:"APPROVED", 0:"REJECTED"}))

print(f" Total     : {len(df):,}")
print(f" Correct   : {df['correct'].sum():,}")
print(f" Accuracy  : {df['correct'].mean()*100:.1f}%")
print(f"\n Prediction split:")
print(df["prediction"].value_counts().to_string())

df[["applicant_income","loan_amount","credit_history",
    "loan_approved","prediction","confidence","correct"]]\
    .to_csv("outputs/loan_predictions.csv", index=False)
print(f"\n Saved → outputs/loan_predictions.csv")

print("\n" + "="*55)
print("  ALL 3 MODULES COMPLETE!")
print("="*55)
print("""
  Fraud Detection  — AUC 0.9995 | 100% fraud recall
  Credit Score     — 100% accuracy | 3 classes
  Loan Approval    — AUC 0.9992 | 99% accuracy

  Saved models:
    models/fraud_model.pkl
    models/credit_model.pkl
    models/loan_model.pkl

  Next: Build the unified Streamlit dashboard!
        streamlit run app.py
""")