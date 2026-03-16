import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Financial Risk Intelligence System",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.metric-card {
    background: #1C1F2A; border-radius: 10px;
    padding: 16px; border: 1px solid #2A2D3A;
}
.approved { color: #1D9E75; font-weight: bold; font-size: 20px; }
.rejected { color: #E24B4A; font-weight: bold; font-size: 20px; }
.fraud    { color: #E24B4A; font-weight: bold; font-size: 20px; }
.legit    { color: #1D9E75; font-weight: bold; font-size: 20px; }
.high-cs  { color: #1D9E75; font-weight: bold; font-size: 20px; }
.low-cs   { color: #E24B4A; font-weight: bold; font-size: 20px; }
.avg-cs   { color: #EF9F27; font-weight: bold; font-size: 20px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🛡️ FRIS")
    st.markdown("**Financial Risk Intelligence System**")
    st.divider()
    module = st.selectbox("Select Module", [
        "🔴 Fraud Detection",
        "🟢 Loan Approval",
        "🔵 Credit Score"
    ])
    st.divider()
    st.caption("Models trained on real ML pipelines")
    st.caption("XGBoost · Random Forest · Gradient Boosting")

st.title("🛡️ Financial Risk Intelligence System")
st.caption("Three AI-powered modules — Fraud Detection | Loan Approval | Credit Score")
st.divider()

# ── FRAUD DETECTION ───────────────────────────────────────────
if "Fraud" in module:
    st.header("🔴 Credit Card Fraud Detection")

    if not os.path.exists("models/fraud_model.pkl"):
        st.error("Model not found. Run phase4_training.py first.")
        st.stop()

    model         = joblib.load("models/fraud_model.pkl")
    scaler        = joblib.load("models/fraud_scaler.pkl")
    le            = joblib.load("models/fraud_encoder.pkl")
    feature_names = joblib.load("models/feature_names.pkl")

    m1, m2, m3 = st.columns(3)
    m1.metric("Model", "XGBoost")
    m2.metric("ROC-AUC", "0.9995")
    m3.metric("Fraud Recall", "100%")
    st.divider()

    st.subheader("Enter Transaction Details")
    c1, c2, c3 = st.columns(3)
    with c1:
        amount   = st.number_input("Transaction Amount ($)", 0.0, 5000.0, 150.0)
        hour     = st.slider("Transaction Hour", 0, 23, 14)
        merchant = st.selectbox("Merchant Category",
                    ["Electronics","Travel","Grocery","Food","Clothing"])
    with c2:
        foreign   = st.selectbox("Foreign Transaction", [0, 1],
                      format_func=lambda x: "Yes" if x else "No")
        loc_miss  = st.selectbox("Location Mismatch", [0, 1],
                      format_func=lambda x: "Yes" if x else "No")
        device    = st.slider("Device Trust Score", 0, 100, 70)
    with c3:
        velocity  = st.slider("Transactions Last 24h", 0, 15, 2)
        age       = st.slider("Cardholder Age", 18, 70, 40)

    if st.button("🔍 Analyse Transaction", type="primary"):
        row = pd.DataFrame([{
            "amount": amount, "transaction_hour": hour,
            "merchant_category": merchant,
            "foreign_transaction": foreign,
            "location_mismatch": loc_miss,
            "device_trust_score": device,
            "velocity_last_24h": velocity,
            "cardholder_age": age
        }])
        row["merchant_category"] = le.transform(row["merchant_category"])
        scaled = scaler.transform(row[feature_names])
        proba  = model.predict_proba(scaled)[0][1]
        label  = "FRAUD" if proba >= 0.5 else "LEGITIMATE"

        st.divider()
        r1, r2, r3 = st.columns(3)
        css = "fraud" if label == "FRAUD" else "legit"
        r1.markdown(f"**Verdict**<br><span class='{css}'>{label}</span>",
                    unsafe_allow_html=True)
        r2.metric("Fraud Probability", f"{proba*100:.1f}%")
        risk = "CRITICAL" if proba>=0.8 else "HIGH" if proba>=0.5 \
               else "MEDIUM" if proba>=0.2 else "LOW"
        r3.metric("Risk Level", risk)

        fig, ax = plt.subplots(figsize=(6, 1.2))
        color = "#E24B4A" if proba >= 0.5 else "#1D9E75"
        ax.barh([""], [proba], color=color, height=0.5)
        ax.barh([""], [1-proba], left=[proba],
                color="#2A2D3A", height=0.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0%","25%","50%","75%","100%"])
        ax.set_title(f"Fraud Probability: {proba*100:.1f}%")
        ax.axvline(x=0.5, color="white", linestyle="--", alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()
    st.subheader("Batch Prediction — Upload CSV")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        df_b = df.copy()
        if "transaction_id" in df_b.columns:
            df_b = df_b.drop(columns=["transaction_id"])
        if "is_fraud" in df_b.columns:
            df_b = df_b.drop(columns=["is_fraud"])
        df_b["merchant_category"] = le.transform(df_b["merchant_category"])
        scaled_all = scaler.transform(df_b[feature_names])
        probas     = model.predict_proba(scaled_all)[:,1]
        df["fraud_probability"] = (probas*100).round(2)
        df["prediction"]        = ["FRAUD" if p>=0.5 else "LEGIT" for p in probas]
        df["risk_level"]        = pd.cut(probas,
            bins=[-0.01,0.2,0.5,0.8,1.01],
            labels=["Low","Medium","High","Critical"])
        k1,k2,k3 = st.columns(3)
        k1.metric("Total Transactions", f"{len(df):,}")
        k2.metric("Flagged Fraud", str((df["prediction"]=="FRAUD").sum()))
        k3.metric("Fraud Rate", f"{(df['prediction']=='FRAUD').mean()*100:.1f}%")
        st.dataframe(df[["fraud_probability","prediction","risk_level"]].head(20),
                     use_container_width=True)
        st.download_button("📥 Download Results",
            df.to_csv(index=False).encode(),
            "fraud_results.csv", "text/csv")

# ── LOAN APPROVAL ─────────────────────────────────────────────
elif "Loan" in module:
    st.header("🟢 Loan Approval Prediction")

    if not os.path.exists("models/loan_model.pkl"):
        st.error("Model not found. Run phase4_loan_training.py first.")
        st.stop()

    model         = joblib.load("models/loan_model.pkl")
    scaler        = joblib.load("models/loan_scaler.pkl")
    le_dict       = joblib.load("models/loan_encoders.pkl")
    feature_names = joblib.load("models/loan_feature_names.pkl")

    m1,m2,m3 = st.columns(3)
    m1.metric("Model", "Gradient Boosting")
    m2.metric("ROC-AUC", "0.9992")
    m3.metric("Accuracy", "99.8%")
    st.divider()

    st.subheader("Enter Applicant Details")
    c1, c2, c3 = st.columns(3)
    with c1:
        income     = st.number_input("Applicant Income ($)", 10000, 300000, 60000, step=1000)
        loan_amt   = st.number_input("Loan Amount ($)", 1000, 100000, 25000, step=500)
        loan_term  = st.selectbox("Loan Term (months)", [12,24,36,48,60])
    with c2:
        credit_his = st.selectbox("Credit History",
                       [1,0], format_func=lambda x: "Good" if x else "No History")
        emp_years  = st.slider("Employment Years", 0, 30, 5)
        debt       = st.number_input("Existing Debt ($)", 0, 100000, 5000, step=500)
    with c3:
        dependents = st.slider("Number of Dependents", 0, 5, 1)
        education  = st.selectbox("Education", ["Graduate","Not Graduate"])
        self_emp   = st.selectbox("Self Employed",
                       [0,1], format_func=lambda x: "Yes" if x else "No")
        prop_area  = st.selectbox("Property Area", ["Urban","Semiurban","Rural"])

    if st.button("🏦 Check Loan Eligibility", type="primary"):
        row = pd.DataFrame([{
            "applicant_income": income, "loan_amount": loan_amt,
            "loan_term_months": loan_term, "credit_history": credit_his,
            "employment_years": emp_years, "existing_debt": debt,
            "num_dependents": dependents, "education": education,
            "self_employed": self_emp, "property_area": prop_area
        }])
        for col in ["education","property_area"]:
            row[col] = le_dict[col].transform(row[col])
        row["debt_to_income"] = (row["existing_debt"] / row["applicant_income"]).round(4)
        row["loan_to_income"] = (row["loan_amount"]   / row["applicant_income"]).round(4)
        scaled = scaler.transform(row[feature_names])
        proba  = model.predict_proba(scaled)[0][1]
        label  = "APPROVED" if proba >= 0.5 else "REJECTED"

        st.divider()
        r1,r2,r3 = st.columns(3)
        css = "approved" if label == "APPROVED" else "rejected"
        r1.markdown(f"**Decision**<br><span class='{css}'>{label}</span>",
                    unsafe_allow_html=True)
        r2.metric("Approval Probability", f"{proba*100:.1f}%")
        dti = round(debt/income*100, 1)
        r3.metric("Debt-to-Income Ratio", f"{dti}%",
                  delta="Good" if dti < 40 else "High",
                  delta_color="normal" if dti < 40 else "inverse")

        st.info(f"""
        **Key factors in this decision:**
        - Debt-to-income ratio: {dti}% {'✅' if dti < 40 else '⚠️'}
        - Credit history: {'Good ✅' if credit_his else 'No history ⚠️'}
        - Employment: {emp_years} years {'✅' if emp_years > 3 else '⚠️'}
        - Income vs loan: {'Comfortable ✅' if income > loan_amt*2 else 'Stretched ⚠️'}
        """)

# ── CREDIT SCORE ──────────────────────────────────────────────
else:
    st.header("🔵 Credit Score Classification")

    if not os.path.exists("models/credit_model.pkl"):
        st.error("Model not found. Run phase4_credit_training.py first.")
        st.stop()

    model         = joblib.load("models/credit_model.pkl")
    scaler        = joblib.load("models/credit_scaler.pkl")
    le_dict       = joblib.load("models/credit_encoders.pkl")
    le_target     = joblib.load("models/credit_target_encoder.pkl")
    feature_names = joblib.load("models/credit_feature_names.pkl")

    m1,m2,m3 = st.columns(3)
    m1.metric("Model", "Gradient Boosting")
    m2.metric("Accuracy", "100%")
    m3.metric("Classes", "High / Average / Low")
    st.divider()

    st.subheader("Enter Customer Profile")
    c1, c2 = st.columns(2)
    with c1:
        age        = st.slider("Age", 18, 70, 35)
        gender     = st.selectbox("Gender", ["Male","Female"])
        income     = st.number_input("Annual Income ($)", 10000, 300000, 75000, step=1000)
        education  = st.selectbox("Education Level", [
                       "High School Diploma","Associate's Degree",
                       "Bachelor's Degree","Master's Degree","Doctorate"])
    with c2:
        marital    = st.selectbox("Marital Status", ["Single","Married"])
        children   = st.slider("Number of Children", 0, 5, 0)
        home       = st.selectbox("Home Ownership", ["Owned","Rented"])

    if st.button("📊 Predict Credit Score", type="primary"):
        row = pd.DataFrame([{
            "Age": age, "Gender": gender, "Income": income,
            "Education": education, "Marital Status": marital,
            "Number of Children": children, "Home Ownership": home
        }])
        for col in ["Gender","Education","Marital Status","Home Ownership"]:
            row[col] = le_dict[col].transform(row[col])
        scaled = scaler.transform(row[feature_names])
        pred   = model.predict(scaled)[0]
        label  = le_target.inverse_transform([pred])[0]
        proba  = model.predict_proba(scaled)[0]
        conf   = round(max(proba)*100, 1)

        st.divider()
        r1,r2,r3 = st.columns(3)
        css = "high-cs" if label=="High" else "low-cs" if label=="Low" else "avg-cs"
        r1.markdown(f"**Credit Score Band**<br><span class='{css}'>{label}</span>",
                    unsafe_allow_html=True)
        r2.metric("Confidence", f"{conf}%")
        r3.metric("Income Band",
                  "High" if income>100000 else "Mid" if income>50000 else "Low")

        classes = list(le_target.classes_)
        fig, ax = plt.subplots(figsize=(6, 3))
        colors  = ["#EF9F27","#1D9E75","#E24B4A"]
        bars    = ax.bar(classes, proba, color=colors, alpha=0.85)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Probability")
        ax.set_title("Credit Score Class Probabilities")
        for bar, val in zip(bars, proba):
            ax.text(bar.get_x()+bar.get_width()/2,
                    val+0.02, f"{val*100:.1f}%",
                    ha="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        advice = {
            "High":    "Excellent credit profile! Eligible for premium financial products.",
            "Average": "Good standing. Improving income or home ownership can boost score.",
            "Low":     "Consider increasing income, reducing debt, or acquiring property."
        }
        st.info(f"💡 **Insight:** {advice[label]}")