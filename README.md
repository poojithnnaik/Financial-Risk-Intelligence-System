# Financial Risk Intelligence System (FRIS)

A unified AI-powered platform for financial risk analysis featuring three independent ML modules built end-to-end from data to a live interactive dashboard.

## Three Modules

| Module | Algorithm | Performance |
|--------|-----------|-------------|
| Fraud Detection | XGBoost + SMOTE | ROC-AUC: 0.9995 - Fraud Recall: 100% |
| Loan Approval | Gradient Boosting | ROC-AUC: 0.9992 - Accuracy: 99.8% |
| Credit Score | Gradient Boosting | Accuracy: 100% |

## Setup

### Install dependencies
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn joblib streamlit openpyxl

### Train models (run in order)
python phase2_eda.py
python phase3_preprocessing.py
python phase4_training.py
python phase5_evaluation.py
python phase6_predict.py

python phase2_credit_eda.py
python phase3_credit_preprocessing.py
python phase4_credit_training.py
python phase5_credit_evaluation.py
python phase6_credit_predict.py

python phase2_loan_eda.py
python phase3_loan_preprocessing.py
python phase4_loan_training.py
python phase5_loan_evaluation.py
python phase6_loan_predict.py

### Launch dashboard
streamlit run app.py

## Tech Stack
Python - XGBoost - scikit-learn - SMOTE - Streamlit - pandas - matplotlib - seaborn - joblib

## Key Concepts Applied
- SMOTE oversampling for class imbalance
- Feature engineering (debt_to_income, loan_to_income ratios)
- Model comparison across multiple algorithms
- Proper evaluation using ROC-AUC, precision, recall, F1
- Data leakage prevention with train-only scaling

## Author
Poojith N Naik
GitHub: https://github.com/poojithnnaik
