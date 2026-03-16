import joblib
import os
import matplotlib.pyplot as plt
import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  FRAUD DETECTION — MODEL TRAINING")
print("="*55)

print("\n── Step 1: Loading preprocessed data ─────────────────")
X_train       = joblib.load("models/X_train.pkl")
y_train       = joblib.load("models/y_train.pkl")
X_test        = joblib.load("models/X_test.pkl")
y_test        = joblib.load("models/y_test.pkl")
feature_names = joblib.load("models/feature_names.pkl")

print(f" Training samples : {len(X_train):,}")
print(f" Test samples     : {len(X_test):,}")
print(f" Fraud in train   : {sum(y_train==1):,}")

print("\n── Step 2: Training XGBoost ───────────────────────────")
print(" Training... (wait ~15 seconds)")

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=65,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
    eval_metric="aucpr"
)
xgb_model.fit(X_train, y_train)
xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
xgb_auc   = roc_auc_score(y_test, xgb_proba)
print(f" XGBoost ROC-AUC : {xgb_auc:.4f}")

print("\n── Step 3: Training Random Forest ────────────────────")
print(" Training... (wait ~10 seconds)")

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_proba = rf_model.predict_proba(X_test)[:, 1]
rf_auc   = roc_auc_score(y_test, rf_proba)
print(f" Random Forest ROC-AUC : {rf_auc:.4f}")

print("\n── Step 4: Model Comparison ───────────────────────────")
print(f" XGBoost       : {xgb_auc:.4f}")
print(f" Random Forest : {rf_auc:.4f}")

if xgb_auc >= rf_auc:
    best_model = xgb_model
    best_name  = "XGBoost"
    best_auc   = xgb_auc
else:
    best_model = rf_model
    best_name  = "Random Forest"
    best_auc   = rf_auc

print(f"\n Best model: {best_name} (AUC = {best_auc:.4f})")

print("\n── Step 5: Feature Importance Chart ───────────────────")
importances = pd.Series(
    xgb_model.feature_importances_,
    index=feature_names
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#378ADD" if v < importances.max()*0.7 else "#E24B4A"
          for v in importances]
importances.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Feature Importance — XGBoost", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150, bbox_inches="tight")
print(" Saved: outputs/feature_importance.png")
plt.show()

print("\n── Step 6: Saving Models ──────────────────────────────")
joblib.dump(best_model, "models/fraud_model.pkl")
joblib.dump(xgb_model,  "models/fraud_xgb.pkl")
joblib.dump(rf_model,   "models/fraud_rf.pkl")
print(f" Saved: fraud_model.pkl ({best_name})")
print(f" Saved: fraud_xgb.pkl")
print(f" Saved: fraud_rf.pkl")

print("\n Training complete!")
print(" Next step: python phase5_evaluation.py")