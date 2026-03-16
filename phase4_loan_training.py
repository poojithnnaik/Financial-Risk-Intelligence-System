import joblib
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  LOAN APPROVAL — MODEL TRAINING")
print("="*55)

print("\n── Step 1: Loading data ───────────────────────────────")
X_train       = joblib.load("models/loan_X_train.pkl")
y_train       = joblib.load("models/loan_y_train.pkl")
X_test        = joblib.load("models/loan_X_test.pkl")
y_test        = joblib.load("models/loan_y_test.pkl")
feature_names = joblib.load("models/loan_feature_names.pkl")

print(f" Training : {len(X_train):,} | Test : {len(X_test):,}")

print("\n── Step 2: Training Random Forest ─────────────────────")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=8,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])
rf_acc = accuracy_score(y_test, rf.predict(X_test))
print(f" Random Forest  — AUC: {rf_auc:.4f} | Accuracy: {rf_acc:.4f}")

print("\n── Step 3: Training Logistic Regression ───────────────")
lr = LogisticRegression(
    class_weight="balanced", max_iter=1000, random_state=42
)
lr.fit(X_train, y_train)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:,1])
lr_acc = accuracy_score(y_test, lr.predict(X_test))
print(f" Logistic Reg   — AUC: {lr_auc:.4f} | Accuracy: {lr_acc:.4f}")

print("\n── Step 4: Training Gradient Boosting ─────────────────")
gb = GradientBoostingClassifier(
    n_estimators=200, max_depth=4,
    learning_rate=0.05, random_state=42
)
gb.fit(X_train, y_train)
gb_auc = roc_auc_score(y_test, gb.predict_proba(X_test)[:,1])
gb_acc = accuracy_score(y_test, gb.predict(X_test))
print(f" Gradient Boost — AUC: {gb_auc:.4f} | Accuracy: {gb_acc:.4f}")

print("\n── Step 5: Best Model ─────────────────────────────────")
results = {"Random Forest": (rf, rf_auc), 
           "Logistic Regression": (lr, lr_auc),
           "Gradient Boosting": (gb, gb_auc)}
best_name  = max(results, key=lambda k: results[k][1])
best_model = results[best_name][0]
best_auc   = results[best_name][1]
print(f" Best: {best_name} (AUC = {best_auc:.4f})")

print("\n── Step 6: Feature Importance ─────────────────────────")
importances = pd.Series(
    rf.feature_importances_, index=feature_names
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#378ADD" if v < importances.max()*0.7 else "#1D9E75"
          for v in importances]
importances.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Feature Importance — Loan Approval",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
for i, val in enumerate(importances):
    ax.text(val+0.001, i, f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/loan_feature_importance.png",
            dpi=150, bbox_inches="tight")
print(" Saved: outputs/loan_feature_importance.png")
plt.show()

print("\n── Step 7: Saving Models ──────────────────────────────")
joblib.dump(best_model, "models/loan_model.pkl")
joblib.dump(rf,         "models/loan_rf.pkl")
joblib.dump(lr,         "models/loan_lr.pkl")
joblib.dump(gb,         "models/loan_gb.pkl")
print(f" Saved: loan_model.pkl ({best_name})")

print("\n Training done!")
print(" Next: python phase5_loan_evaluation.py")