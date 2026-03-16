import joblib
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("\n" + "="*55)
print("  CREDIT SCORE — MODEL TRAINING")
print("="*55)

print("\n── Step 1: Loading preprocessed data ─────────────────")
X_train       = joblib.load("models/credit_X_train.pkl")
y_train       = joblib.load("models/credit_y_train.pkl")
X_test        = joblib.load("models/credit_X_test.pkl")
y_test        = joblib.load("models/credit_y_test.pkl")
feature_names = joblib.load("models/credit_feature_names.pkl")
le_target     = joblib.load("models/credit_target_encoder.pkl")

print(f" Training samples : {len(X_train)}")
print(f" Test samples     : {len(X_test)}")
print(f" Classes          : {list(le_target.classes_)}")

print("\n── Step 2: Training Gradient Boosting ─────────────────")
print(" Training... (wait ~5 seconds)")
gb_model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    random_state=42
)
gb_model.fit(X_train, y_train)
gb_preds = gb_model.predict(X_test)
gb_acc   = accuracy_score(y_test, gb_preds)
print(f" Gradient Boosting Accuracy : {gb_acc:.4f}")

print("\n── Step 3: Training Random Forest ─────────────────────")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    class_weight="balanced",
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)
print(f" Random Forest Accuracy     : {rf_acc:.4f}")

print("\n── Step 4: Model Comparison ───────────────────────────")
print(f" Gradient Boosting : {gb_acc:.4f}")
print(f" Random Forest     : {rf_acc:.4f}")

if gb_acc >= rf_acc:
    best_model = gb_model
    best_name  = "Gradient Boosting"
    best_acc   = gb_acc
else:
    best_model = rf_model
    best_name  = "Random Forest"
    best_acc   = rf_acc

print(f"\n Best model: {best_name} (Accuracy = {best_acc:.4f})")

print("\n── Step 5: Feature Importance Chart ───────────────────")
importances = pd.Series(
    best_model.feature_importances_,
    index=feature_names
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#378ADD" if v < importances.max()*0.7 else "#1D9E75"
          for v in importances]
importances.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Feature Importance — Credit Score Model",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
for i, val in enumerate(importances):
    ax.text(val + 0.001, i, f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/credit_feature_importance.png",
            dpi=150, bbox_inches="tight")
print(" Saved: outputs/credit_feature_importance.png")
plt.show()

print("\n── Step 6: Saving Models ──────────────────────────────")
joblib.dump(best_model, "models/credit_model.pkl")
joblib.dump(gb_model,   "models/credit_gb.pkl")
joblib.dump(rf_model,   "models/credit_rf.pkl")
print(f" Saved: credit_model.pkl ({best_name})")

print("\n Training complete!")
print(" Next: python phase5_credit_evaluation.py")