import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_auc_score,
    RocCurveDisplay, average_precision_score
)

print("\n" + "="*55)
print("  LOAN APPROVAL — MODEL EVALUATION")
print("="*55)

model  = joblib.load("models/loan_model.pkl")
X_test = joblib.load("models/loan_X_test.pkl")
y_test = joblib.load("models/loan_y_test.pkl")

y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

print("\n── Classification Report ──────────────────────────────")
print(classification_report(y_test, y_pred,
      target_names=["Rejected","Approved"]))

roc_auc  = roc_auc_score(y_test, y_proba)
avg_prec = average_precision_score(y_test, y_proba)
print(f" ROC-AUC Score       : {roc_auc:.4f}")
print(f" Avg Precision Score : {avg_prec:.4f}")

report = classification_report(
    y_test, y_pred,
    target_names=["Rejected","Approved"],
    output_dict=True
)
print(f"\n Approved Precision : {report['Approved']['precision']:.4f}")
print(f" Approved Recall    : {report['Approved']['recall']:.4f}")
print(f" Rejected Precision : {report['Rejected']['precision']:.4f}")
print(f" Rejected Recall    : {report['Rejected']['recall']:.4f}")

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\n── Confusion Matrix ───────────────────────────────────")
print(f" Correctly approved  : {tp}")
print(f" Correctly rejected  : {tn}")
print(f" Wrongly approved    : {fp}  ← risky for bank")
print(f" Wrongly rejected    : {fn}  ← lost customers")

print("\n Generating charts...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Evaluation — Loan Approval",
             fontsize=14, fontweight="bold")

ConfusionMatrixDisplay(cm,
    display_labels=["Rejected","Approved"])\
    .plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix")

RocCurveDisplay.from_predictions(
    y_test, y_proba, ax=axes[1],
    color="#1D9E75", name=f"Gradient Boost (AUC={roc_auc:.3f})"
)
axes[1].plot([0,1],[0,1],"k--",alpha=0.4,label="Random (0.5)")
axes[1].set_title("ROC Curve")
axes[1].legend(fontsize=9)

approved_proba = y_proba[y_test==1]
rejected_proba = y_proba[y_test==0]
axes[2].hist(rejected_proba, bins=30, alpha=0.7,
             color="#E24B4A", label="Rejected")
axes[2].hist(approved_proba, bins=30, alpha=0.7,
             color="#1D9E75", label="Approved")
axes[2].axvline(x=0.5, color="black", linestyle="--",
                alpha=0.7, label="Threshold")
axes[2].set_title("Approval Probability Distribution")
axes[2].set_xlabel("Predicted Probability")
axes[2].legend()

plt.tight_layout()
plt.savefig("outputs/loan_evaluation_charts.png",
            dpi=150, bbox_inches="tight")
print(" Saved: outputs/loan_evaluation_charts.png")
plt.show()

print("\n Evaluation complete!")
print(" Next: python phase6_loan_predict.py")