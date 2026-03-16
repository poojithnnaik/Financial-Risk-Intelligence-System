import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_auc_score,
    RocCurveDisplay, average_precision_score,
    PrecisionRecallDisplay
)

print("\n" + "="*55)
print("  FRAUD DETECTION — MODEL EVALUATION")
print("="*55)

model  = joblib.load("models/fraud_model.pkl")
X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n── Classification Report ──────────────────────────────")
print(classification_report(y_test, y_pred,
      target_names=["Legitimate", "Fraud"]))

roc_auc  = roc_auc_score(y_test, y_proba)
avg_prec = average_precision_score(y_test, y_proba)

print("── Summary Scores ─────────────────────────────────────")
print(f" ROC-AUC Score       : {roc_auc:.4f}")
print(f" Avg Precision Score : {avg_prec:.4f}")

report = classification_report(
    y_test, y_pred,
    target_names=["Legitimate", "Fraud"],
    output_dict=True
)["Fraud"]

print(f"\n Fraud Precision : {report['precision']:.4f}")
print(f" Fraud Recall    : {report['recall']:.4f}  ← most important")
print(f" Fraud F1 Score  : {report['f1-score']:.4f}")

recall = report["recall"]
print("\n── What This Means ────────────────────────────────────")
if recall >= 0.80:
    print(f" GREAT: Model catches {recall*100:.0f}% of all real frauds!")
elif recall >= 0.60:
    print(f" OK: Model catches {recall*100:.0f}% — room to improve")
else:
    print(f" NEEDS WORK: Only catching {recall*100:.0f}% of frauds")

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"\n── Confusion Matrix Breakdown ─────────────────────────")
print(f" Legit correctly identified : {tn}")
print(f" Legit wrongly flagged fraud: {fp}")
print(f" Fraud missed by model      : {fn}  ← want this as low as possible")
print(f" Fraud correctly caught     : {tp}")

print("\n Generating evaluation charts...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Evaluation — Fraud Detection", fontsize=14, fontweight="bold")

disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=["Legitimate", "Fraud"])
disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix")

RocCurveDisplay.from_predictions(
    y_test, y_proba, ax=axes[1],
    color="#378ADD", name=f"XGBoost (AUC={roc_auc:.3f})"
)
axes[1].plot([0,1],[0,1], "k--", alpha=0.4, label="Random (0.5)")
axes[1].set_title("ROC Curve")
axes[1].legend(fontsize=9)

PrecisionRecallDisplay.from_predictions(
    y_test, y_proba, ax=axes[2],
    color="#E24B4A", name=f"XGBoost (AP={avg_prec:.3f})"
)
axes[2].set_title("Precision-Recall Curve")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/evaluation_charts.png", dpi=150, bbox_inches="tight")
print(" Saved: outputs/evaluation_charts.png")
plt.show()

fig2, ax = plt.subplots(figsize=(9, 4))
fraud_proba = y_proba[y_test == 1]
legit_proba = y_proba[y_test == 0]
ax.hist(legit_proba, bins=50, alpha=0.6, color="#1D9E75", label="Legitimate")
ax.hist(fraud_proba, bins=50, alpha=0.8, color="#E24B4A", label="Fraud")
ax.axvline(x=0.5, color="black", linestyle="--", alpha=0.7, label="Threshold (0.5)")
ax.set_title("Fraud Probability Distribution", fontweight="bold")
ax.set_xlabel("Predicted Fraud Probability")
ax.set_ylabel("Count")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/probability_distribution.png", dpi=150, bbox_inches="tight")
print(" Saved: outputs/probability_distribution.png")
plt.show()

print("\n Evaluation complete!")
print(" Next step: python phase6_predict.py")