import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, accuracy_score
)

print("\n" + "="*55)
print("  CREDIT SCORE — MODEL EVALUATION")
print("="*55)

model     = joblib.load("models/credit_model.pkl")
X_test    = joblib.load("models/credit_X_test.pkl")
y_test    = joblib.load("models/credit_y_test.pkl")
le_target = joblib.load("models/credit_target_encoder.pkl")

y_pred    = model.predict(X_test)
class_names = list(le_target.classes_)

print("\n── Classification Report ──────────────────────────────")
print(classification_report(y_test, y_pred, target_names=class_names))

acc = accuracy_score(y_test, y_pred)
print(f"── Overall Accuracy : {acc:.4f}")

report = classification_report(
    y_test, y_pred,
    target_names=class_names,
    output_dict=True
)

print("\n── Per Class Results ──────────────────────────────────")
for cls in class_names:
    r = report[cls]
    print(f" {cls:<10} — Precision: {r['precision']:.2f} | "
          f"Recall: {r['recall']:.2f} | F1: {r['f1-score']:.2f}")

print("\n── Confusion Matrix Breakdown ─────────────────────────")
cm = confusion_matrix(y_test, y_pred)
for i, actual in enumerate(class_names):
    for j, predicted in enumerate(class_names):
        if i == j:
            print(f" {actual:<10} correctly predicted as {predicted:<10}: {cm[i][j]}")
        elif cm[i][j] > 0:
            print(f" {actual:<10} wrongly predicted as  {predicted:<10}: {cm[i][j]}")

print("\n Generating evaluation charts...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Evaluation — Credit Score Classification",
             fontsize=14, fontweight="bold")

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)
disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix")

metrics_data = {
    cls: report[cls] for cls in class_names
}
x = np.arange(len(class_names))
width = 0.25
colors = ["#378ADD", "#1D9E75", "#E24B4A"]
metrics_list = ["precision", "recall", "f1-score"]
labels_list  = ["Precision", "Recall", "F1 Score"]

for i, (metric, label, color) in enumerate(
        zip(metrics_list, labels_list, colors)):
    values = [metrics_data[cls][metric] for cls in class_names]
    axes[1].bar(x + i*width, values, width,
                label=label, color=color, alpha=0.85)

axes[1].set_title("Precision / Recall / F1 by Class")
axes[1].set_xticks(x + width)
axes[1].set_xticklabels(class_names)
axes[1].set_ylim(0, 1.15)
axes[1].legend()
axes[1].set_ylabel("Score")
for i, (metric, color) in enumerate(zip(metrics_list, colors)):
    for j, cls in enumerate(class_names):
        val = metrics_data[cls][metric]
        axes[1].text(j + i*width, val + 0.02,
                     f"{val:.2f}", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("outputs/credit_evaluation_charts.png",
            dpi=150, bbox_inches="tight")
print(" Saved: outputs/credit_evaluation_charts.png")
plt.show()

print("\n Evaluation complete!")
print(" Next: python phase6_credit_predict.py")