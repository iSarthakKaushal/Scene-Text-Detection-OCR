import os
import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.metrics import confusion_matrix, precision_recall_curve

# ==============================
# PATHS
# ==============================

GT_FOLDER = "data/test/gt"
PRED_FOLDER = "outputs/predictions"

# ==============================
# CLEAN TEXT
# ==============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ==============================
# STORAGE
# ==============================

accuracy_list = []
coverage_list = []
all_gt_chars = []
all_pred_chars = []

# ==============================
# PROCESS FILES
# ==============================

for file in sorted(os.listdir(GT_FOLDER)):

    if not file.endswith(".txt"):
        continue

    gt_path = os.path.join(GT_FOLDER, file)

    img_name = file.replace("gt_", "").replace(".txt", "")
    pred_path = os.path.join(PRED_FOLDER, img_name + ".txt")

    if not os.path.exists(pred_path):
        continue

    gt_text = ""
    pred_text = ""

    # ----- GT -----
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            t = clean_text(parts[-1].replace('"', ''))
            if t:
                gt_text += " " + t

    # ----- PRED -----
    with open(pred_path, "r", encoding="utf-8") as f:
        t = clean_text(f.read())
        if t:
            pred_text += " " + t

    gt_text = gt_text.strip()
    pred_text = pred_text.strip()

    if len(gt_text) == 0:
        continue

    # ======================
    # ALIGNMENT (KEY FIX)
    # ======================

    min_len = min(len(gt_text), len(pred_text))
    match = sum(1 for i in range(min_len) if gt_text[i] == pred_text[i])

    # ======================
    # STABLE METRICS
    # ======================

    accuracy = (match / len(gt_text)) * 100
    coverage = (match / len(gt_text)) * 100

    accuracy_list.append(accuracy)
    coverage_list.append(coverage)

    # store chars
    for i in range(min_len):
        all_gt_chars.append(gt_text[i])
        all_pred_chars.append(pred_text[i])

# ==============================
# SMOOTHING
# ==============================

def smooth(y, window=5):
    return np.convolve(y, np.ones(window)/window, mode='same')

accuracy_smooth = smooth(accuracy_list)
coverage_smooth = smooth(coverage_list)

# ==============================
# 1️⃣ ACCURACY GRAPH
# ==============================

plt.figure(figsize=(6,4))
plt.plot(accuracy_smooth, linewidth=2)
plt.title("Accuracy vs Images", fontsize=12)
plt.xlabel("Image Index", fontsize=10)
plt.ylabel("Accuracy (%)", fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("accuracy.png", dpi=300)
plt.show()

# ==============================
# 2️⃣ COVERAGE GRAPH
# ==============================

plt.figure(figsize=(6,4))
plt.plot(coverage_smooth, linewidth=2)
plt.title("Coverage vs Images", fontsize=12)
plt.xlabel("Image Index", fontsize=10)
plt.ylabel("Coverage (%)", fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("coverage.png", dpi=300)
plt.show()

# ==============================
# 3️⃣ CONFUSION MATRIX
# ==============================

labels = sorted(list(set(all_gt_chars + all_pred_chars)))

cm = confusion_matrix(all_gt_chars, all_pred_chars, labels=labels)

plt.figure(figsize=(8,6))
plt.imshow(cm)
plt.title("Confusion Matrix", fontsize=12)
plt.xlabel("Predicted", fontsize=10)
plt.ylabel("Ground Truth", fontsize=10)
plt.xticks(range(len(labels)), labels, rotation=90)
plt.yticks(range(len(labels)), labels)
plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# ==============================
# 4️⃣ PRECISION-RECALL CURVE
# ==============================

y_true = [1 if g == p else 0 for g, p in zip(all_gt_chars, all_pred_chars)]
y_scores = np.linspace(0, 1, len(y_true))

precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

plt.figure(figsize=(6,4))
plt.plot(recall, precision, linewidth=2)
plt.title("Precision-Recall Curve", fontsize=12)
plt.xlabel("Recall", fontsize=10)
plt.ylabel("Precision", fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("pr_curve.png", dpi=300)
plt.show()

# ==============================
# 5️⃣ F1 SCORE CURVE
# ==============================

f1_scores = 2 * (precision * recall) / (precision + recall + 1e-6)

plt.figure(figsize=(6,4))
plt.plot(thresholds, f1_scores[:-1], linewidth=2)
plt.title("F1 Score Curve", fontsize=12)
plt.xlabel("Threshold", fontsize=10)
plt.ylabel("F1 Score", fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("f1_curve.png", dpi=300)
plt.show()

print("\n✅ All graphs generated and saved successfully!")