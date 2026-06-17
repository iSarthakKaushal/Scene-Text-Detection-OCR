import os
import re
import numpy as np
import Levenshtein
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# ==============================
# PATHS
# ==============================

GT_FOLDER = "data/test/gt"
PRED_FOLDER = "outputs/predictions"
OUTPUT_METRICS = "outputs/metrics"

os.makedirs(OUTPUT_METRICS, exist_ok=True)

# ==============================
# CLEAN TEXT
# ==============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ==============================
# LOAD DATA
# ==============================

gt_text = ""
pred_text = ""

missing_files = 0
total_files = 0

for file in sorted(os.listdir(GT_FOLDER)):

    if not file.endswith(".txt"):
        continue

    total_files += 1

    gt_path = os.path.join(GT_FOLDER, file)
    pred_file = file.replace("gt_", "")
    pred_path = os.path.join(PRED_FOLDER, pred_file)

    if not os.path.exists(pred_path):
        missing_files += 1
        continue

    # READ GT (supports all formats)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split(",")

            if len(parts) >= 9:
                gt_text += " " + parts[-1]
            else:
                gt_text += " " + line

    # READ PRED
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_text += " " + f.read()

# ==============================
# CLEAN TEXT
# ==============================

gt_text = clean_text(gt_text)
pred_text = clean_text(pred_text)

gt_len = len(gt_text)
pred_len = len(pred_text)

print("\nLoaded Data")
print("Total files         :", total_files)
print("Missing predictions :", missing_files)
print("GT length           :", gt_len)
print("Pred length         :", pred_len)

# ==============================
# SAFETY CHECK
# ==============================

if gt_len == 0 or pred_len == 0:
    print("\n❌ ERROR: No valid text found.")
    exit()

# ==============================
# ALIGN ONLY FOR COMPARISON
# ==============================

min_len = min(gt_len, pred_len)

gt_eval = gt_text[:min_len]
pred_eval = pred_text[:min_len]

# ==============================
# METRICS
# ==============================

similarity = Levenshtein.ratio(gt_eval, pred_eval)
accuracy = similarity * 100

coverage = (pred_len / gt_len) * 100 if gt_len > 0 else 0

gt_chars = list(gt_eval)
pred_chars = list(pred_eval)

precision = precision_score(gt_chars, pred_chars, average='macro', zero_division=0)
recall = recall_score(gt_chars, pred_chars, average='macro', zero_division=0)
f1 = f1_score(gt_chars, pred_chars, average='macro', zero_division=0)

# ==============================
# CONFUSION MATRIX
# ==============================

labels = sorted(list(set(gt_chars + pred_chars)))
cm = None

if len(labels) > 0:
    cm = confusion_matrix(gt_chars, pred_chars, labels=labels)

# ==============================
# Z-SCORE
# ==============================

values = np.array([
    accuracy,
    precision * 100,
    recall * 100,
    f1 * 100
])

z_scores = (values - np.mean(values)) / np.std(values)

# ==============================
# PRINT RESULTS
# ==============================

print("\nAdvanced OCR Evaluation")
print("----------------------")

print("Accuracy (%)         :", round(accuracy, 2))
print("Text Coverage (%)    :", round(coverage, 2))
print("Precision (%)        :", round(precision * 100, 2))
print("Recall (%)           :", round(recall * 100, 2))
print("F1 Score (%)         :", round(f1 * 100, 2))

print("\nZ-Scores:")
print("Accuracy Z           :", round(z_scores[0], 3))
print("Precision Z          :", round(z_scores[1], 3))
print("Recall Z             :", round(z_scores[2], 3))
print("F1 Z                 :", round(z_scores[3], 3))

# ==============================
# GRAPH 1: METRICS
# ==============================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
values_plot = [
    accuracy,
    precision * 100,
    recall * 100,
    f1 * 100
]

plt.figure()
plt.bar(metrics, values_plot)
plt.title("OCR Performance Metrics")
plt.xlabel("Metrics")
plt.ylabel("Score (%)")
plt.ylim(0, 100)
plt.savefig(os.path.join(OUTPUT_METRICS, "metrics_bar.png"))
plt.close()

# ==============================
# GRAPH 2: CONFUSION MATRIX
# ==============================

if cm is not None:
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        xticklabels=labels,
        yticklabels=labels,
        cmap="coolwarm",
        cbar=True
    )
    plt.title("Character Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(OUTPUT_METRICS, "confusion_matrix.png"))
    plt.close()

# ==============================
# GRAPH 3: Z-SCORE
# ==============================

plt.figure()
plt.bar(metrics, z_scores)
plt.title("Z-Score Normalization")
plt.xlabel("Metrics")
plt.ylabel("Z-Score")
plt.savefig(os.path.join(OUTPUT_METRICS, "zscore.png"))
plt.close()

print("\n✅ All graphs saved in outputs/metrics/")