import os
import re
import Levenshtein

# ==============================
# PATHS
# ==============================

GT_FOLDER = "data/test/gt"
PRED_FOLDER = "outputs/predictions"

# ==============================
# TEXT CLEANING
# ==============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


gt_text = ""
pred_text = ""

print("\nRunning Evaluation...\n")

# ==============================
# READ FILES
# ==============================

for file in sorted(os.listdir(GT_FOLDER)):

    if not file.endswith(".txt"):
        continue

    gt_path = os.path.join(GT_FOLDER, file)

    pred_file = file.replace("gt_", "")
    pred_path = os.path.join(PRED_FOLDER, pred_file)

    if not os.path.exists(pred_path):
        continue

    # read ground truth
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 9:
                gt_text += " " + parts[-1]

    # read prediction
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_text += " " + f.read()


# ==============================
# CLEAN TEXT
# ==============================

gt_text = clean_text(gt_text)
pred_text = clean_text(pred_text)

# reduce ordering penalty
gt_text = " ".join(sorted(gt_text.split()))
pred_text = " ".join(sorted(pred_text.split()))

# ==============================
# METRICS
# ==============================

similarity = Levenshtein.ratio(gt_text, pred_text)

gt_len = len(gt_text)
pred_len = len(pred_text)

coverage = (pred_len / gt_len) * 100 if gt_len > 0 else 0


# ==============================
# RESULTS
# ==============================

print("Final OCR Evaluation")
print("----------------------")

print("GT characters        :", gt_len)
print("Pred characters      :", pred_len)
print("Text Coverage (%)    :", round(coverage, 2))
print("Similarity           :", round(similarity, 3))
print("Accuracy (%)         :", round(similarity * 100, 2))