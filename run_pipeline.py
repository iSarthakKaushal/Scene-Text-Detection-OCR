import os
import cv2
import re
import numpy as np
import shutil
import argparse
import Levenshtein
from paddleocr import PaddleOCR

# ==============================
# PATHS
# ==============================

IMAGE_FOLDER = "data/test"
GT_FOLDER = "data/test/gt"
PRED_FOLDER = "outputs/predictions"

parser = argparse.ArgumentParser(description="Run OCR extraction and evaluation.")
parser.add_argument(
    "--force",
    action="store_true",
    help="Recreate all prediction files instead of skipping existing ones.",
)
parser.add_argument(
    "--limit",
    type=int,
    default=None,
    help="Process only the first N images. Useful for quick testing.",
)
parser.add_argument(
    "--fast",
    action="store_true",
    help="Use lighter preprocessing for faster OCR.",
)
args = parser.parse_args()

if args.force:
    shutil.rmtree(PRED_FOLDER, ignore_errors=True)

os.makedirs(PRED_FOLDER, exist_ok=True)

# ==============================
# OCR INITIALIZATION
# ==============================

ocr = PaddleOCR(
    use_gpu=True,
    use_angle_cls=True,
    lang="en",
    rec_algorithm="SVTR_LCNet",
    det_limit_side_len=1920,
    det_db_thresh=0.1,
    det_db_box_thresh=0.2,
    show_log=False
)

# ==============================
# IMAGE PREPROCESSING
# ==============================

def preprocess(img):

    if not args.fast:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    gamma = 1.2
    invGamma = 1.0 / gamma
    table = np.array([(i/255.0)**invGamma * 255 for i in np.arange(256)]).astype("uint8")
    gray = cv2.LUT(gray, table)

    if not args.fast:
        gray = cv2.fastNlMeansDenoising(gray)

    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharp = cv2.filter2D(gray, -1, kernel)

    kernel = np.ones((2,2), np.uint8)
    sharp = cv2.morphologyEx(sharp, cv2.MORPH_CLOSE, kernel)

    return sharp

# ==============================
# TEXT CLEANING
# ==============================

def clean_text(text):

    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]',' ',text)
    text = re.sub(r'\s+',' ',text)

    return text.strip()


def natural_key(filename):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', filename)]


def prediction_name(image_name):
    return os.path.splitext(image_name)[0] + ".txt"

# ==============================
# OCR EXTRACTION
# ==============================

print("\nRunning OCR...\n")

image_names = [
    name for name in os.listdir(IMAGE_FOLDER)
    if name.lower().endswith((".jpg", ".png", ".jpeg"))
]
image_names = sorted(image_names, key=natural_key)

if args.limit is not None:
    image_names = image_names[:args.limit]

processed = 0
skipped = 0

for index, img_name in enumerate(image_names, start=1):

    pred_file = prediction_name(img_name)
    pred_path = os.path.join(PRED_FOLDER, pred_file)

    if os.path.exists(pred_path) and not args.force:
        skipped += 1
        continue

    print(f"Processing {index}/{len(image_names)}: {img_name}")

    img_path = os.path.join(IMAGE_FOLDER, img_name)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = preprocess(img)

    result = ocr.ocr(img)

    words = []

    if result and result[0]:

        boxes = sorted(
            result[0],
            key=lambda x:(round(x[0][0][1]/10)*10,x[0][0][0])
        )

        for line in boxes:

            text = line[1][0]
            score = line[1][1]

            if score < 0.35:
                continue

            text = clean_text(text)

            if text:
                words.append(text)

    with open(pred_path,"w",encoding="utf-8") as f:
        f.write(" ".join(words))

    processed += 1

print("\nOCR Extraction Finished\n")
print("Processed images:", processed)
print("Skipped existing predictions:", skipped)

# ==============================
# EVALUATION
# ==============================

gt_text = ""
pred_text = ""

print("Running Evaluation...\n")

print("GT files:",len(os.listdir(GT_FOLDER)))
print("Prediction files:",len(os.listdir(PRED_FOLDER)))

for file in sorted(os.listdir(GT_FOLDER), key=natural_key):

    if not file.endswith(".txt"):
        continue

    gt_path = os.path.join(GT_FOLDER,file)

    img_name = file.replace("gt_","").replace(".txt","")
    pred_file = img_name + ".txt"

    pred_path = os.path.join(PRED_FOLDER,pred_file)

    if not os.path.exists(pred_path):
        continue

    # ----- READ GT (YOUR FORMAT: x1,y1,x2,y2,"text") -----

    with open(gt_path,"r",encoding="utf-8") as f:

        for line in f:

            line=line.strip()

            if not line:
                continue

            parts=line.split(",")

            if len(parts)<5:
                continue

            text=parts[-1].replace('"','').strip()

            text=clean_text(text)

            if text:
                gt_text+=" "+text

    # ----- READ PREDICTION -----

    with open(pred_path,"r",encoding="utf-8") as f:

        text=clean_text(f.read())

        if text:
            pred_text+=" "+text


gt_text=" ".join(sorted(gt_text.split()))
pred_text=" ".join(sorted(pred_text.split()))

print("DEBUG GT length:",len(gt_text))
print("DEBUG Pred length:",len(pred_text))

similarity = Levenshtein.ratio(gt_text,pred_text)

if len(gt_text)==0:
    coverage=0
else:
    coverage=(len(pred_text)/len(gt_text))*100


print("\nFinal OCR Evaluation")
print("----------------------")

print("GT characters        :",len(gt_text))
print("Pred characters      :",len(pred_text))
print("Text Coverage (%)    :",round(coverage,2))
print("Similarity           :",round(similarity,3))
print("Accuracy (%)         :",round(similarity*100,2))
