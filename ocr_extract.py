import os
import cv2
from paddleocr import PaddleOCR

# =========================
# Initialize OCR
# =========================

ocr = PaddleOCR(
    use_textline_orientation=True,
    lang="en",
    text_det_thresh=0.15,
    text_det_box_thresh=0.25
)

# =========================
# Paths
# =========================

image_folder = "data/test/images"
output_folder = "outputs/predictions"

os.makedirs(output_folder, exist_ok=True)

# =========================
# Preprocessing
# =========================

def preprocess(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # contrast enhancement
    gray = cv2.equalizeHist(gray)

    # sharpening
    kernel = [[0,-1,0],
              [-1,5,-1],
              [0,-1,0]]

    sharpen = cv2.filter2D(gray, -1, kernel)

    # upscale image
    sharpen = cv2.resize(sharpen, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    return sharpen


# =========================
# OCR LOOP
# =========================

for image_name in sorted(os.listdir(image_folder)):

    if not image_name.endswith(".jpg"):
        continue

    image_path = os.path.join(image_folder, image_name)

    print("Processing:", image_name)

    img = cv2.imread(image_path)

    if img is None:
        continue

    img = preprocess(img)

    result = ocr.ocr(img)

    texts = []

    if result and result[0] is not None:
        for line in result[0]:
            texts.append(line[1][0])

    save_name = image_name.replace(".jpg", ".txt")
    save_path = os.path.join(output_folder, save_name)

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(" ".join(texts))

print("\nOCR Extraction Finished")