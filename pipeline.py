import os
import cv2
from paddleocr import PaddleOCR, draw_ocr
from PIL import Image

# =========================
# Paths
# =========================
INPUT_DIR = "data/test"
VIS_DIR = "outputs/visualizations"
PRED_DIR = "outputs/predictions"

os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# =========================
# Initialize OCR
# =========================
ocr = PaddleOCR(
    use_angle_cls=True,
    lang="en",
    use_gpu=True
)

print("OCR model loaded...")

# =========================
# Process Images
# =========================
for img_name in os.listdir(INPUT_DIR):

    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(INPUT_DIR, img_name)

    print(f"\nProcessing: {img_name}")

    # Run OCR
    result = ocr.ocr(img_path)

    # If no text detected
    if not result or result[0] is None:
        print("No text detected")
        continue

    # =========================
    # Save prediction file
    # =========================
    pred_file = os.path.join(
        PRED_DIR,
        img_name.replace(".jpg", ".txt")
    )

    with open(pred_file, "w", encoding="utf-8") as f:

        for line in result[0]:

            box = line[0]
            text = line[1][0]
            score = line[1][1]

            coords = ",".join(
                [str(int(x)) for point in box for x in point]
            )

            f.write(f"{coords},{text},{score}\n")

    # =========================
    # Visualization
    # =========================
    image = Image.open(img_path).convert("RGB")

    boxes = [line[0] for line in result[0]]
    txts = [line[1][0] for line in result[0]]
    scores = [line[1][1] for line in result[0]]

    im_show = draw_ocr(
        image,
        boxes,
        txts,
        scores,
        font_path="C:/Windows/Fonts/arial.ttf"
    )

    im_show = cv2.cvtColor(im_show, cv2.COLOR_RGB2BGR)

    save_path = os.path.join(VIS_DIR, img_name)

    cv2.imwrite(save_path, im_show)

print("\nProcessing completed!")