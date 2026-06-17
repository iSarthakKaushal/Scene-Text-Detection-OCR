"""
Streamlit dashboard for Scene Text Detection & OCR.
Run: streamlit run dashboard.py
"""

import os
import re
import io
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Scene Text OCR Dashboard",
    page_icon="🔤",
    layout="wide",
    initial_sidebar_state="expanded",
)

IMAGE_FOLDER = "data/test"
GT_FOLDER = "data/test/gt"
PRED_FOLDER = "outputs/predictions"
METRICS_FOLDER = "outputs/metrics"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def natural_key(filename: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", filename)
    ]


def preprocess(img: np.ndarray, fast: bool = False) -> np.ndarray:
    if not fast:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gamma = 1.2
    inv_gamma = 1.0 / gamma
    table = np.array(
        [(i / 255.0) ** inv_gamma * 255 for i in np.arange(256)]
    ).astype("uint8")
    gray = cv2.LUT(gray, table)

    if not fast:
        gray = cv2.fastNlMeansDenoising(gray)

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)
    kernel = np.ones((2, 2), np.uint8)
    sharp = cv2.morphologyEx(sharp, cv2.MORPH_CLOSE, kernel)
    return sharp


@st.cache_resource(show_spinner="Loading PaddleOCR model…")
def load_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_gpu=True,
        use_angle_cls=True,
        lang="en",
        rec_algorithm="SVTR_LCNet",
        det_limit_side_len=1920,
        det_db_thresh=0.1,
        det_db_box_thresh=0.2,
        show_log=False,
    )


def run_ocr_on_image(img_bgr: np.ndarray, fast: bool = False, min_score: float = 0.35):
    ocr = load_ocr()
    processed = preprocess(img_bgr, fast=fast)
    result = ocr.ocr(processed)

    detections = []
    if result and result[0]:
        boxes = sorted(
            result[0],
            key=lambda x: (round(x[0][0][1] / 10) * 10, x[0][0][0]),
        )
        for line in boxes:
            box, (text, score) = line[0], line[1]
            if score < min_score:
                continue
            cleaned = clean_text(text)
            if cleaned:
                detections.append(
                    {"box": box, "text": cleaned, "raw": text, "score": float(score)}
                )
    return detections


def draw_detections(img_bgr: np.ndarray, detections: list) -> np.ndarray:
    vis = img_bgr.copy()
    for det in detections:
        pts = np.array(det["box"], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 200, 80), 2)
        x, y = int(pts[0][0]), max(int(pts[0][1]) - 6, 12)
        label = f"{det['text']} ({det['score']:.2f})"
        cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 80), 1)
    return vis


def read_gt_for_image(gt_filename: str) -> str:
    gt_path = os.path.join(GT_FOLDER, gt_filename)
    if not os.path.exists(gt_path):
        return ""
    words = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) >= 5:
                text = parts[-1].replace('"', "").strip()
            elif len(parts) >= 9:
                text = parts[-1]
            else:
                text = line
            text = clean_text(text)
            if text:
                words.append(text)
    return " ".join(words)


def list_test_images():
    if not os.path.isdir(IMAGE_FOLDER):
        return []
    names = [
        n
        for n in os.listdir(IMAGE_FOLDER)
        if n.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return sorted(names, key=natural_key)


def compute_summary_metrics():
    import Levenshtein

    if not os.path.isdir(GT_FOLDER) or not os.path.isdir(PRED_FOLDER):
        return None

    gt_text = ""
    pred_text = ""
    matched = 0
    total_gt = 0

    for file in sorted(os.listdir(GT_FOLDER), key=natural_key):
        if not file.endswith(".txt"):
            continue
        total_gt += 1
        pred_file = file.replace("gt_", "")
        pred_path = os.path.join(PRED_FOLDER, pred_file)
        if not os.path.exists(pred_path):
            continue
        matched += 1

        gt_path = os.path.join(GT_FOLDER, file)
        with open(gt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) >= 5:
                    text = parts[-1].replace('"', "").strip()
                else:
                    text = line
                text = clean_text(text)
                if text:
                    gt_text += " " + text

        with open(pred_path, "r", encoding="utf-8") as f:
            text = clean_text(f.read())
            if text:
                pred_text += " " + text

    if not gt_text:
        return None

    gt_sorted = " ".join(sorted(gt_text.split()))
    pred_sorted = " ".join(sorted(pred_text.split()))
    similarity = Levenshtein.ratio(gt_sorted, pred_sorted)
    coverage = (len(pred_sorted) / len(gt_sorted)) * 100 if gt_sorted else 0

    return {
        "total_gt_files": total_gt,
        "matched_predictions": matched,
        "gt_chars": len(gt_sorted),
        "pred_chars": len(pred_sorted),
        "accuracy": round(similarity * 100, 2),
        "coverage": round(coverage, 2),
        "similarity": round(similarity, 3),
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Scene Text OCR")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Try OCR", "Compare Results"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption("PaddleOCR · SVTR_LCNet · English")

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

if page == "Overview":
    st.title("OCR Performance Overview")
    st.markdown("Summary of evaluation metrics from your test set predictions.")

    metrics = compute_summary_metrics()

    if metrics is None:
        st.warning(
            "No evaluation data found. Run `python run_pipeline.py` first, "
            "or ensure `data/test/gt/` and `outputs/predictions/` exist."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']}%")
        c2.metric("Coverage", f"{metrics['coverage']}%")
        c3.metric("GT Files", metrics["total_gt_files"])
        c4.metric("Matched Predictions", metrics["matched_predictions"])

        st.markdown("---")

        c5, c6, c7 = st.columns(3)
        c5.metric("GT Characters", metrics["gt_chars"])
        c6.metric("Predicted Characters", metrics["pred_chars"])
        c7.metric("Levenshtein Similarity", metrics["similarity"])

        st.markdown("### Evaluation Charts")
        chart_cols = st.columns(2)
        chart_paths = [
            ("Metrics Bar", os.path.join(METRICS_FOLDER, "metrics_bar.png")),
            ("Confusion Matrix", os.path.join(METRICS_FOLDER, "confusion_matrix.png")),
            ("Z-Score", os.path.join(METRICS_FOLDER, "zscore.png")),
            ("Accuracy", "accuracy.png"),
            ("Coverage", "coverage.png"),
            ("F1 Curve", "f1_curve.png"),
            ("PR Curve", "pr_curve.png"),
            ("Confusion Matrix (root)", "confusion_matrix.png"),
        ]

        shown = 0
        for title, path in chart_paths:
            if os.path.exists(path):
                with chart_cols[shown % 2]:
                    st.markdown(f"**{title}**")
                    st.image(path, use_container_width=True)
                shown += 1

        if shown == 0:
            st.info(
                "No charts yet. Run `python advanced_evaluate.py` to generate "
                "visualizations in `outputs/metrics/`."
            )

elif page == "Try OCR":
    st.title("Try OCR")
    st.markdown("Upload a scene image or use a sample from the test set.")

    fast_mode = st.checkbox("Fast mode (lighter preprocessing)", value=False)
    min_score = st.slider("Minimum confidence", 0.0, 1.0, 0.35, 0.05)

    tab_upload, tab_sample = st.tabs(["Upload Image", "Test Set Sample"])

    img_bgr = None
    source_label = ""

    with tab_upload:
        uploaded = st.file_uploader(
            "Choose an image", type=["jpg", "jpeg", "png"]
        )
        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            source_label = uploaded.name

    with tab_sample:
        images = list_test_images()
        if images:
            sample_name = st.selectbox("Select test image", images)
            if st.button("Load sample", type="primary"):
                path = os.path.join(IMAGE_FOLDER, sample_name)
                img_bgr = cv2.imread(path)
                source_label = sample_name
        else:
            st.info(f"No images found in `{IMAGE_FOLDER}`.")

    if img_bgr is not None:
        st.markdown(f"**Source:** `{source_label}`")

        with st.spinner("Running OCR…"):
            detections = run_ocr_on_image(img_bgr, fast=fast_mode, min_score=min_score)

        col_img, col_text = st.columns([1.2, 1])
        with col_img:
            vis = draw_detections(img_bgr, detections)
            st.image(
                cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                caption="Detected text regions",
                use_container_width=True,
            )
        with col_text:
            st.subheader(f"Detected Text ({len(detections)} regions)")
            if detections:
                for i, det in enumerate(detections, 1):
                    st.markdown(
                        f"**{i}.** `{det['text']}` — confidence {det['score']:.2%}"
                    )
                full_text = " ".join(d["text"] for d in detections)
                st.text_area("Combined text", full_text, height=120)
            else:
                st.warning("No text detected above the confidence threshold.")

elif page == "Compare Results":
    st.title("Compare Ground Truth vs Prediction")
    st.markdown("Inspect OCR output against labeled ground truth.")

    images = list_test_images()
    if not images:
        st.warning(f"No test images in `{IMAGE_FOLDER}`.")
    else:
        selected = st.selectbox("Image", images)
        img_path = os.path.join(IMAGE_FOLDER, selected)
        stem = os.path.splitext(selected)[0]
        pred_path = os.path.join(PRED_FOLDER, f"{stem}.txt")
        gt_path = os.path.join(GT_FOLDER, f"gt_{stem}.txt")

        col_a, col_b = st.columns(2)
        with col_a:
            if os.path.exists(img_path):
                st.image(img_path, caption=selected, use_container_width=True)
            else:
                st.error("Image file not found.")

        gt_text = read_gt_for_image(f"gt_{stem}.txt") if os.path.exists(gt_path) else ""
        pred_text = ""
        if os.path.exists(pred_path):
            with open(pred_path, "r", encoding="utf-8") as f:
                pred_text = clean_text(f.read())

        with col_b:
            st.subheader("Ground Truth")
            st.text_area("GT", gt_text or "(not available)", height=140, disabled=True)
            st.subheader("Prediction")
            st.text_area("Pred", pred_text or "(not available)", height=140, disabled=True)

        if gt_text and pred_text:
            import Levenshtein

            sim = Levenshtein.ratio(
                " ".join(sorted(gt_text.split())),
                " ".join(sorted(pred_text.split())),
            )
            cov = (len(pred_text) / len(gt_text)) * 100 if gt_text else 0
            m1, m2 = st.columns(2)
            m1.metric("Similarity", f"{sim:.3f}")
            m2.metric("Coverage", f"{cov:.1f}%")

        if st.button("Run OCR on this image", type="primary"):
            img = cv2.imread(img_path)
            if img is not None:
                with st.spinner("Running OCR…"):
                    detections = run_ocr_on_image(img)
                vis = draw_detections(img, detections)
                st.image(
                    cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )
                st.code(" ".join(d["text"] for d in detections))
