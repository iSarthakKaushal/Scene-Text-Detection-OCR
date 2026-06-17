# Scene Text Detection & OCR

End-to-end scene text detection and recognition pipeline using **PaddleOCR**, with evaluation metrics and an interactive **Streamlit dashboard**.

## Features

- Text detection and recognition on scene images
- Image preprocessing (CLAHE, sharpening, denoising)
- OCR evaluation against ground-truth labels (Levenshtein similarity, coverage, precision/recall/F1)
- Interactive dashboard for live OCR demos and metrics visualization

## Project Structure

```
Scene_Text_Detection_OCR/
├── dashboard.py          # Streamlit web dashboard
├── run_pipeline.py       # Full OCR + evaluation pipeline
├── advanced_evaluate.py  # Advanced metrics + chart generation
├── evaluate.py           # Basic evaluation script
├── pipeline.py           # OCR with bounding-box visualization
├── src/
│   ├── detection/        # Text detector module
│   ├── recognition/      # Text recognizer module
│   ├── evaluation/       # Metric utilities
│   └── utils/            # Visualization helpers
├── data/test/            # Test images + ground truth (not in git)
├── outputs/              # Predictions and metrics (not in git)
└── requirements.txt
```

## Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/Scene_Text_Detection_OCR.git
cd Scene_Text_Detection_OCR

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

Place test images in `data/test/` and ground-truth files in `data/test/gt/`.

## Usage

### Run full pipeline

```bash
python run_pipeline.py              # process all images
python run_pipeline.py --fast       # faster, lighter preprocessing
python run_pipeline.py --limit 10   # process first 10 images only
python run_pipeline.py --force     # overwrite existing predictions
```

### Advanced evaluation (generates charts)

```bash
python advanced_evaluate.py
```

Charts are saved to `outputs/metrics/`.

### Launch dashboard

```bash
streamlit run dashboard.py
```

The dashboard opens at `http://localhost:8501` with:

- **Overview** — summary metrics and charts
- **Try OCR** — upload an image and see detected text
- **Compare** — side-by-side ground truth vs prediction for test images

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Scene Text Detection OCR pipeline and dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Scene_Text_Detection_OCR.git
git push -u origin main
```

## Requirements

- Python 3.10+
- CUDA GPU recommended (PaddleOCR GPU support)
- Windows/Linux

## License

MIT
