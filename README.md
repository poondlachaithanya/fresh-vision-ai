# FreshVision AI

**Intelligent Food Freshness Detection and Quality Inspection System**

FreshVision AI is a beginner-friendly computer vision project that identifies fruits and vegetables, classifies them as **Fresh** or **Rotten**, shows prediction confidence, explains predictions with **Grad-CAM** heatmaps, tracks inspection history with charts, and exports downloadable **PDF** and **CSV** reports.

## Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow / Keras (MobileNetV2 Transfer Learning)
- **Image Processing & Explainability:** OpenCV, NumPy, Pillow, Grad-CAM
- **Data & Charts:** Pandas, Matplotlib, scikit-learn
- **Reports & Web UI:** ReportLab, Streamlit

## Project Structure

```text
FreshVision_AI/
├── dataset/                # Training and testing image datasets
├── models/                 # Saved trained MobileNetV2 model and class labels
├── reports/                # Saved inspection history CSV and generated PDF reports
├── sample_images/          # Sample fruit/vegetable images for quick testing
├── utils/
│   ├── preprocessing.py    # Image loading, resizing, and normalization helpers
│   └── visualization.py    # Heatmap formatting and Matplotlib analytics charts
├── app.py                  # Main Streamlit web application
├── train_model.py          # MobileNetV2 training script
├── predict.py              # Inference script (item, freshness, confidence %)
├── gradcam.py              # Grad-CAM heatmap generation
├── generate_report.py      # CSV logging and ReportLab PDF report generation
├── requirements.txt        # Python 3.11 compatible dependencies
├── README.md               # Project documentation
└── .gitignore              # Git ignore rules
```

## Environment Setup (Windows / PowerShell)

1. Activate the virtual environment:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the Streamlit app (once implemented):
   ```powershell
   streamlit run app.py
   ```
