# Diabetic Retinopathy Severity Classification

**CS 451 — Introduction to Data Science | Final Project**
**Author:** Minseok Kim

Automated detection and severity grading of diabetic retinopathy (DR) from retinal fundus images using deep learning. The system classifies images into five severity levels: No DR, Mild, Moderate, Severe, and Proliferative DR.

![Sample retinal fundus images across severity levels](figures/02_sample_images.png)

## Dataset

**APTOS 2019 Blindness Detection** — 3,534 retinal fundus images (after deduplication) across 5 severity classes.

| Class | Count |
|-------|-------|
| No DR | 1,800 |
| Mild | 344 |
| Moderate | 939 |
| Severe | 180 |
| Proliferative DR | 271 |

Source: Kaggle (APTOS 2019 Blindness Detection Competition)

![Class distribution](figures/01_class_distribution.png)

## Project Structure

```
├── app.py                      # Gradio demo app
├── requirements.txt            # Python dependencies
├── data/
│   ├── raw/aptos2019/          # Original images + CSV
│   └── processed/              # Cleaned CSV, train/val/test splits
├── notebooks/
│   ├── 01_EDA_executed.ipynb   # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Feature engineering + data splits
│   └── 03_modeling.ipynb       # Model training + evaluation
├── src/
│   ├── dataset.py              # PyTorch Dataset + preprocessing pipeline
│   ├── models.py               # Model architectures (CNN, ResNet-50, DenseNet-121)
│   ├── train.py                # Training loop + evaluation functions
│   └── utils.py                # Grad-CAM, plotting utilities
├── models/                     # Saved model weights
│   ├── best_model.pth          # DenseNet-121 (best)
│   ├── resnet50_finetuned.pth
│   ├── densenet121_finetuned.pth
│   └── baseline_cnn.pth
├── figures/                    # All generated plots
└── ai_usage_log.md             # AI usage documentation (Appendix A)
```

## Setup

**Requirements:** Python 3.10+

```bash
# Clone or unzip the project
cd "Final project"

# Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

## Running the Demo

```bash
python app.py
```

Opens a Gradio web interface at `http://localhost:7860` where you can:
- Upload a retinal fundus image
- Select a model (DenseNet-121, ResNet-50, or Baseline CNN)
- View preprocessing pipeline steps (green channel, CLAHE, background subtraction)
- See prediction confidence for all 5 severity classes
- Visualize Grad-CAM attention heatmap

## Reproducing Results

Run the notebooks in order:

1. **`01_EDA_executed.ipynb`** — Data loading, quality assessment, 7 EDA visualizations
2. **`02_preprocessing.ipynb`** — Feature engineering pipeline, stratified train/val/test split (70/15/15), data augmentation, class-weighted sampling
3. **`03_modeling.ipynb`** — Trains 3 models, evaluates with multiple metrics, error analysis, Grad-CAM

Training was performed on CPU (~2 min/epoch). Pre-trained model weights are included in `models/` so you can skip training and go directly to the demo.

## Feature Engineering

Three engineered features beyond raw pixel values:

1. **Green channel extraction** — Best contrast channel for retinal vessel visualization
2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)** — Normalizes local contrast to reveal subtle lesions
3. **Gaussian blur background subtraction** — Enhances microstructures (microaneurysms, hemorrhages)

Additionally: circular crop mask to remove corner artifacts.

![Feature engineering pipeline](figures/08_feature_engineering_pipeline.png)

## Models & Results

| Model | Accuracy | QW Kappa | ROC-AUC |
|-------|----------|----------|---------|
| Baseline CNN (from scratch) | 42.4% | 0.574 | 0.856 |
| ResNet-50 (transfer learning) | 54.1% | 0.770 | 0.930 |
| **DenseNet-121 (transfer learning)** | **57.6%** | **0.797** | **0.943** |

**Primary metric:** Quadratic Weighted Kappa (ordinal classification). DenseNet-121 achieves "substantial agreement" (kappa > 0.75) despite moderate accuracy, because most errors are between adjacent severity levels.

![Model comparison](figures/14_model_comparison.png)

![Confusion matrices](figures/15_confusion_matrices.png)

![Grad-CAM visualizations](figures/17_gradcam.png)

## Tech Stack

- **Data:** pandas, OpenCV, scikit-learn
- **Modeling:** PyTorch, torchvision (pretrained ImageNet weights)
- **Visualization:** matplotlib, seaborn
- **Deployment:** Gradio
- **Interpretability:** Grad-CAM
