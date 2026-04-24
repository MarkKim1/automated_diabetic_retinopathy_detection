# Implementation Plan — Diabetic Retinopathy Detection
## CS 451 Final Project | Minseok Kim
## Created: 2026-04-14

---

## Current Progress
- [x] Proposal (Mar 11) — `Kim_Minseok_CS451_Proposal.pdf`
- [x] Data & EDA (Mar 25) — `notebooks/01_EDA_executed.ipynb`
  - 3,662 images → 3,534 after dedup
  - 5 classes: No DR (1800), Mild (344), Moderate (939), Severe (180), Proliferative DR (271)
  - Cleaned CSV: `data/processed/aptos2019_cleaned.csv`
  - 7 EDA visualizations saved in `figures/`
- [ ] Modeling (Apr 8 checkpoint missed — doing now)
- [ ] Final Presentation (Apr 17–24)
- [ ] Final Report & Code (Apr 30)

---

## Phase 1: Feature Engineering & Preprocessing (Notebook 02)

### 2.1 Load cleaned data
- Read `data/processed/aptos2019_cleaned.csv`
- Verify image paths are valid

### 2.2 Stratified train/val/test split
- 70% train / 15% val / 15% test
- Stratified by diagnosis class
- Save split assignments to CSV for reproducibility

### 2.3 Feature engineering (3+ engineered features)
1. **Green channel extraction** — best contrast for retinal vessels (confirmed in EDA)
2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)** — normalize local contrast
3. **Gaussian blur background subtraction** — `cv2.addWeighted(img, 4, blur, -4, 128)` to enhance microstructures
4. **Circle crop mask** — remove corner artifacts from rectangular images

### 2.4 Data augmentation pipeline (PyTorch transforms)
- Training: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(360), ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), Normalize(ImageNet mean/std)
- Validation/Test: Only Resize + Normalize

### 2.5 Class imbalance handling
- Compute inverse-frequency class weights
- Use WeightedRandomSampler for training DataLoader

---

## Phase 2: Modeling & Evaluation (Notebook 03)

### 3.1 Model 1: Baseline CNN (from scratch)
- Architecture: 4 Conv blocks (Conv2d → BatchNorm → ReLU → MaxPool) → AdaptiveAvgPool → FC → 5 classes
- Filters: 32 → 64 → 128 → 256
- Dropout: 0.5 before final FC

### 3.2 Model 2: ResNet-50 (transfer learning)
- Load pretrained ImageNet weights
- Replace final FC layer (2048 → 5)
- Strategy: freeze backbone → train head 5 epochs → unfreeze → fine-tune all 15 epochs
- Learning rate: 1e-4 for head, 1e-5 for backbone (discriminative LR)

### 3.3 Model 3 (bonus): DenseNet-121
- Same transfer learning strategy as ResNet-50
- For model comparison

### 3.4 Hyperparameter tuning
- Learning rate: [1e-3, 1e-4, 1e-5]
- Batch size: [16, 32]
- Dropout: [0.3, 0.5]
- Optimizer: Adam with weight decay 1e-4
- Scheduler: CosineAnnealingLR or ReduceLROnPlateau

### 3.5 Evaluation metrics
- **Primary:** Quadratic Weighted Kappa (competition metric)
- Accuracy (overall)
- Per-class Precision, Recall, F1-score
- Confusion matrix
- ROC-AUC (one-vs-rest)

### 3.6 Error analysis
- Visualize top misclassified images per class
- Identify patterns (brightness, blur, borderline cases)

### 3.7 Grad-CAM visualization
- Generate heatmaps on sample images per class
- Show what the model focuses on for each severity level

---

## Phase 3: Deployment — Gradio App

### App structure (`app.py`)
- **Left column:** Image upload, model selector dropdown (DenseNet-121/ResNet-50/Baseline CNN), class descriptions
- **Right column:**
  - Prediction confidence bar chart (gr.Label)
  - Preprocessing pipeline gallery (original → green → CLAHE → bg subtracted)
  - Grad-CAM attention map overlay
- **Examples:** one sample image per DR severity class
- Run with `python app.py` → launches on localhost:7860
- Save best model as `models/best_model.pth`

---

## Phase 4: Presentation (Apr 17–24)
- 10-minute talk + 3-min Q&A
- Slides: problem motivation → dataset → pipeline → results → live demo → limitations
- Live demo of Streamlit app

---

## Phase 5: IEEE Report (Apr 30)
- LaTeX, IEEEtran class, 6–8 pages
- Sections: Abstract, Introduction, Related Work (3+ refs), Data Description, Methodology, Results, Discussion, Conclusion, Individual Contributions, References, Appendix A (AI Log)
- Submit: .zip with main.tex, references.bib, figures/, main.pdf

---

## File Structure (target)
```
Final project/
├── data/
│   ├── raw/aptos2019/          # Original images + CSV
│   └── processed/              # Cleaned CSV, split CSVs
├── notebooks/
│   ├── 01_EDA_executed.ipynb   # Done
│   ├── 02_preprocessing.ipynb  # Feature engineering + splits
│   └── 03_modeling.ipynb       # Training + evaluation
├── src/                        # Reusable Python modules
│   ├── dataset.py              # PyTorch Dataset class
│   ├── models.py               # Model definitions
│   ├── train.py                # Training loop
│   └── utils.py                # Grad-CAM, metrics, helpers
├── models/                     # Saved model weights
├── figures/                    # All plots
├── app.py                      # Streamlit app
├── requirements.txt
├── README.md
├── ai_usage_log.md             # Appendix A source
├── PLAN.md                     # This file
└── report/                     # LaTeX source
    ├── main.tex
    ├── references.bib
    └── figures/
```
