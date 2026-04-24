"""
Generate final presentation slides (PPTX) for CS 451 Final Project.
Diabetic Retinopathy Severity Classification — Minseok Kim
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
OUT = os.path.join(BASE, "presentation.pptx")

# ── Colors ───────────────────────────────────────────────────
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)
DARK = RGBColor(0x1B, 0x1B, 0x2F)
ACCENT = RGBColor(0x00, 0x7A, 0xCC)
LIGHT_BG = RGBColor(0xF0, 0xF4, 0xF8)
GRAY = RGBColor(0x66, 0x66, 0x66)
GREEN = RGBColor(0x28, 0xA7, 0x45)
RED = RGBColor(0xDC, 0x35, 0x45)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# ── Helpers ──────────────────────────────────────────────────
def add_bg(slide, color=WHITE):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 bold=False, color=BLACK, align=PP_ALIGN.LEFT, font_name="Calibri"):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = align
    return tf


def add_bullet_slide(slide, left, top, width, height, items, font_size=20,
                     color=BLACK, spacing=Pt(6)):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = spacing
        p.level = 0
    return tf


def add_image_safe(slide, path, left, top, width=None, height=None):
    if os.path.exists(path):
        slide.shapes.add_picture(path, left, top, width, height)
    else:
        add_text_box(slide, left, top, Inches(3), Inches(0.5),
                     f"[Missing: {os.path.basename(path)}]", 14, color=RED)


def section_header(slide, number, title):
    """Add a colored bar + section title at the top."""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(1.2)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK
    shape.line.fill.background()
    add_text_box(slide, Inches(0.8), Inches(0.15), Inches(11), Inches(1.0),
                 f"{number}  {title}", font_size=36, bold=True, color=WHITE)


# ═══════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])  # blank
add_bg(sl, DARK)
add_text_box(sl, Inches(1), Inches(1.5), Inches(11), Inches(1.5),
             "Automated Detection of\nDiabetic Retinopathy Severity",
             font_size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text_box(sl, Inches(1), Inches(3.5), Inches(11), Inches(0.8),
             "From Retinal Fundus Images Using Deep Learning",
             font_size=26, color=RGBColor(0xAA, 0xCC, 0xEE), align=PP_ALIGN.CENTER)
add_text_box(sl, Inches(1), Inches(5.0), Inches(11), Inches(0.6),
             "Minseok Kim",
             font_size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text_box(sl, Inches(1), Inches(5.6), Inches(11), Inches(0.6),
             "CS 451 — Introduction to Data Science  |  Spring 2026",
             font_size=20, color=RGBColor(0x99, 0xAA, 0xBB), align=PP_ALIGN.CENTER)


# ═══════════════════════════════════════════════════════════════
# SLIDE 2 — Problem Motivation
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "01", "Problem Motivation")

bullets = [
    "Diabetic retinopathy (DR) is the leading cause of blindness in working-age adults",
    "Affects ~100 million people worldwide; early detection prevents 95% of vision loss",
    "Manual screening by ophthalmologists is slow, expensive, and inconsistent",
    "Goal: automate DR severity grading from retinal fundus photographs",
    "5 severity levels: No DR → Mild → Moderate → Severe → Proliferative DR",
]
add_bullet_slide(sl, Inches(0.8), Inches(1.6), Inches(7), Inches(5),
                 bullets, font_size=22)

add_image_safe(sl, os.path.join(FIG, "02_sample_images.png"),
               Inches(7.8), Inches(1.6), width=Inches(5))


# ═══════════════════════════════════════════════════════════════
# SLIDE 3 — Dataset
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "02", "Dataset — APTOS 2019")

bullets = [
    "Source: Kaggle APTOS 2019 Blindness Detection Competition",
    "3,662 retinal fundus images → 3,534 after deduplication",
    "5 classes with significant imbalance:",
    "    No DR: 1,800 (51%)  |  Mild: 344 (10%)  |  Moderate: 939 (27%)",
    "    Severe: 180 (5%)  |  Proliferative DR: 271 (8%)",
    "Real-world data quality challenges: varying brightness, artifacts, noise",
]
add_bullet_slide(sl, Inches(0.8), Inches(1.6), Inches(6.5), Inches(5),
                 bullets, font_size=20)

add_image_safe(sl, os.path.join(FIG, "01_class_distribution.png"),
               Inches(7.5), Inches(1.6), width=Inches(5.3))


# ═══════════════════════════════════════════════════════════════
# SLIDE 4 — Feature Engineering Pipeline
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "03", "Feature Engineering Pipeline")

bullets = [
    "1. Circle crop — remove black corner artifacts",
    "2. Green channel extraction — best contrast for retinal vessels",
    "3. CLAHE — local contrast normalization to reveal subtle lesions",
    "4. Background subtraction — Gaussian blur subtraction enhances microstructures",
    "",
    "Output: 3-channel engineered image (green, CLAHE, bg-subtracted)",
    "Compatible with pretrained ImageNet model input format",
]
add_bullet_slide(sl, Inches(0.8), Inches(1.6), Inches(5.5), Inches(4.5),
                 bullets, font_size=19)

add_image_safe(sl, os.path.join(FIG, "08_feature_engineering_pipeline.png"),
               Inches(6.5), Inches(1.5), width=Inches(6.3))


# ═══════════════════════════════════════════════════════════════
# SLIDE 5 — Data Augmentation & Class Imbalance
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "04", "Data Augmentation & Class Imbalance")

bullets = [
    "Train/Val/Test split: 70% / 15% / 15% (stratified by class)",
    "",
    "Training augmentations:",
    "    Random horizontal & vertical flip",
    "    Random rotation (0–360°)",
    "    Color jitter (brightness, contrast, saturation)",
    "    Normalize to ImageNet mean/std",
    "",
    "Class imbalance handling:",
    "    Inverse-frequency class weights",
    "    WeightedRandomSampler for balanced mini-batches",
]
add_bullet_slide(sl, Inches(0.8), Inches(1.6), Inches(6), Inches(5),
                 bullets, font_size=19)

add_image_safe(sl, os.path.join(FIG, "10_augmented_samples.png"),
               Inches(7), Inches(1.5), width=Inches(5.8))


# ═══════════════════════════════════════════════════════════════
# SLIDE 6 — Models
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "05", "Model Architectures")

bullets = [
    "Model 1: Baseline CNN (from scratch)",
    "    4 Conv blocks (32→64→128→256), ~600K parameters",
    "    Serves as lower bound for comparison",
    "",
    "Model 2: ResNet-50 (transfer learning)",
    "    50-layer residual network, pretrained on ImageNet",
    "    2-phase: freeze backbone → train head → unfreeze → fine-tune all",
    "",
    "Model 3: DenseNet-121 (transfer learning)",
    "    121-layer dense network with feature reuse, ~8M parameters",
    "    Same 2-phase transfer learning strategy",
    "",
    "Hyperparameter tuning: learning rate, dropout, batch size",
    "Optimizer: Adam + CosineAnnealingLR / ReduceLROnPlateau",
]
add_bullet_slide(sl, Inches(0.8), Inches(1.6), Inches(11), Inches(5.5),
                 bullets, font_size=19)


# ═══════════════════════════════════════════════════════════════
# SLIDE 7 — Training Curves
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "06", "Training History")

add_text_box(sl, Inches(0.5), Inches(1.4), Inches(4), Inches(0.5),
             "Baseline CNN", font_size=18, bold=True, color=DARK, align=PP_ALIGN.CENTER)
add_image_safe(sl, os.path.join(FIG, "11_cnn_training_history.png"),
               Inches(0.3), Inches(1.9), width=Inches(4))

add_text_box(sl, Inches(4.7), Inches(1.4), Inches(4), Inches(0.5),
             "ResNet-50", font_size=18, bold=True, color=DARK, align=PP_ALIGN.CENTER)
add_image_safe(sl, os.path.join(FIG, "12_resnet50_training_history.png"),
               Inches(4.5), Inches(1.9), width=Inches(4))

add_text_box(sl, Inches(8.9), Inches(1.4), Inches(4), Inches(0.5),
             "DenseNet-121", font_size=18, bold=True, color=DARK, align=PP_ALIGN.CENTER)
add_image_safe(sl, os.path.join(FIG, "13_densenet121_training_history.png"),
               Inches(8.7), Inches(1.9), width=Inches(4))


# ═══════════════════════════════════════════════════════════════
# SLIDE 8 — Results Comparison
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "07", "Results — Model Comparison")

# Results table as text
table_data = [
    ("Model", "Accuracy", "QW Kappa", "ROC-AUC"),
    ("Baseline CNN", "42.4%", "0.574", "0.856"),
    ("ResNet-50", "54.1%", "0.770", "0.930"),
    ("DenseNet-121", "57.6%", "0.797", "0.943"),
]
table = sl.shapes.add_table(4, 4, Inches(0.8), Inches(1.5), Inches(5.5), Inches(2.2)).table
for col_idx in range(4):
    table.columns[col_idx].width = Inches(1.375)

for row_idx, row_data in enumerate(table_data):
    for col_idx, val in enumerate(row_data):
        cell = table.cell(row_idx, col_idx)
        cell.text = val
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(16)
        p.font.name = "Calibri"
        p.alignment = PP_ALIGN.CENTER
        if row_idx == 0:
            p.font.bold = True
            p.font.color.rgb = WHITE
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK
        elif row_idx == 3:
            p.font.bold = True
            p.font.color.rgb = ACCENT

bullets = [
    "Primary metric: Quadratic Weighted Kappa (ordinal task)",
    "Kappa 0.797 = 'substantial agreement'",
    "Most errors are ±1 severity level (clinically acceptable)",
    "DenseNet-121 selected as best model for deployment",
]
add_bullet_slide(sl, Inches(0.8), Inches(4.0), Inches(5.5), Inches(3),
                 bullets, font_size=18)

add_image_safe(sl, os.path.join(FIG, "14_model_comparison.png"),
               Inches(6.8), Inches(1.5), width=Inches(6))


# ═══════════════════════════════════════════════════════════════
# SLIDE 9 — Confusion Matrices & Error Analysis
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "08", "Error Analysis")

add_image_safe(sl, os.path.join(FIG, "15_confusion_matrices.png"),
               Inches(0.3), Inches(1.4), width=Inches(7))

bullets = [
    "Most confusion between adjacent classes:",
    "    Moderate→Severe: 70 cases",
    "    Moderate→Mild: 49 cases",
    "    No DR→Mild: 40 cases",
    "",
    "Catastrophic errors are rare:",
    "    No DR→Severe: only 4 cases",
    "",
    "Matches ophthalmologist inter-rater",
    "disagreement (~30% on adjacent grades)",
]
add_bullet_slide(sl, Inches(7.5), Inches(1.5), Inches(5.3), Inches(5.5),
                 bullets, font_size=18)


# ═══════════════════════════════════════════════════════════════
# SLIDE 10 — Grad-CAM Interpretability
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "09", "Model Interpretability — Grad-CAM")

bullets = [
    "Grad-CAM visualizes which regions the model focuses on",
    "Red/yellow = high importance, blue = ignored",
    "Model correctly attends to:",
    "    Microaneurysms and hemorrhages in DR cases",
    "    Central macula and optic disc in healthy eyes",
    "Builds trust for clinical decision support",
]
add_bullet_slide(sl, Inches(0.8), Inches(1.6), Inches(4.5), Inches(4),
                 bullets, font_size=19)

add_image_safe(sl, os.path.join(FIG, "17_gradcam.png"),
               Inches(5.5), Inches(1.4), width=Inches(7.3))


# ═══════════════════════════════════════════════════════════════
# SLIDE 11 — Live Demo
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, DARK)
add_text_box(sl, Inches(1), Inches(2.0), Inches(11), Inches(1.5),
             "Live Demo",
             font_size=48, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text_box(sl, Inches(1), Inches(3.8), Inches(11), Inches(1),
             "Gradio Interactive App — localhost:7860",
             font_size=28, color=RGBColor(0xAA, 0xCC, 0xEE), align=PP_ALIGN.CENTER)

demo_items = [
    "Upload retinal image  →  Preprocessing preview  →  Severity prediction  →  Grad-CAM heatmap",
]
add_bullet_slide(sl, Inches(2), Inches(5.0), Inches(9), Inches(1.5),
                 demo_items, font_size=22, color=RGBColor(0xCC, 0xDD, 0xEE))


# ═══════════════════════════════════════════════════════════════
# SLIDE 12 — Lessons Learned & Limitations
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, WHITE)
section_header(sl, "10", "Lessons Learned & Limitations")

add_text_box(sl, Inches(0.8), Inches(1.5), Inches(5.5), Inches(0.5),
             "Lessons Learned", font_size=24, bold=True, color=DARK)
lessons = [
    "Feature engineering matters more than model complexity",
    "Transfer learning is essential with small medical datasets",
    "Kappa is far more informative than accuracy for ordinal tasks",
    "Grad-CAM builds interpretability and trust",
]
add_bullet_slide(sl, Inches(0.8), Inches(2.1), Inches(5.5), Inches(3),
                 lessons, font_size=19)

add_text_box(sl, Inches(7), Inches(1.5), Inches(5.5), Inches(0.5),
             "Limitations", font_size=24, bold=True, color=RED)
limits = [
    "Small dataset (3,534 images) limits generalization",
    "Single data source (APTOS 2019) — no external validation",
    "Moderate class is hardest to distinguish (ordinal boundary)",
    "CPU-only training limited hyperparameter search",
]
add_bullet_slide(sl, Inches(7), Inches(2.1), Inches(5.5), Inches(3),
                 limits, font_size=19)

add_text_box(sl, Inches(0.8), Inches(5.0), Inches(11), Inches(0.5),
             "Future Work", font_size=24, bold=True, color=ACCENT)
future = [
    "Larger datasets (EyePACS, Messidor-2) for external validation",
    "Ordinal regression loss to leverage severity ordering",
    "Model ensembling (DenseNet + ResNet) for improved robustness",
    "Test-time augmentation for more stable predictions",
]
add_bullet_slide(sl, Inches(0.8), Inches(5.6), Inches(11), Inches(2),
                 future, font_size=19)


# ═══════════════════════════════════════════════════════════════
# SLIDE 13 — Thank You / Q&A
# ═══════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(sl, DARK)
add_text_box(sl, Inches(1), Inches(2.0), Inches(11), Inches(1.5),
             "Thank You",
             font_size=48, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text_box(sl, Inches(1), Inches(3.8), Inches(11), Inches(1),
             "Questions?",
             font_size=32, color=RGBColor(0xAA, 0xCC, 0xEE), align=PP_ALIGN.CENTER)
add_text_box(sl, Inches(1), Inches(5.5), Inches(11), Inches(0.6),
             "Minseok Kim  |  CS 451  |  Spring 2026",
             font_size=20, color=RGBColor(0x99, 0xAA, 0xBB), align=PP_ALIGN.CENTER)


# ═══════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════
prs.save(OUT)
print(f"Saved: {OUT}")
print(f"Total slides: {len(prs.slides)}")
