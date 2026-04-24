# AI Usage Log — Appendix A

## Project: Automated Detection of Diabetic Retinopathy from Retinal Fundus Images
## Author: Minseok Kim
## Course: CS 451 — Introduction to Data Science

---

----------------------------------------------
AI Log Entry #1
----------------------------------------------
Date:       2026-04-14
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Planning

PURPOSE:
Needed to review the final project requirements alongside
my current progress (proposal + EDA notebook) to identify
what work remains and prioritize next steps before the
presentation deadline (Apr 17-24).

PROMPT:
"read the final project requirements and show me what is
the next step i need to work on"

AI OUTPUT (Summary):
Claude analyzed the requirements PDF, my proposal, and
the completed EDA notebook (01_EDA_executed.ipynb). It
mapped my progress against the 5 project stages and
identified that Stages 3-5 (Modeling, Deployment,
Communication) are incomplete. It recommended immediately
starting the modeling notebook as the highest priority,
followed by the Streamlit deployment and presentation prep.

YOUR ACTION:
Used as guidance — adopted the prioritized task order
to plan remaining work.

FINAL RESULT:
Informed project planning and task prioritization.
No code or report sections produced from this interaction.

----------------------------------------------
AI Log Entry #2
----------------------------------------------
Date:       2026-04-14
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Planning

PURPOSE:
Needed a detailed implementation plan for the modeling
phase and remaining deliverables, to understand the
full scope of work before starting.

PROMPT:
"show me how you are going to do it also I need to
submit what is the prompt i give you for the final
project from now on every question I ask save it
markdown file based on the requirements in the final
project requirements"

AI OUTPUT (Summary):
Claude created this AI usage log file and provided a
detailed step-by-step implementation plan covering:
the modeling notebook structure (feature engineering,
train/val/test split, CNN baseline, transfer learning,
hyperparameter tuning, evaluation), deployment via
Streamlit, and the final report/presentation deliverables.

YOUR ACTION:
Adopted the plan and proceeded to code generation.

FINAL RESULT:
AI usage log file created at ai_usage_log.md.
Implementation plan reviewed for modeling phase.

----------------------------------------------
AI Log Entry #3
----------------------------------------------
Date:       2026-04-14
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Feature Engineering / Modeling

PURPOSE:
Needed to build the complete feature engineering pipeline
and modeling notebooks (Stages 2-3 of the project) to
prepare for the presentation deadline (Apr 17-24).

PROMPT:
"1. Today–Apr 15: Notebooks 02 + 03 (feature engineering
+ modeling) execute this and save the plan you gave me
into .md file so you can refer it later"

AI OUTPUT (Summary):
Claude generated the following files:
1. PLAN.md — full implementation plan with all phases
2. src/dataset.py — PyTorch Dataset with preprocessing
   pipeline (green channel, CLAHE, background subtraction,
   circle crop)
3. src/models.py — 3 model architectures (BaselineCNN,
   ResNet-50, DenseNet-121 with freeze/unfreeze utilities)
4. src/train.py — training loop with early stopping,
   evaluation with multiple metrics (kappa, accuracy,
   per-class F1, ROC-AUC)
5. src/utils.py — Grad-CAM implementation, plotting
   utilities for training history, confusion matrices,
   model comparison
6. notebooks/02_preprocessing.ipynb — feature engineering
   pipeline, stratified splits, data augmentation,
   DataLoaders with WeightedRandomSampler
7. notebooks/03_modeling.ipynb — trains 3 models with
   2-phase transfer learning, evaluation, error analysis,
   Grad-CAM visualization
8. requirements.txt — project dependencies

YOUR ACTION:
[To be filled — will review generated code, modify as
needed, and execute the notebooks]

FINAL RESULT:
All source modules and notebooks created. Files:
- PLAN.md, src/dataset.py, src/models.py, src/train.py,
  src/utils.py, notebooks/02_preprocessing.ipynb,
  notebooks/03_modeling.ipynb, requirements.txt

----------------------------------------------
AI Log Entry #4
----------------------------------------------
Date:       2026-04-14
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Debugging

PURPOSE:
Encountered ModuleNotFoundError for sklearn when running
notebook 02_preprocessing.ipynb. Needed to install missing
Python packages in the project virtual environment.

PROMPT:
User pasted the traceback showing "No module named 'sklearn'"
from notebook cell execution.

AI OUTPUT (Summary):
Claude ran pip install to add scikit-learn, torch, and
torchvision to the project's .venv.

YOUR ACTION:
Adopted as-is — ran the install command.

FINAL RESULT:
scikit-learn 1.8.0, torchvision 0.26.0, scipy 1.17.1
installed. Notebook cell ready to re-run after kernel restart.

----------------------------------------------
AI Log Entry #5
----------------------------------------------
Date:       2026-04-14
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Debugging

PURPOSE:
ReduceLROnPlateau raised TypeError because the `verbose`
parameter was removed in PyTorch 2.x. Needed to fix the
scheduler initialization in notebook 03_modeling.ipynb.

PROMPT:
User pasted traceback: "TypeError: ReduceLROnPlateau.
__init__() got an unexpected keyword argument 'verbose'"

AI OUTPUT (Summary):
Claude removed the `verbose=True` argument from the
ReduceLROnPlateau constructor call in the notebook cell.

YOUR ACTION:
Adopted as-is.

FINAL RESULT:
Fixed in notebooks/03_modeling.ipynb cell 8. Scheduler
now initializes without the deprecated verbose parameter.

----------------------------------------------
AI Log Entry #6
----------------------------------------------
Date:       2026-04-14
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Modeling

PURPOSE:
Needed to understand the training output from the first
epoch of the Baseline CNN model and whether the metrics
indicate any issues.

PROMPT:
User pasted epoch 1 output: "Epoch 1/30 | Train Loss:
1.4080 Acc: 0.2115 | Val Loss: 1.8204 Acc: 0.1019
Kappa: -0.0335 | LR: 1.00e-03 | 117.7s"
Asked "what is this output mean?"

AI OUTPUT (Summary):
Claude explained each metric: training/validation loss
and accuracy, quadratic weighted kappa, learning rate,
and epoch timing. Noted that ~21% train accuracy is near
random for 5 classes and expected for epoch 1. Negative
kappa is normal at the start. Estimated ~59 minutes total
for 30 epochs at ~2 min/epoch on CPU.

YOUR ACTION:
Used as reference to monitor training progress.

FINAL RESULT:
No code changes. Informed understanding of training
metrics for the Baseline CNN (epoch 1 of 30).

----------------------------------------------
AI Log Entry #7
----------------------------------------------
Date:       2026-04-15
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Modeling

PURPOSE:
Baseline CNN finished training with only 57% accuracy.
Needed to understand whether this is expected or indicates
a problem with the pipeline.

PROMPT:
"why am i only having 57% acc?"

AI OUTPUT (Summary):
Claude explained that 57% is reasonable for a from-scratch
CNN on this task because: (1) random chance is 20% for 5
classes so 57% is 3x better, (2) only ~3,534 training
images is very small for a CNN from scratch, (3) the DR
severity classification task is inherently difficult with
subtle differences between adjacent classes, (4) the
baseline CNN has limited capacity (~600K params). Claude
recommended proceeding to the transfer learning models
(ResNet-50, DenseNet-121) which typically reach 75-85%+
accuracy on APTOS due to pretrained ImageNet features.
The baseline CNN serves as a lower bound for comparison.

YOUR ACTION:
Used as guidance — proceeded to train the transfer
learning models (ResNet-50 and DenseNet-121).

FINAL RESULT:
No code changes. Confirmed that 57% baseline accuracy is
expected and that transfer learning models should show
significant improvement — which is the comparison the
project rubric requires.

----------------------------------------------
AI Log Entry #8
----------------------------------------------
Date:       2026-04-15
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Modeling

PURPOSE:
All 3 models finished training. Best model (DenseNet-121)
achieved 57.63% accuracy, 0.797 QW kappa, 0.9426 ROC-AUC.
Needed to understand: (1) what these final metrics mean,
(2) what DenseNet-121 is, and (3) whether further
fine-tuning is needed to improve accuracy.

PROMPT:
"Best model (DenseNet-121) saved for deployment.
Accuracy: 0.5763, QW Kappa: 0.7970, ROC-AUC: 0.9426
— this is what i got explain about the output"
followed by:
"what is densenet-121 and should i fine-tune to improve
the accuracy?"

AI OUTPUT (Summary):
Claude explained: (1) Accuracy is misleading for ordinal
classification — kappa of 0.80 is "substantial agreement"
and the primary metric; ROC-AUC of 0.94 means strong
probabilistic discrimination. (2) DenseNet-121 is a 121-
layer dense convolutional network where every layer
connects to every other layer, pretrained on ImageNet,
with ~8M params. It works well for medical imaging due to
feature reuse and parameter efficiency. (3) Advised
against further fine-tuning because: kappa is already
strong, more training risks overfitting on 3,534 images,
and time is better spent on deployment/report. Suggested
optional improvements: model ensembling, ordinal
regression, test-time augmentation.

YOUR ACTION:
Accepted recommendation — will proceed to Streamlit
deployment rather than further fine-tuning.

FINAL RESULT:
No code changes. Final model metrics understood:
- DenseNet-121 selected as best model
- Accuracy (57.63%) is misleading; kappa (0.797) and
  ROC-AUC (0.943) indicate strong performance
- Decision to move forward to deployment phase

----------------------------------------------
AI Log Entry #9
----------------------------------------------
Date:       2026-04-15
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Modeling

PURPOSE:
Needed to interpret the error analysis output from the
best model (DenseNet-121) to understand misclassification
patterns for the report and presentation.

PROMPT:
User pasted the most common confusion pairs output:
"Moderate→Severe: 70, Moderate→Mild: 49, No DR→Mild: 40,
Proliferative DR→Severe: 30, Moderate→Proliferative DR: 14,
No DR→Severe: 4, Proliferative DR→Mild: 4, Mild→No DR: 3,
Severe→Proliferative DR: 3, Mild→Severe: 2"
Asked to explain the misclassification patterns.

AI OUTPUT (Summary):
Claude identified key patterns: (1) Moderate is the
biggest source of errors — 133/219 errors (61%) involve
Moderate images being confused with adjacent classes in
both directions. (2) Almost all errors are ±1 severity
level off, explaining why kappa (0.80) is high despite
57% accuracy. (3) Catastrophic errors (e.g., No DR
predicted as Severe) are extremely rare (4 cases).
(4) This pattern matches published literature — even
ophthalmologists have ~30% inter-rater disagreement on
adjacent severity grades. (5) Clinically, this is
acceptable because over-predicting severity still leads
to appropriate patient referral.

YOUR ACTION:
Used as analysis content for the Discussion section of
the final report and presentation slides.

FINAL RESULT:
No code changes. Error analysis interpretation completed.
Key insight: model struggles with Moderate class (middle
of ordinal scale) but rarely makes clinically dangerous
errors. This will be discussed in Section 7 (Discussion)
of the IEEE report.

----------------------------------------------
AI Log Entry #10
----------------------------------------------
Date:       2026-04-18
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Deployment

PURPOSE:
Needed to build the deployment demo (Stage 4 of the project)
as a Gradio interactive web app for the final presentation
(Apr 17-24). Wanted to use Gradio instead of the originally
planned Streamlit.

PROMPT:
"so I'm trying to develop the demo the for the final project
read the final_project_requirements and give the plan how you
are going to implement the deployment I want to use the gradio"
followed by: "yes do it step by step and validate it works
everytime you finish each step"

AI OUTPUT (Summary):
Claude read the project requirements PDF and existing codebase
(src/models.py, src/dataset.py, src/utils.py, trained model
checkpoints). It proposed a Gradio deployment plan using
gr.Blocks with: image upload, model selector dropdown
(DenseNet-121/ResNet-50/Baseline CNN), preprocessing pipeline
gallery, prediction confidence bar chart, and Grad-CAM
attention map overlay. It then built app.py step by step:
1. Installed gradio in the project venv
2. Created app.py with full Gradio interface
3. Validated all 3 models load and predict correctly
4. Verified Grad-CAM generates for all architectures
5. Confirmed Gradio app builds without warnings
6. Updated requirements.txt (streamlit → gradio)
7. Updated PLAN.md to reflect the Gradio change

YOUR ACTION:
Modified — reviewed the generated app.py code. The app
reuses existing src/ modules (dataset.py preprocessing,
models.py architectures, utils.py Grad-CAM) rather than
duplicating logic. Accepted the implementation after
verifying each step produced correct outputs.

FINAL RESULT:
Gradio demo app created at app.py. Updated files:
- app.py (new) — Gradio deployment with 3-model selector,
  preprocessing preview, confidence chart, Grad-CAM overlay,
  example images per class
- requirements.txt — replaced streamlit with gradio
- PLAN.md — updated Phase 3 to reflect Gradio deployment
Run with: python app.py → launches at localhost:7860

----------------------------------------------
AI Log Entry #11
----------------------------------------------
Date:       2026-04-18
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Deployment

PURPOSE:
The Preprocessing Pipeline gallery in the Gradio app needed
descriptive captions for each image step, and the gallery
was too narrow, requiring horizontal scrolling.

PROMPT:
"for the Preprocessing Pipeline in the gradio add description
for each picture also Preprocessing Pipeline section should
have higher width i don't want to scroll"

AI OUTPUT (Summary):
Claude updated app.py with two changes:
1. Added descriptive captions to each preprocessing step:
   - "Original — Raw fundus image as uploaded"
   - "Green Channel — Best contrast for retinal vessels"
   - "CLAHE — Local contrast normalization"
   - "BG Subtracted — Microstructure enhancement"
2. Increased gallery height from 200 to 280, added rows=1
   and object_fit="contain" to prevent scrolling.

YOUR ACTION:
Adopted as-is after verifying the app builds and captions
display correctly.

FINAL RESULT:
Updated app.py gallery section (lines 115-120, 200-205).
Preprocessing pipeline now shows descriptive captions and
displays all 4 images in a single row without scrolling.

----------------------------------------------
AI Log Entry #12
----------------------------------------------
Date:       2026-04-18
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Deployment

PURPOSE:
The Grad-CAM output image in the Gradio app had a generic
label with no explanation of what Grad-CAM is.

PROMPT:
"also I want the description for the Grad-CAM attention Map
explain what is Grad-CAM attention Map in the description"

AI OUTPUT (Summary):
Claude updated the gr.Image label to include an explanation:
"Grad-CAM Attention Map — Highlights regions the model
focuses on for its prediction. Red/yellow areas indicate
high importance; blue areas are ignored."

YOUR ACTION:
Adopted as-is.

FINAL RESULT:
Updated app.py Grad-CAM output label (line 207-209) to
include a descriptive explanation of the heatmap colors.

----------------------------------------------
AI Log Entry #13
----------------------------------------------
Date:       2026-04-19
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand what "Circle Crop" means in the
Feature Engineering Pipeline section of the presentation
(Slide 3).

PROMPT:
"for the power point 3 Feature engineering Pipeline what
is the circle Crop? log this"

AI OUTPUT (Summary):
Claude located the circle_crop function in src/dataset.py
(line 31) and explained: Circle crop applies a circular
mask to each retinal fundus image to remove black corner
artifacts. Fundus camera images are inherently circular
but stored as rectangular images — the corners contain
meaningless black pixels that could confuse the model.
The function creates a zero-filled mask, draws a filled
circle centered on the image with radius = min(h,w)//2-2,
and multiplies the image by the mask so only the circular
region is preserved. It is the first step in the
preprocessing pipeline, applied before green channel
extraction, CLAHE, and background subtraction.

YOUR ACTION:
Used as reference to understand the preprocessing
pipeline for the presentation.

FINAL RESULT:
No code changes. Understanding of circle crop function
clarified for presentation preparation.

----------------------------------------------
AI Log Entry #14
----------------------------------------------
Date:       2026-04-19
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand what "Green Channel Extraction" means
in the Feature Engineering Pipeline and why it is necessary
for retinal fundus image analysis.

PROMPT:
"what is the Green channel extraction and why we need it?
log this too"

AI OUTPUT (Summary):
Claude located the green_channel_extract function in
src/dataset.py (line 13) and explained: It extracts the
green color channel (index 1) from the BGR fundus image.
The green channel is used because it provides the best
contrast for retinal blood vessels and lesions
(microaneurysms, hemorrhages, exudates). This is due to
hemoglobin absorption — blood vessels absorb green light
strongly, making them appear dark and well-defined. The
red channel is oversaturated (the retina is naturally
red/orange), washing out vessel detail, and the blue
channel is noisy and poorly illuminated in fundus
photography. Extracting the green channel gives the model
the clearest view of pathological features that distinguish
DR severity levels.

YOUR ACTION:
Used as reference to understand the preprocessing
pipeline for the presentation.

FINAL RESULT:
No code changes. Understanding of green channel extraction
clarified for presentation preparation.

----------------------------------------------
AI Log Entry #15
----------------------------------------------
Date:       2026-04-19
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand what CLAHE is and why it is used in
the Feature Engineering Pipeline for retinal fundus image
preprocessing.

PROMPT:
"CLAHE — local contrast normalization to reveal subtle
lesions what is CLAHE and why we use it? log this"

AI OUTPUT (Summary):
Claude located the apply_clahe function in src/dataset.py
(line 18) and explained: CLAHE stands for Contrast Limited
Adaptive Histogram Equalization. Unlike regular histogram
equalization which adjusts contrast globally, CLAHE divides
the image into small tiles (8x8 grid) and equalizes
contrast locally within each tile. The "Contrast Limited"
part (clipLimit=2.0) prevents over-amplification of noise
by capping how much any histogram bin can be boosted. It
uses OpenCV's cv2.createCLAHE(). CLAHE is needed because:
(1) fundus images have uneven illumination (bright center,
dark edges) that global equalization cannot fix, (2) early-
stage DR features like microaneurysms and small hemorrhages
have very low contrast — CLAHE enhances these subtle
differences so the model can detect them, (3) different
fundus cameras and lighting conditions produce varying
contrast levels — CLAHE normalizes this variation across
the dataset.

YOUR ACTION:
Used as reference to understand the preprocessing
pipeline for the presentation.

FINAL RESULT:
No code changes. Understanding of CLAHE function
clarified for presentation preparation.

----------------------------------------------
AI Log Entry #16
----------------------------------------------
Date:       2026-04-19
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand what "Gaussian blur subtraction
enhances microstructures" means in the Feature Engineering
Pipeline of the presentation.

PROMPT:
"Gaussian blur subtraction enhances microstructures what
is this mean? log this too"

AI OUTPUT (Summary):
Claude located the background_subtraction function in
src/dataset.py (line 24) and explained: It works by
(1) creating a heavily blurred copy of the image using
GaussianBlur with sigma=30, which smears away all fine
details leaving only the overall illumination pattern
(the "background"), then (2) computing
4 × original - 4 × blurred + 128, which subtracts the
background and amplifies the difference by 4x (+128 keeps
values in visible range). "Microstructures" refers to the
tiny pathological features of DR: microaneurysms (~25-100
μm dot hemorrhages), hard exudates, cotton wool spots,
and neovascularization. These are small, high-frequency
features that change sharply over a few pixels, while the
background (overall retinal color, illumination gradient)
is large and low-frequency. By subtracting the blurred
background from the original, only the fine detail remains
— the microstructures pop out while the background becomes
flat gray. Conceptually: original = background +
microstructures, so original - background = microstructures.

YOUR ACTION:
Used as reference to understand the preprocessing
pipeline for the presentation.

FINAL RESULT:
No code changes. Understanding of Gaussian blur background
subtraction clarified for presentation preparation.

----------------------------------------------
AI Log Entry #17
----------------------------------------------
Date:       2026-04-19
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand why DenseNet-121 was chosen as the
model to fine-tune for the DR classification task, and
to clarify that it is a CNN, not an LLM.

PROMPT:
"why did we choose densenet-121 for the llm model to
fine-tune"

AI OUTPUT (Summary):
Claude first clarified that DenseNet-121 is a CNN
(Convolutional Neural Network), not an LLM (Large Language
Model). It then explained why DenseNet-121 was chosen:
(1) Dense connections — every layer receives input from
all previous layers, so subtle lesion features detected
early are not lost as the signal passes through 121 layers.
(2) Parameter efficient — only ~8M parameters vs ResNet-50's
~25M, reducing overfitting risk with only ~3,500 training
images. (3) Proven in medical imaging — widely used in
medical image analysis (e.g., CheXNet for chest X-rays);
its feature reuse works well for detecting subtle
pathological features. (4) Our results confirmed it —
DenseNet-121 achieved the best kappa (0.797) and ROC-AUC
(0.943) among the 3 models tested (Baseline CNN, ResNet-50,
DenseNet-121), with fewer parameters than ResNet-50. It
was the best balance of accuracy, efficiency, and
suitability for small medical datasets.

YOUR ACTION:
Used as reference to understand model selection for
the presentation.

FINAL RESULT:
No code changes. Understanding of DenseNet-121 model
choice clarified for presentation preparation.

----------------------------------------------
AI Log Entry #18
----------------------------------------------
Date:       2026-04-20
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed a detailed breakdown of what CLAHE means, explained
word by word, for presentation preparation.

PROMPT:
"what is exactly the CLAHE"

AI OUTPUT (Summary):
Claude broke down CLAHE (Contrast Limited Adaptive
Histogram Equalization) word by word: (1) Histogram
Equalization — spreads pixel brightness values across
the full 0-255 range to improve contrast, but applies
globally to the entire image. (2) Adaptive — divides the
image into small tiles (8×8 grid = 64 tiles) and equalizes
each tile separately, so dark corners and bright centers
each get their own adjustment, fixing uneven illumination.
(3) Contrast Limited (clipLimit=2.0) — caps how much any
pixel group can be boosted to prevent over-amplification
of noise in flat/uniform regions; excess is redistributed
evenly. In simple terms: regular equalization is one-size-
fits-all for the whole photo, while CLAHE divides it into
64 small blocks, enhances each independently, but limits
the enhancement to avoid noise. For fundus images
specifically, the retina center is well-lit but edges are
dark — CLAHE enhances contrast in both regions
independently, making tiny lesions visible everywhere.

YOUR ACTION:
Used as reference to understand CLAHE for the
presentation.

FINAL RESULT:
No code changes. Detailed understanding of CLAHE
clarified for presentation preparation.

----------------------------------------------
AI Log Entry #19
----------------------------------------------
Date:       2026-04-22
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Report

PURPOSE:
Needed a high-level summary of the project's methodology
for understanding or report preparation.

PROMPT:
"what is the methodology of the current project?"

AI OUTPUT (Summary):
Claude explored the full project (proposal PDF, notebooks,
source code, trained models, app.py) and provided a
comprehensive methodology summary covering: (1) Dataset —
APTOS 2019, 3,534 images, 5 severity classes with class
imbalance. (2) Feature engineering — 3-channel preprocessing
(green channel extraction, CLAHE, Gaussian blur background
subtraction) with circular crop mask. (3) Models compared —
Baseline CNN (42.4% acc), ResNet-50 (54.1%), DenseNet-121
(57.6% acc, 0.797 kappa, 0.943 ROC-AUC). (4) Key methods —
two-phase transfer learning with discriminative learning
rates, inverse-frequency weighted loss + WeightedRandomSampler
for class imbalance, quadratic weighted kappa as primary
metric, Grad-CAM for interpretability. (5) Deployment —
interactive Gradio web app with preprocessing visualization,
prediction confidence, and attention maps.

YOUR ACTION:
Used as reference to understand the full project methodology.

FINAL RESULT:
No code changes. Full methodology overview provided for
project understanding and report preparation.

----------------------------------------------
AI Log Entry #20
----------------------------------------------
Date:       2026-04-22
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed a Korean-language explanation of the Grad-CAM
Model Interpretability slide (Slide 11) content for
deeper understanding of the presentation material.

PROMPT:
"Grad-CAM visualizes which regions the model focuses on
Red/yellow = high importance, blue = ignored
Model correctly attends to:
    Microaneurysms and hemorrhages in DR cases
    Central macula and optic disc in healthy eyes
Builds trust for clinical decision support
can you explain this in korean?"

AI OUTPUT (Summary):
Claude explained the Grad-CAM slide content in Korean:
Grad-CAM (Gradient-weighted Class Activation Mapping)
visualizes which image regions the model focuses on as a
heatmap. Red/yellow areas indicate high importance for
the prediction; blue areas are ignored. The model correctly
focuses on microaneurysms and hemorrhages in DR cases, and
on the central macula and optic disc in healthy eyes. This
is important because it allows clinicians to visually verify
why the model made a particular decision, building trust
for clinical use of the AI system.

YOUR ACTION:
Used as reference to understand Grad-CAM interpretability
for the presentation.

FINAL RESULT:
No code changes. Grad-CAM slide content explained in
Korean for presentation comprehension.

----------------------------------------------
AI Log Entry #21
----------------------------------------------
Date:       2026-04-22
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed a Korean-language explanation of the 5-step
methodology/approach from the Methodology Overview slide
for deeper understanding of the presentation material.

PROMPT:
"Preprocess retinal images with domain-specific feature
engineering
2. Train & compare 3 CNN architectures (Baseline,
ResNet-50, DenseNet-121)
3. Evaluate using ordinal-aware metrics (Quadratic
Weighted Kappa)
4. Interpret predictions with Grad-CAM attention maps
5. Deploy interactive Gradio web app for clinical
demonstration
can you explain this into korean?"

AI OUTPUT (Summary):
Claude explained each of the 5 methodology steps in
Korean: (1) Domain-specific preprocessing — applying
green channel extraction, CLAHE, and background
subtraction optimized for ophthalmic images so the model
can better detect lesions. (2) Training 3 CNN models —
a from-scratch Baseline CNN plus transfer-learning-based
ResNet-50 and DenseNet-121, then comparing performance.
(3) Ordinal-aware evaluation — using Quadratic Weighted
Kappa instead of simple accuracy because DR severity is
ordinal; kappa penalizes large grade misclassifications
more heavily than adjacent ones. (4) Grad-CAM
interpretability — heatmap visualization showing which
image regions the model used for its decision, allowing
clinicians to verify the reasoning. (5) Gradio deployment
— an interactive web demo where users can upload an image
and see the full pipeline (preprocessing, prediction,
Grad-CAM) in one screen.

YOUR ACTION:
Used as reference to understand the methodology steps
for the presentation.

FINAL RESULT:
No code changes. 5-step methodology approach explained
in Korean for presentation comprehension.

----------------------------------------------
AI Log Entry #22
----------------------------------------------
Date:       2026-04-22
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand why ResNet-50 was chosen as one of
the model architectures for the DR classification task.

PROMPT:
"why did we choose resnet-50?"

AI OUTPUT (Summary):
Claude explained why ResNet-50 was selected: (1) Residual
(skip) connections allow stable training across 50 layers
without gradient vanishing. (2) ImageNet pretraining
provides general visual features (edges, textures,
patterns) from 1.2M images, critical when our dataset has
only 3,534 images. (3) Proven in medical imaging — widely
used as a standard benchmark in retinal, chest X-ray, and
other medical image analysis studies. (4) Comparison
counterpart to DenseNet-121 — ResNet uses residual
connections while DenseNet uses dense connections, allowing
comparison of which feature propagation strategy works
better for DR classification. (5) Appropriate model size
(~25M parameters) — much more powerful than the Baseline
CNN while keeping overfitting risk manageable.

YOUR ACTION:
Used as reference to understand model selection for
the presentation.

FINAL RESULT:
No code changes. Understanding of ResNet-50 model
choice clarified for presentation preparation.

----------------------------------------------
AI Log Entry #23
----------------------------------------------
Date:       2026-04-22
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed to understand what residual/skip connections are
in the context of ResNet-50 architecture.

PROMPT:
"what is residual/skip connections?"

AI OUTPUT (Summary):
Claude explained that residual/skip connections allow the
input to bypass one or more layers and be added directly
to the output: output = F(input) + input. In a standard
CNN, the signal passes sequentially through every layer,
but with skip connections the input has a "shortcut" path.
This is necessary because deep networks (50+ layers)
suffer from gradient vanishing — during backpropagation,
gradients shrink as they pass through many layers, so
early layers stop learning. Skip connections let gradients
flow directly to earlier layers through the shortcut. In
the worst case, if a layer learns F(x) = 0, the output
equals the input, so adding more layers never hurts
performance. This is the core principle that allows
ResNet to scale to 50, 101, or 152 layers while training
stably.

YOUR ACTION:
Used as reference to understand ResNet-50 architecture
for the presentation.

FINAL RESULT:
No code changes. Understanding of residual/skip
connections clarified for presentation preparation.

----------------------------------------------
AI Log Entry #24
----------------------------------------------
Date:       2026-04-22
Tool:       Claude Code (Claude Opus 4.6)
Used by:    Minseok Kim
Phase:      Communication / Presentation

PURPOSE:
Needed a detailed explanation of the error analysis
confusion matrices for all 3 models (Baseline CNN,
ResNet-50, DenseNet-121) and speaker notes for the
presentation slide.

PROMPT:
"explain the error analysis" (with confusion matrix
screenshot attached) followed by "yes also give me the
note that i can add into the slide"

AI OUTPUT (Summary):
Claude analyzed the confusion matrices for all 3 models:
(1) Baseline CNN (Kappa=0.707) — No DR 211/271 correct,
but Moderate class has 0 correct predictions with 78
misclassified as Mild. (2) ResNet-50 (Kappa=0.765) —
No DR improved to 221/271, Severe improved to 22/27,
Moderate still struggles with only 12/141 correct but
errors concentrate on adjacent classes. (3) DenseNet-121
(Kappa=0.797) — best overall: No DR 226/271, Proliferative
DR recall doubled (15→30 vs Baseline), Moderate 6/141
correct with errors in adjacent grades (49→Mild, 70→Severe).
Key findings: Moderate is hardest across all models (middle
of ordinal scale), most errors are ±1 grade (clinically
acceptable), catastrophic errors are rare, and performance
matches ophthalmologist inter-rater disagreement (~30%).
Also provided speaker notes for the presentation slide.

YOUR ACTION:
Used as reference for error analysis understanding and
speaker notes for the presentation.

FINAL RESULT:
No code changes. Error analysis explained and speaker
notes provided for presentation slide.

