"""
Gradio demo — Diabetic Retinopathy Severity Classifier
CS 451 Final Project | Minseok Kim
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# ── project imports ──────────────────────────────────────────
from src.models import BaselineCNN, get_resnet50, get_densenet121
from src.dataset import preprocess_image
from src.utils import GradCAM, overlay_gradcam

import gradio as gr

# ── constants ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data", "raw", "aptos2019", "colored_images")

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
CLASS_DESCRIPTIONS = {
    "No DR": "No signs of diabetic retinopathy detected.",
    "Mild": "Microaneurysms only.",
    "Moderate": "More than just microaneurysms but less than severe.",
    "Severe": "Severe non-proliferative DR — many hemorrhages, venous beading.",
    "Proliferative DR": "Neovascularization or vitreous/preretinal hemorrhage.",
}

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── model loading ────────────────────────────────────────────
MODEL_REGISTRY = {
    "DenseNet-121 (best)": {
        "build": lambda: get_densenet121(num_classes=5, pretrained=False),
        "weights": os.path.join(MODELS_DIR, "best_model.pth"),
        "is_checkpoint": True,  # has model_state_dict key
        "gradcam_layer": lambda m: m.features.denseblock4.denselayer16.conv2,
    },
    "ResNet-50": {
        "build": lambda: get_resnet50(num_classes=5, pretrained=False),
        "weights": os.path.join(MODELS_DIR, "resnet50_finetuned.pth"),
        "is_checkpoint": False,  # raw state_dict
        "gradcam_layer": lambda m: m.layer4[-1].conv3,
    },
    "Baseline CNN": {
        "build": lambda: BaselineCNN(num_classes=5),
        "weights": os.path.join(MODELS_DIR, "baseline_cnn.pth"),
        "is_checkpoint": False,
        "gradcam_layer": lambda m: m.features[-4],  # last Conv2d
    },
}

# Cache loaded models
_model_cache: dict = {}


def load_model(name: str):
    if name in _model_cache:
        return _model_cache[name]

    info = MODEL_REGISTRY[name]
    model = info["build"]()

    state = torch.load(info["weights"], map_location="cpu", weights_only=False)
    if info["is_checkpoint"]:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    model.to(DEVICE).eval()
    _model_cache[name] = model
    return model


# ── inference transforms ─────────────────────────────────────
inference_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ── core prediction function ────────────────────────────────
def predict(image_pil: Image.Image, model_name: str):
    """
    Takes a PIL image uploaded by the user + model choice.
    Returns: (confidences_dict, preprocessing_gallery, gradcam_overlay)
    """
    if image_pil is None:
        return None, None, None

    # 1. Convert to BGR for OpenCV preprocessing
    img_rgb = np.array(image_pil)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # 2. Apply feature engineering pipeline
    engineered = preprocess_image(img_bgr)  # uint8 3-channel (green, CLAHE, bg_sub)

    # 3. Build preprocessing preview gallery
    original_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    green_ch = engineered[:, :, 0]
    clahe_ch = engineered[:, :, 1]
    bg_sub_ch = engineered[:, :, 2]

    preview_images = [
        (original_resized, "Original — Raw fundus image as uploaded"),
        (green_ch, "Green Channel — Best contrast for retinal vessels"),
        (clahe_ch, "CLAHE — Local contrast normalization"),
        (bg_sub_ch, "BG Subtracted — Microstructure enhancement"),
    ]

    # 4. Transform for model input
    engineered_pil = Image.fromarray(engineered)
    input_tensor = inference_transform(engineered_pil).unsqueeze(0).to(DEVICE)

    # 5. Load model and predict
    model = load_model(model_name)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    confidences = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    # 6. Grad-CAM
    info = MODEL_REGISTRY[model_name]
    target_layer = info["gradcam_layer"](model)
    cam_gen = GradCAM(model, target_layer)
    cam_map, pred_class = cam_gen.generate(input_tensor)

    # Overlay on the original (resized) image
    gradcam_overlay = overlay_gradcam(original_resized, cam_map, alpha=0.4)

    return confidences, preview_images, gradcam_overlay


# ── example images ───────────────────────────────────────────
def get_examples():
    examples = []
    class_folders = {
        "No_DR": "No DR",
        "Mild": "Mild",
        "Moderate": "Moderate",
        "Severe": "Severe",
        "Proliferate_DR": "Proliferative DR",
    }
    for folder, label in class_folders.items():
        folder_path = os.path.join(DATA_DIR, folder)
        if os.path.isdir(folder_path):
            imgs = sorted(os.listdir(folder_path))
            if imgs:
                examples.append([
                    os.path.join(folder_path, imgs[0]),
                    "DenseNet-121 (best)",
                ])
    return examples


# ── Gradio UI ────────────────────────────────────────────────
def build_app():
    with gr.Blocks(title="DR Severity Classifier", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Diabetic Retinopathy Severity Classifier\n"
            "Upload a retinal fundus image to predict the severity of diabetic retinopathy.\n\n"
            "**Classes:** No DR | Mild | Moderate | Severe | Proliferative DR\n\n"
            "**Dataset:** APTOS 2019 (3,534 images) &nbsp;|&nbsp; "
            "**Best model:** DenseNet-121 (QWK = 0.797, AUC = 0.943)"
        )

        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(type="pil", label="Upload Retinal Image")
                model_dropdown = gr.Dropdown(
                    choices=list(MODEL_REGISTRY.keys()),
                    value="DenseNet-121 (best)",
                    label="Select Model",
                )
                predict_btn = gr.Button("Predict", variant="primary")

                gr.Markdown(
                    "### Severity Levels\n"
                    "| Level | Description |\n"
                    "|-------|-------------|\n"
                    + "\n".join(
                        f"| **{k}** | {v} |" for k, v in CLASS_DESCRIPTIONS.items()
                    )
                )

            with gr.Column(scale=2):
                label_output = gr.Label(label="Prediction Confidence", num_top_classes=5)
                gallery_output = gr.Gallery(
                    label="Preprocessing Pipeline",
                    columns=4,
                    rows=1,
                    height=320,
                    object_fit="contain",
                )
                gradcam_output = gr.Image(
                    label="Grad-CAM Attention Map — Highlights regions the model focuses on for its prediction. "
                          "Red/yellow areas indicate high importance; blue areas are ignored."
                )

        predict_btn.click(
            fn=predict,
            inputs=[img_input, model_dropdown],
            outputs=[label_output, gallery_output, gradcam_output],
        )

        examples = get_examples()
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[img_input, model_dropdown],
                label="Example Images (one per class)",
            )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", share=True)
