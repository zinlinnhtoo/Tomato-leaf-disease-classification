"""Gradio web demo: upload (or photograph) a tomato leaf and get a disease prediction.

What it shows:
    - the top-3 predicted classes with their probabilities
    - a Grad-CAM heatmap: which parts of the image the network used for its top prediction
    - a short description of the predicted disease and a basic suggested action
    - a warning when the model is unsure (top probability below 0.5)

The model is loaded once at startup: ResNet18 (models/resnet18.pt) if it exists,
otherwise LeafCNN (models/cnn_aug.pt).

Run from the project root:
    venv\\Scripts\\python.exe app.py          (Windows)
    venv/bin/python app.py                   (macOS / Linux)
then open http://127.0.0.1:7860 in a browser. Stop the app with Ctrl+C.

This is a student project. The predictions and advice are NOT agricultural advice.
"""

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.config import IMG_SIZE_CNN, IMG_SIZE_RESNET, MODELS_DIR, PROJECT_ROOT, get_device
from src.data import get_class_names, get_split, get_transforms
from src.models import LeafCNN, build_resnet18
from src.robustness import center_square_crop

LOW_CONFIDENCE_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Disease information (short, general descriptions; not professional advice)
# ---------------------------------------------------------------------------
DISEASE_INFO: dict[str, dict[str, str]] = {
    "bacterial_spot": {
        "name": "Bacterial spot",
        "description": "A bacterial disease (Xanthomonas) that causes small, dark, water-soaked spots on leaves, "
                       "often with a yellow halo. It spreads with splashing water and in warm, wet weather.",
        "action": "Remove badly affected leaves, avoid overhead watering and working with wet plants, "
                  "and use disease-free seed or transplants next season.",
    },
    "early_blight": {
        "name": "Early blight",
        "description": "A fungal disease (Alternaria) that produces brown spots with concentric rings "
                       "('target' pattern), usually starting on older, lower leaves.",
        "action": "Remove infected lower leaves, mulch to stop soil splashing onto leaves, "
                  "and rotate crops so tomatoes are not grown in the same spot every year.",
    },
    "healthy": {
        "name": "Healthy",
        "description": "No signs of the nine diseases the model knows about.",
        "action": "Keep monitoring the plant regularly; problems are easiest to control when caught early.",
    },
    "late_blight": {
        "name": "Late blight",
        "description": "A fast-spreading disease (Phytophthora infestans) with large, dark, greasy-looking patches, "
                       "sometimes with white growth on the underside of the leaf in humid weather.",
        "action": "Act quickly: remove and bag infected plant parts (do not compost them) and check nearby "
                  "tomato and potato plants. Local agricultural services often issue late-blight warnings.",
    },
    "leaf_mold": {
        "name": "Leaf mold",
        "description": "A fungal disease (Passalora fulva), common in greenhouses: pale yellow patches on the top "
                       "of the leaf and olive-green to brown mould on the underside.",
        "action": "Improve air circulation and lower the humidity (ventilate, space plants out), "
                  "and remove affected leaves.",
    },
    "mosaic_virus": {
        "name": "Tomato mosaic virus",
        "description": "A virus that causes a light and dark green mottled ('mosaic') pattern and sometimes "
                       "distorted, fern-like leaves. It spreads easily by touch and on tools.",
        "action": "There is no cure: remove infected plants, wash hands and disinfect tools, "
                  "and choose resistant varieties in the future.",
    },
    "septoria_leaf_spot": {
        "name": "Septoria leaf spot",
        "description": "A fungal disease (Septoria lycopersici) with many small, round spots that have dark "
                       "edges and grey-white centres, starting on lower leaves.",
        "action": "Remove infected leaves, avoid wetting the foliage when watering, "
                  "and clear plant debris at the end of the season.",
    },
    "spider_mites_two_spotted_spider_mite": {
        "name": "Spider mites (two-spotted spider mite)",
        "description": "Tiny mites that feed on the underside of leaves, causing fine yellow speckling, "
                       "bronzing and sometimes fine webbing, especially in hot, dry conditions.",
        "action": "Check the leaf undersides; spraying the plants with water and encouraging natural predators "
                  "can reduce mite numbers.",
    },
    "target_spot": {
        "name": "Target spot",
        "description": "A fungal disease (Corynespora cassiicola) with brown spots that can show concentric "
                       "rings, similar to early blight, on leaves, stems and fruit.",
        "action": "Remove affected leaves, improve air flow around the plants and avoid long periods "
                  "of leaf wetness.",
    },
    "yellow_leaf_curl_virus": {
        "name": "Tomato yellow leaf curl virus",
        "description": "A virus spread by whiteflies: leaves turn yellow at the edges, curl upwards and stay small; "
                       "plants become stunted.",
        "action": "There is no cure: remove infected plants and control whiteflies (e.g. with insect nets); "
                  "resistant varieties are available.",
    },
}

DISCLAIMER = ("⚠️ **Student project, not agricultural advice.** The model was trained only on lab photos of single "
              "tomato leaves (PlantVillage dataset) and can be wrong, especially on real field photos. "
              "Ask a local agricultural advisor before acting on a diagnosis.")

# ---------------------------------------------------------------------------
# Load the model ONCE at startup
# ---------------------------------------------------------------------------
DEVICE = get_device()
CLASS_NAMES = get_class_names()


def load_best_model() -> tuple[torch.nn.Module, str, int, torch.nn.Module]:
    """Load ResNet18 if its weights exist, otherwise LeafCNN.

    Returns:
        ``(model, model_name, image_size, grad_cam_target_layer)``
    """
    resnet_path = MODELS_DIR / "resnet18.pt"
    cnn_path = MODELS_DIR / "cnn_aug.pt"
    if resnet_path.exists():
        model = build_resnet18(pretrained=False)          # our own fine-tuned weights are loaded below
        model.load_state_dict(torch.load(resnet_path, map_location="cpu"))
        name, size, target_layer = "ResNet18 (fine-tuned)", IMG_SIZE_RESNET, model.layer4[-1]
    elif cnn_path.exists():
        model = LeafCNN()
        model.load_state_dict(torch.load(cnn_path, map_location="cpu"))
        name, size, target_layer = "LeafCNN (with augmentation)", IMG_SIZE_CNN, model.block4[2]
    else:
        raise FileNotFoundError("No trained model found in models/. Run notebook 04 or 04b first.")
    model.to(DEVICE).eval()
    return model, name, size, target_layer


MODEL, MODEL_NAME, IMG_SIZE, TARGET_LAYER = load_best_model()
PREPROCESS = get_transforms(IMG_SIZE, augment=False)
CAM = GradCAM(model=MODEL, target_layers=[TARGET_LAYER])
print(f"Loaded {MODEL_NAME} on {DEVICE} (input {IMG_SIZE}x{IMG_SIZE})")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(image: Image.Image | None) -> tuple[dict[str, float], np.ndarray | None, str]:
    """Classify one leaf image.

    Args:
        image: The uploaded or captured image (PIL), or None if the input was cleared.

    Returns:
        ``(class probabilities for gr.Label, Grad-CAM overlay image, Markdown text)``
    """
    if image is None:
        return {}, None, "Upload a photo of a tomato leaf, or use the webcam."

    # Same preprocessing as for training: square crop (phone photos are not square), resize, normalise
    image = center_square_crop(ImageOps.exif_transpose(image).convert("RGB"))
    tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(MODEL(tensor), dim=1)[0].cpu().numpy()
    top = int(probs.argmax())
    label_output = {DISEASE_INFO[c]["name"]: float(p) for c, p in zip(CLASS_NAMES, probs)}

    # Grad-CAM for the top prediction (needs gradients, so no torch.no_grad here)
    heatmap = CAM(input_tensor=tensor, targets=[ClassifierOutputTarget(top)])[0]
    display_image = np.asarray(image.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255
    overlay = show_cam_on_image(display_image, heatmap, use_rgb=True, image_weight=0.55)

    info = DISEASE_INFO[CLASS_NAMES[top]]
    text = ""
    if probs[top] < LOW_CONFIDENCE_THRESHOLD:
        text += ("### ⚠️ Low confidence — the image may not be a tomato leaf or may differ from the training data.\n\n"
                 "Try a sharp photo of a single leaf filling most of the picture, on a plain light background.\n\n")
    text += (f"### {info['name']} ({probs[top]:.0%})\n\n"
             f"**What it is:** {info['description']}\n\n"
             f"**Suggested action:** {info['action']}\n\n"
             f"{DISCLAIMER}")
    return label_output, overlay, text


# ---------------------------------------------------------------------------
# Example images: one test image per class (the model never saw them during training)
# ---------------------------------------------------------------------------
def example_paths() -> list[list[str]]:
    """Return one test-set image path per class, for gr.Examples."""
    test_df = get_split("test")
    paths = []
    for class_name in CLASS_NAMES:
        row = test_df[test_df["label_name"] == class_name].iloc[0]
        path = PROJECT_ROOT / row["path"]
        if path.exists():
            paths.append([str(path)])
    return paths


# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------
DESCRIPTION = f"""
Upload a photo of a **single tomato leaf** (or take one with your webcam). The model predicts which of
**9 diseases (or healthy)** it shows, and a **Grad-CAM heatmap** highlights the parts of the image it used
(red = most important).

Model: **{MODEL_NAME}**, 99% accuracy on the PlantVillage test set. It works best on photos similar to the training
data: one leaf, centred, on a plain background. On real field photos it is much less reliable (see notebook 05c).
"""

with gr.Blocks(title="Tomato Leaf Disease Detector") as demo:
    gr.Markdown("# 🍅 Tomato Leaf Disease Detector")
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", sources=["upload", "webcam", "clipboard"], label="Tomato leaf photo",
                                   height=360)
            with gr.Row():
                clear_button = gr.ClearButton(value="Clear")
                submit_button = gr.Button("Classify", variant="primary")
        with gr.Column(scale=1):
            label_output = gr.Label(num_top_classes=3, label="Top-3 predictions")
            cam_output = gr.Image(label="Grad-CAM: where the model looked", height=300)
    info_output = gr.Markdown()

    # Clicking an example puts it into the input AND runs the prediction (no caching, so nothing is precomputed)
    gr.Examples(examples=example_paths(), inputs=image_input, outputs=[label_output, cam_output, info_output],
                fn=predict, run_on_click=True, cache_examples=False,
                label="Examples from the test set (one per class)", examples_per_page=10)

    submit_button.click(predict, inputs=image_input, outputs=[label_output, cam_output, info_output])
    image_input.upload(predict, inputs=image_input, outputs=[label_output, cam_output, info_output])
    clear_button.add([image_input, label_output, cam_output, info_output])
    gr.Markdown("<small>University term project: comparing classical machine learning and deep learning for "
                "plant leaf disease detection.</small>")


def main() -> None:
    """Launch the Gradio web interface on http://127.0.0.1:7860."""
    demo.launch(theme=gr.themes.Soft(primary_hue="green", secondary_hue="lime"))


if __name__ == "__main__":
    main()
