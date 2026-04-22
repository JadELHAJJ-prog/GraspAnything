"""
detect.py

Grounded-DINO zero-shot object detection.
Takes an image path and a text prompt.
Returns bounding boxes, confidence scores, and labels.
"""

from __future__ import annotations
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import numpy as np
from PIL import Image
from groundingdino.util.inference import load_model, load_image, predict, annotate
import cv2


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIG_PATH  = "weights/GroundingDINO_SwinT_OGC.py"
WEIGHTS_PATH = "weights/groundingdino_swint_ogc.pth"


def load_detector():
    """Load Grounded-DINO model. Call once at startup."""
    model = load_model(CONFIG_PATH, WEIGHTS_PATH)
    model = model.to(DEVICE)
    model.eval()
    print(f"Grounded-DINO loaded on {DEVICE}")
    return model


def detect(
    model,
    image_path: str,
    prompt: str,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
) -> dict:
    """
    Detect objects matching prompt in image.

    Args:
        model:           loaded Grounded-DINO model
        image_path:      path to input image
        prompt:          text prompt, use period to separate multiple objects
                         example: "apple . can . packet"
        box_threshold:   minimum detection confidence (0 to 1)
        text_threshold:  minimum text match score (0 to 1)

    Returns:
        dict with keys:
            boxes       list of [x1, y1, x2, y2] in pixel coordinates
            scores      list of confidence floats
            labels      list of matched label strings
            image_rgb   original image as numpy array (H, W, 3) uint8 RGB
            image_h     image height in pixels
            image_w     image width in pixels
    """
    image_source, image_tensor = load_image(image_path)

    with torch.no_grad():
        boxes, scores, labels = predict(
            model          = model,
            image          = image_tensor,
            caption        = prompt,
            box_threshold  = box_threshold,
            text_threshold = text_threshold,
            device         = DEVICE,
        )

    image_h, image_w = image_source.shape[:2]

    boxes_pixel = []
    for box in boxes:
        cx, cy, w, h = box.tolist()
        x1 = int((cx - w / 2) * image_w)
        y1 = int((cy - h / 2) * image_h)
        x2 = int((cx + w / 2) * image_w)
        y2 = int((cy + h / 2) * image_h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image_w, x2), min(image_h, y2)
        boxes_pixel.append([x1, y1, x2, y2])

    return {
        "boxes":     boxes_pixel,
        "scores":    scores.tolist(),
        "labels":    labels,
        "image_rgb": image_source,
        "image_h":   image_h,
        "image_w":   image_w,
    }


def draw_detections(result: dict, save_path: str | None = None):
    """
    Draw bounding boxes and labels on the image.
    Saves to save_path if provided.
    Returns annotated image as BGR numpy array.
    """
    img_bgr = cv2.cvtColor(result["image_rgb"].copy(), cv2.COLOR_RGB2BGR)

    colors = [
        (0, 200, 100),
        (0, 120, 255),
        (255, 160, 0),
        (180, 0, 180),
        (0, 200, 200),
    ]

    for i, (box, score, label) in enumerate(
        zip(result["boxes"], result["scores"], result["labels"])
    ):
        x1, y1, x2, y2 = box
        color = colors[i % len(colors)]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        tag = f"{label}  {score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img_bgr, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img_bgr, tag, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if save_path:
        cv2.imwrite(save_path, img_bgr)
        print(f"Saved: {save_path}")

    return img_bgr


def best_detection(result: dict) -> dict | None:
    """
    Return the highest-confidence detection as a flat dict.
    Returns None if nothing was detected.
    """
    if not result["boxes"]:
        return None
    best = int(np.argmax(result["scores"]))
    return {
        "box":   result["boxes"][best],
        "score": result["scores"][best],
        "label": result["labels"][best],
    }


if __name__ == "__main__":
    import sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else "demo/images/apple.jpg"
    prompt     = sys.argv[2] if len(sys.argv) > 2 else "apple . can . packet"

    model  = load_detector()
    result = detect(model, image_path, prompt)

    print(f"\nFound {len(result['boxes'])} object(s):\n")
    for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
        print(f"  {label:<20} score={score:.3f}  box={box}")

    draw_detections(result, save_path="demo/outputs/day01_detections.jpg")

    top = best_detection(result)
    if top:
        print(f"\nBest: {top['label']}  score={top['score']:.3f}  box={top['box']}")
        print("This box feeds into SAM 2 on Day 2.")
