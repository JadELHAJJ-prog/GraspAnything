"""
depth.py

Depth Anything V2 monocular depth estimation.
Takes an image and returns a dense relative depth map.
Applies scale correction using known object size to get approximate metric depth.
"""

from __future__ import annotations
import torch
import numpy as np
import cv2
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "depth-anything/Depth-Anything-V2-Base-hf"

# approximate real-world sizes in metres for scale correction
KNOWN_SIZES = {
    "apple":         0.08,   # 8 cm diameter
    "softdrink":     0.12,   # 12 cm tall
    "can":           0.12,
    "packet":        0.20,   # 20 cm longest side
    "default":       0.10,
}


def load_depth_model():
    """Load Depth Anything V2. Call once at startup."""
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model     = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    model     = model.to(DEVICE)
    model.eval()
    print(f"Depth Anything V2 loaded on {DEVICE}")
    return processor, model


def estimate_depth(model_tuple, image_rgb: np.ndarray) -> np.ndarray:
    """
    Run depth estimation on a full image.

    Args:
        model_tuple: (processor, model) from load_depth_model()
        image_rgb:   numpy array (H, W, 3) uint8 RGB

    Returns:
        depth_map:  numpy array (H, W) float32, relative depth
                    higher values = closer to camera
    """
    processor, model = model_tuple
    pil_image = Image.fromarray(image_rgb)
    inputs    = processor(images=pil_image, return_tensors="pt")
    inputs    = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    depth = outputs.predicted_depth.squeeze().cpu().numpy().astype(np.float32)

    # resize to original image size if needed
    if depth.shape != image_rgb.shape[:2]:
        depth = cv2.resize(
            depth, (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

    # normalise to [0, 1]
    d_min, d_max = depth.min(), depth.max()
    if d_max > d_min:
        depth = (depth - d_min) / (d_max - d_min)

    return depth


def depth_at_mask(
    depth_map: np.ndarray,
    mask: np.ndarray,
    label: str = "default",
    box: list[int] | None = None,
) -> dict:
    """
    Extract depth statistics at the masked region and apply scale correction.

    Args:
        depth_map:  (H, W) float32 normalised relative depth
        mask:       (H, W) bool, True = object pixels
        label:      object label for known size lookup
        box:        [x1, y1, x2, y2] used to estimate pixel size

    Returns:
        dict with keys:
            mean_relative    mean depth value in mask (0-1)
            median_relative  median depth value in mask (0-1)
            metric_estimate  approximate depth in metres (scale corrected)
            scale_factor     the scale factor applied
    """
    masked_depth = depth_map[mask]
    mean_rel     = float(masked_depth.mean())
    median_rel   = float(np.median(masked_depth))

    # scale correction using known object size
    real_size   = KNOWN_SIZES.get(label.lower(), KNOWN_SIZES["default"])
    focal_px    = max(depth_map.shape) * 0.7  # estimated focal length scaled to image size

    if box is not None:
        x1, y1, x2, y2 = box
        pixel_size = max(x2 - x1, y2 - y1)
    else:
        pixel_size = int(mask.shape[1] * 0.15)  # fallback: 15% of image width

    pixel_size  = max(pixel_size, 1)
    scale       = (real_size * focal_px) / pixel_size
    metric_est  = median_rel * scale

    return {
        "mean_relative":   mean_rel,
        "median_relative": median_rel,
        "metric_estimate": metric_est,
        "scale_factor":    scale,
    }


def colorize_depth(depth_map: np.ndarray) -> np.ndarray:
    """
    Convert normalised depth map to a colour image for visualisation.
    Returns BGR numpy array.
    """
    depth_uint8 = (depth_map * 255).astype(np.uint8)
    colored     = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    return colored


def draw_depth_overlay(
    image_rgb: np.ndarray,
    depth_map: np.ndarray,
    mask: np.ndarray | None = None,
    save_path: str | None = None,
) -> np.ndarray:
    """
    Side-by-side: original image | depth map colourised.
    If mask provided, highlights the masked region on the depth map.
    Returns BGR numpy array.
    """
    img_bgr    = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    depth_bgr  = colorize_depth(depth_map)

    # resize both to same height for side-by-side
    h = min(img_bgr.shape[0], 800)
    scale = h / img_bgr.shape[0]
    w = int(img_bgr.shape[1] * scale)
    img_bgr   = cv2.resize(img_bgr,   (w, h))
    depth_bgr = cv2.resize(depth_bgr, (w, h))

    if mask is not None:
        mask_small = cv2.resize(mask.astype(np.uint8), (w, h)) > 0
        contours, _ = cv2.findContours(
            mask_small.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(depth_bgr, contours, -1, (0, 255, 0), 2)

    combined = np.hstack([img_bgr, depth_bgr])

    if save_path:
        cv2.imwrite(save_path, combined)
        print(f"Saved: {save_path}")

    return combined


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.getcwd())
    from src.detect import load_detector, detect, best_detection
    from src.segment import load_sam, segment_from_box

    image_path = sys.argv[1] if len(sys.argv) > 1 else "demo/images/apple.jpg"
    prompt     = sys.argv[2] if len(sys.argv) > 2 else "apple"

    # detection
    detector = load_detector()
    det      = detect(detector, image_path, prompt)
    top      = best_detection(det)
    if top is None:
        print("Nothing detected.")
        sys.exit(1)
    print(f"Detection: {top['label']}  score={top['score']:.3f}")
    del detector
    torch.cuda.empty_cache()

    # segmentation
    predictor = load_sam()
    seg       = segment_from_box(predictor, det["image_rgb"], top["box"])
    print(f"Mask score: {seg['score']:.3f}  coverage: {seg['mask'].mean()*100:.1f}%")
    del predictor
    torch.cuda.empty_cache()

    # depth
    pipe      = load_depth_model()
    depth_map = estimate_depth(pipe, det["image_rgb"])
    stats     = depth_at_mask(depth_map, seg["mask"], label=top["label"], box=top["box"])

    print(f"\nDepth results:")
    print(f"  mean relative:    {stats['mean_relative']:.3f}")
    print(f"  median relative:  {stats['median_relative']:.3f}")
    print(f"  metric estimate:  {stats['metric_estimate']:.3f} m")
    print(f"  scale factor:     {stats['scale_factor']:.4f}")

    draw_depth_overlay(
        det["image_rgb"], depth_map, mask=seg["mask"],
        save_path="demo/outputs/day03_depth.jpg"
    )
