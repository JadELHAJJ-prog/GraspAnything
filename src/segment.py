"""
segment.py

SAM 2 promptable segmentation.
Takes an image and a bounding box from detect.py.
Returns a pixel-precise binary mask.
"""

from __future__ import annotations
import torch
import numpy as np
import cv2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAM2_CHECKPOINT = "weights/sam2/sam2.1_hiera_large.pt"
SAM2_CONFIG     = "configs/sam2.1/sam2.1_hiera_l"


def load_sam():
    """Load SAM 2 model. Call once at startup."""
    predictor = SAM2ImagePredictor(
        build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
    )
    print(f"SAM 2 loaded on {DEVICE}")
    return predictor


def segment_from_box(
    predictor,
    image_rgb: np.ndarray,
    box: list[int],
) -> dict:
    """
    Segment the object inside box.

    Args:
        predictor:   loaded SAM 2 predictor
        image_rgb:   numpy array (H, W, 3) uint8 RGB
        box:         [x1, y1, x2, y2] in pixels

    Returns:
        dict with keys:
            mask        binary numpy array (H, W) bool, True = object
            score       float, SAM 2 quality score for this mask
            box         the input box, passed through
    """
    with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        predictor.set_image(image_rgb)
        box_array = np.array(box, dtype=np.float32)
        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box_array[None],
            multimask_output=True,
        )

    # masks shape: (num_masks, H, W)
    # take the highest-scoring mask
    best = int(np.argmax(scores))
    mask = masks[best].astype(bool)

    return {
        "mask":  mask,
        "score": float(scores[best]),
        "box":   box,
    }


def draw_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    box: list[int] | None = None,
    color: tuple = (0, 200, 100),
    alpha: float = 0.45,
    save_path: str | None = None,
) -> np.ndarray:
    """
    Overlay mask on image as a semi-transparent color fill.
    Optionally draws the source bounding box.
    Returns annotated BGR image.
    """
    img_bgr = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    overlay = img_bgr.copy()

    overlay[mask] = color[::-1]  # RGB to BGR
    cv2.addWeighted(overlay, alpha, img_bgr, 1 - alpha, 0, img_bgr)

    # draw mask contour
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(img_bgr, contours, -1, color[::-1], 2)

    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (255, 255, 255), 1)

    if save_path:
        cv2.imwrite(save_path, img_bgr)
        print(f"Saved: {save_path}")

    return img_bgr


if __name__ == "__main__":
    import sys
    import matplotlib.pyplot as plt
    import sys, os; sys.path.insert(0, os.getcwd())
    from src.detect import load_detector, detect, best_detection

    image_path = sys.argv[1] if len(sys.argv) > 1 else "demo/images/apple.jpg"
    prompt     = sys.argv[2] if len(sys.argv) > 2 else "apple"

    # run detection first to get the box
    detector = load_detector()
    det      = detect(detector, image_path, prompt)
    top      = best_detection(det)

    if top is None:
        print("Nothing detected.")
        sys.exit(1)

    print(f"Detection: {top['label']}  score={top['score']:.3f}  box={top['box']}")

    # free detector memory before loading SAM 2
    del detector
    torch.cuda.empty_cache()

    # run segmentation
    predictor = load_sam()
    result    = segment_from_box(predictor, det["image_rgb"], top["box"])

    print(f"Mask score:  {result['score']:.3f}")
    print(f"Mask pixels: {result['mask'].sum()} / {result['mask'].size}")
    print(f"Coverage:    {result['mask'].mean()*100:.1f}%")

    annotated = draw_mask(
        det["image_rgb"],
        result["mask"],
        box=top["box"],
        save_path="demo/outputs/day02_mask.jpg",
    )

    plt.figure(figsize=(10, 7))
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"{top['label']}  det={top['score']:.2f}  seg={result['score']:.2f}")
    plt.tight_layout()
    plt.savefig("demo/outputs/day02_plot.jpg", dpi=120)
    print("Saved: demo/outputs/day02_plot.jpg")
