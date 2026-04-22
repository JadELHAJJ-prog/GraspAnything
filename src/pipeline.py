"""
pipeline.py

Full GraspAnything pipeline: text prompt to grasp command.
Chains detect -> segment -> depth -> pointcloud -> grasp.
Manages GPU memory between stages.
"""

from __future__ import annotations
import json
import pathlib
import time
import torch
import numpy as np
import cv2

import sys, os
sys.path.insert(0, os.getcwd())
from src.detect import load_detector, detect, best_detection, draw_detections
from src.segment import load_sam, segment_from_box, draw_mask
from src.depth import load_depth_model, estimate_depth, depth_at_mask, draw_depth_overlay
from src.pointcloud import mask_to_pointcloud, filter_cloud, estimate_normal, save_pointcloud
from src.grasp import compute_grasp_point, print_grasp


def run(
    image_path: str,
    prompt: str,
    output_dir: str = "demo/outputs",
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict | None:
    """
    Run the full pipeline on a single image.

    Args:
        image_path:     path to input image
        prompt:         text prompt, period-separated for multiple objects
                        example: "apple . can . packet"
        output_dir:     directory to save output files
        box_threshold:  detection confidence threshold
        text_threshold: text match threshold
        save_outputs:   whether to save annotated images, pcd, and json
        verbose:        whether to print progress

    Returns:
        dict with all pipeline results, or None if nothing detected.
        Keys:
            label, detection_score, mask_score,
            depth_m, centroid, normal,
            grasp_position, approach_vector,
            pregrasp_position, quaternion,
            timing (dict of per-stage seconds)
    """
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timing = {}

    # stage 1: detection
    if verbose:
        print("Stage 1/5: Detection...")
    t = time.time()
    detector = load_detector()
    det      = detect(detector, image_path, prompt, box_threshold, text_threshold)
    top      = best_detection(det)
    timing["detect"] = round(time.time() - t, 2)

    if top is None:
        print(f"Nothing detected for prompt: '{prompt}'")
        del detector
        torch.cuda.empty_cache()
        return None

    if verbose:
        print(f"  {top['label']}  score={top['score']:.3f}  box={top['box']}")

    if save_outputs:
        draw_detections(det, save_path=f"{output_dir}/pipeline_detection.jpg")

    del detector
    torch.cuda.empty_cache()

    # stage 2: segmentation
    if verbose:
        print("Stage 2/5: Segmentation...")
    t = time.time()
    predictor = load_sam()
    seg       = segment_from_box(predictor, det["image_rgb"], top["box"])
    timing["segment"] = round(time.time() - t, 2)

    if verbose:
        print(f"  mask score={seg['score']:.3f}  coverage={seg['mask'].mean()*100:.1f}%")

    if save_outputs:
        draw_mask(
            det["image_rgb"], seg["mask"], box=top["box"],
            save_path=f"{output_dir}/pipeline_mask.jpg",
        )

    del predictor
    torch.cuda.empty_cache()

    # stage 3: depth
    if verbose:
        print("Stage 3/5: Depth estimation...")
    t = time.time()
    depth_model = load_depth_model()
    depth_map   = estimate_depth(depth_model, det["image_rgb"])
    stats       = depth_at_mask(
        depth_map, seg["mask"], label=top["label"], box=top["box"]
    )
    timing["depth"] = round(time.time() - t, 2)

    if verbose:
        print(f"  metric depth={stats['metric_estimate']:.3f}m")

    if save_outputs:
        draw_depth_overlay(
            det["image_rgb"], depth_map, mask=seg["mask"],
            save_path=f"{output_dir}/pipeline_depth.jpg",
        )

    del depth_model
    torch.cuda.empty_cache()

    # stage 4: point cloud
    if verbose:
        print("Stage 4/5: Point cloud...")
    t = time.time()
    pcd    = mask_to_pointcloud(
        depth_map, seg["mask"], det["image_rgb"],
        scale_factor=stats["scale_factor"],
    )
    pcd    = filter_cloud(pcd)
    result = estimate_normal(pcd)
    timing["pointcloud"] = round(time.time() - t, 2)

    if verbose:
        print(f"  {len(pcd.points)} points")
        print(f"  centroid={result['centroid']}")
        print(f"  normal={result['normal']}")

    if save_outputs:
        save_pointcloud(pcd, f"{output_dir}/pipeline_{top['label']}.pcd")

    # stage 5: grasp
    if verbose:
        print("Stage 5/5: Grasp computation...")
    t = time.time()
    grasp = compute_grasp_point(result["centroid"], result["normal"])
    timing["grasp"] = round(time.time() - t, 2)
    timing["total"] = round(time.time() - t0, 2)

    if verbose:
        print()
        print_grasp(grasp, label=top["label"])
        print(f"\nTiming: {timing}")

    # assemble result
    output = {
        "label":             top["label"],
        "detection_score":   top["score"],
        "mask_score":        seg["score"],
        "depth_m":           stats["metric_estimate"],
        "centroid":          result["centroid"].tolist(),
        "normal":            result["normal"].tolist(),
        "grasp_position":    grasp["grasp_position"].tolist(),
        "approach_vector":   grasp["approach_vector"].tolist(),
        "pregrasp_position": grasp["pregrasp_position"].tolist(),
        "quaternion":        grasp["quaternion"].tolist(),
        "timing":            timing,
    }

    if save_outputs:
        out_path = f"{output_dir}/pipeline_{top['label']}_result.json"
        pathlib.Path(out_path).write_text(json.dumps(output, indent=2))
        if verbose:
            print(f"\nSaved: {out_path}")

    return output


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.getcwd())

    image_path = sys.argv[1] if len(sys.argv) > 1 else "demo/images/apple.jpg"
    prompt     = sys.argv[2] if len(sys.argv) > 2 else "apple"

    result = run(image_path, prompt)

    if result:
        print("\n--- Final Result ---")
        print(json.dumps(result, indent=2))
