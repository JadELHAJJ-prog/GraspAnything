"""
video_pipeline.py

Processes a video file through the GraspAnything pipeline.
Uses SAM 2 video propagation to track the object across frames.
Runs depth and grasp estimation every N frames.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.getcwd())

import cv2
import torch
import numpy as np
import pathlib
import time

from src.detect import load_detector, detect, best_detection
from src.depth import load_depth_model, estimate_depth, depth_at_mask
from src.pointcloud import mask_to_pointcloud, filter_cloud, estimate_normal
from src.grasp import compute_grasp_point

from sam2.build_sam import build_sam2_video_predictor


DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
SAM2_CHECKPOINT = "weights/sam2/sam2.1_hiera_large.pt"
SAM2_CONFIG     = "configs/sam2.1/sam2.1_hiera_l"
GRASP_EVERY_N   = 10  # run depth+grasp every N frames


def extract_frames(video_path: str, work_dir: str) -> list[str]:
    """Extract video frames to a directory as JPEG files."""
    pathlib.Path(work_dir).mkdir(parents=True, exist_ok=True)
    cap    = cv2.VideoCapture(video_path)
    paths  = []
    idx    = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        p = f"{work_dir}/{idx:06d}.jpg"
        cv2.imwrite(p, frame)
        paths.append(p)
        idx += 1
    cap.release()
    print(f"Extracted {len(paths)} frames to {work_dir}")
    return paths


def draw_frame_annotation(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    grasp_info: dict | None,
    frame_idx: int,
    fps: float,
) -> np.ndarray:
    """Draw mask overlay and grasp info onto a frame."""
    out = frame_bgr.copy()

    # green mask overlay
    overlay = out.copy()
    overlay[mask] = (0, 200, 100)
    cv2.addWeighted(overlay, 0.4, out, 0.6, 0, out)

    # mask contour
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, (0, 200, 100), 2)

    # frame counter
    cv2.putText(out, f"Frame {frame_idx}  {frame_idx/fps:.1f}s",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    # grasp info overlay
    if grasp_info is not None:
        p  = grasp_info["grasp_position"]
        q  = grasp_info["quaternion"]
        d  = grasp_info["depth_m"]
        lines = [
            f"Depth:  {d:.3f} m",
            f"Pos:    [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]",
            f"Quat:   [{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f}]",
        ]
        y = 80
        for line in lines:
            cv2.putText(out, line, (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            y += 30

    return out


def run_video(
    video_path: str,
    prompt: str,
    output_path: str = "demo/outputs/output_video.mp4",
    work_dir: str = "demo/outputs/frames",
):
    t_start = time.time()

    # read video metadata
    cap  = cv2.VideoCapture(video_path)
    fps  = cap.get(cv2.CAP_PROP_FPS)
    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"Video: {W}x{H} @ {fps:.1f}fps")

    # extract frames
    frame_paths = extract_frames(video_path, work_dir)
    n_frames    = len(frame_paths)

    # stage 1: detect on first frame
    print("\nStage 1: Detection on frame 0...")
    detector    = load_detector()
    first_rgb   = cv2.cvtColor(cv2.imread(frame_paths[0]), cv2.COLOR_BGR2RGB)
    det         = detect(detector, frame_paths[0], prompt)
    top         = best_detection(det)
    if top is None:
        print(f"Nothing detected for prompt: '{prompt}'")
        return
    print(f"  {top['label']}  score={top['score']:.3f}  box={top['box']}")
    del detector
    torch.cuda.empty_cache()

    # stage 2: SAM 2 video propagation
    print("\nStage 2: SAM 2 video propagation...")
    video_predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)

    with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        state = video_predictor.init_state(video_path=work_dir)
        video_predictor.reset_state(state)

        # add box prompt on frame 0
        box = np.array(top["box"], dtype=np.float32)
        _, _, mask_logits = video_predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            box=box,
        )

        # propagate through all frames
        masks = {}
        for frame_idx, obj_ids, mask_logits in video_predictor.propagate_in_video(state):
            mask = (mask_logits[0, 0] > 0.0).cpu().numpy()
            masks[frame_idx] = mask

    print(f"  Propagated masks for {len(masks)} frames")
    del video_predictor
    torch.cuda.empty_cache()

    # stage 3: depth model (loaded once, used every N frames)
    print("\nStage 3: Depth + grasp every {GRASP_EVERY_N} frames...")
    depth_model = load_depth_model()
    grasp_cache = None  # holds last computed grasp

    # stage 4: write output video
    print("\nStage 4: Writing output video...")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    for i, frame_path in enumerate(frame_paths):
        frame_bgr = cv2.imread(frame_path)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mask      = masks.get(i, np.zeros((H, W), dtype=bool))

        # run depth + grasp every N frames
        if i % GRASP_EVERY_N == 0 and mask.sum() > 100:
            depth_map = estimate_depth(depth_model, frame_rgb)
            stats     = depth_at_mask(
                depth_map, mask, label=top["label"], box=top["box"]
            )
            pcd    = mask_to_pointcloud(
                depth_map, mask, frame_rgb,
                scale_factor=stats["scale_factor"],
            )
            if len(pcd.points) > 10:
                pcd    = filter_cloud(pcd)
                result = estimate_normal(pcd)
                grasp  = compute_grasp_point(result["centroid"], result["normal"])
                grasp_cache = {
                    "grasp_position": grasp["grasp_position"].tolist(),
                    "approach_vector": grasp["approach_vector"].tolist(),
                    "quaternion": grasp["quaternion"].tolist(),
                    "depth_m": stats["metric_estimate"],
                }

        annotated = draw_frame_annotation(frame_bgr, mask, grasp_cache, i, fps)
        writer.write(annotated)

        if i % 30 == 0:
            print(f"  Frame {i}/{n_frames}")

    writer.release()
    del depth_model
    torch.cuda.empty_cache()

    print(f"\nDone. Total time: {time.time()-t_start:.1f}s")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else "demo/images/apple_video.mp4"
    prompt     = sys.argv[2] if len(sys.argv) > 2 else "apple"
    run_video(video_path, prompt)
