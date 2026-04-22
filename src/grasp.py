"""
grasp.py

Computes grasp point and approach direction from 3D centroid and surface normal.
Outputs position, approach vector, and orientation quaternion.
"""

from __future__ import annotations
import numpy as np


STANDOFF_DISTANCE = 0.10  # metres: pre-grasp position offset from surface


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation matrix to a quaternion [qx, qy, qz, qw].
    Uses Shepperd's method for numerical stability.
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return np.array([x, y, z, w])


def compute_grasp_point(
    centroid: np.ndarray,
    normal: np.ndarray,
    standoff: float = STANDOFF_DISTANCE,
) -> dict:
    """
    Compute grasp position, approach vector, and gripper orientation.

    Args:
        centroid:  (3,) array, object centroid in camera frame metres
        normal:    (3,) unit vector, surface normal pointing toward camera
        standoff:  pre-grasp offset distance in metres

    Returns:
        dict with keys:
            grasp_position    (3,) contact point (= centroid)
            approach_vector   (3,) unit vector, direction robot moves to contact
            pregrasp_position (3,) position standoff metres before contact
            quaternion        (4,) [qx, qy, qz, qw] gripper orientation
            rotation_matrix   (3, 3) gripper orientation as rotation matrix
    """
    # approach is opposite to the surface normal
    approach = -normal
    approach = approach / np.linalg.norm(approach)

    # build gripper coordinate frame
    # z-axis: approach direction
    z_axis = approach

    # choose a stable up vector not parallel to z
    up = np.array([0.0, -1.0, 0.0])
    if abs(np.dot(z_axis, up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])

    # x-axis: perpendicular to z and up
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)

    # y-axis: completes the right-handed frame
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    # rotation matrix: columns are the gripper axes
    R = np.column_stack([x_axis, y_axis, z_axis])

    quaternion = rotation_matrix_to_quaternion(R)

    pregrasp = centroid - approach * standoff

    return {
        "grasp_position":    centroid.copy(),
        "approach_vector":   approach,
        "pregrasp_position": pregrasp,
        "quaternion":        quaternion,
        "rotation_matrix":   R,
    }


def select_best_grasp(grasps: list[dict]) -> dict:
    """
    From a list of grasp candidates, select the one with approach vector
    closest to straight-down (most vertical approach).
    Straight down in camera frame is approximately [0, 1, 0].
    """
    down = np.array([0.0, 1.0, 0.0])
    scores = [np.dot(g["approach_vector"], down) for g in grasps]
    best = int(np.argmax(scores))
    return grasps[best]


def print_grasp(grasp: dict, label: str = ""):
    """Print grasp parameters in a readable format."""
    prefix = f"[{label}] " if label else ""
    p  = grasp["grasp_position"]
    a  = grasp["approach_vector"]
    pg = grasp["pregrasp_position"]
    q  = grasp["quaternion"]
    print(f"{prefix}Grasp position:    [{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}] m")
    print(f"{prefix}Approach vector:   [{a[0]:.4f}, {a[1]:.4f}, {a[2]:.4f}]")
    print(f"{prefix}Pre-grasp pos:     [{pg[0]:.4f}, {pg[1]:.4f}, {pg[2]:.4f}] m")
    print(f"{prefix}Quaternion:        [{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f}]")


if __name__ == "__main__":
    import sys
    import os
    import torch
    sys.path.insert(0, os.getcwd())
    from src.detect import load_detector, detect, best_detection
    from src.segment import load_sam, segment_from_box
    from src.depth import load_depth_model, estimate_depth, depth_at_mask
    from src.pointcloud import mask_to_pointcloud, filter_cloud, estimate_normal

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
    del predictor
    torch.cuda.empty_cache()

    # depth
    depth_model = load_depth_model()
    depth_map   = estimate_depth(depth_model, det["image_rgb"])
    stats       = depth_at_mask(depth_map, seg["mask"], label=top["label"], box=top["box"])
    del depth_model
    torch.cuda.empty_cache()

    # point cloud
    pcd    = mask_to_pointcloud(
        depth_map, seg["mask"], det["image_rgb"],
        scale_factor=stats["scale_factor"],
    )
    pcd    = filter_cloud(pcd)
    result = estimate_normal(pcd)

    # grasp
    grasp = compute_grasp_point(result["centroid"], result["normal"])
    print()
    print_grasp(grasp, label=top["label"])

    import json, pathlib
    out = {
        "label":           top["label"],
        "detection_score": top["score"],
        "mask_score":      seg["score"],
        "depth_m":         stats["metric_estimate"],
        "grasp_position":  grasp["grasp_position"].tolist(),
        "approach_vector": grasp["approach_vector"].tolist(),
        "pregrasp_position": grasp["pregrasp_position"].tolist(),
        "quaternion":      grasp["quaternion"].tolist(),
    }
    out_path = f"demo/outputs/day05_{top['label']}_grasp.json"
    pathlib.Path(out_path).write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")
