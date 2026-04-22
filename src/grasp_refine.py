"""
grasp_refine.py

Antipodal grasp point selection and stability scoring.
Extends the centroid-based grasp from grasp.py with multiple candidates.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.getcwd())

import numpy as np
import open3d as o3d


def sample_antipodal_grasps(
    pcd: o3d.geometry.PointCloud,
    centroid: np.ndarray,
    n_candidates: int = 20,
    gripper_width: float = 0.08,
) -> list[dict]:
    """
    Sample antipodal grasp candidates from the point cloud.

    For each candidate:
    - Pick a random surface point as contact 1
    - Project through centroid to find contact 2 on the opposite side
    - Score by stability

    Args:
        pcd:           point cloud with normals
        centroid:      (3,) object centroid
        n_candidates:  number of candidates to generate
        gripper_width: maximum gripper opening in metres

    Returns:
        list of candidate dicts, each with:
            contact1, contact2, midpoint, approach, width, score
    """
    points  = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    n       = len(points)

    if n < 10:
        return []

    # build KD-tree for fast nearest-neighbour lookup
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    candidates = []
    attempts   = 0
    max_attempts = n_candidates * 30

    while len(candidates) < n_candidates and attempts < max_attempts:
        attempts += 1

        # pick a random surface point as contact 1
        idx1 = np.random.randint(n)
        c1   = points[idx1]
        n1   = normals[idx1]

        # use the normal direction to find contact 2
        # search for a point in the -normal direction from c1
        search_dist = gripper_width
        c2_est = c1 - n1 * search_dist

        _, idx2_list, _ = kdtree.search_knn_vector_3d(c2_est, 1)
        idx2 = idx2_list[0]
        if idx2 == idx1:
            continue
        c2 = points[idx2]
        n2 = normals[idx2]

        # check gripper width constraint
        width = np.linalg.norm(c2 - c1)
        if width > gripper_width or width < 0.002:
            continue

        # loose antipodal check
        grasp_axis = (c2 - c1) / (width + 1e-9)
        dot1 = abs(np.dot(n1, grasp_axis))
        dot2 = abs(np.dot(n2, grasp_axis))
        if dot1 < 0.05 or dot2 < 0.05:
            continue

        # approach direction: perpendicular to grasp axis, toward camera
        up      = np.array([0.0, -1.0, 0.0])
        approach = np.cross(grasp_axis, up)
        approach_norm = np.linalg.norm(approach)
        if approach_norm < 1e-6:
            approach = np.array([0.0, 0.0, 1.0])
        else:
            approach = approach / approach_norm
        if approach[2] < 0:
            approach = -approach

        midpoint = (c1 + c2) / 2

        # stability score
        score = score_grasp(pcd, c1, c2, n1, n2, kdtree)

        candidates.append({
            "contact1":  c1,
            "contact2":  c2,
            "midpoint":  midpoint,
            "approach":  approach,
            "width":     width,
            "score":     score,
            "normal1":   n1,
            "normal2":   n2,
        })

    return candidates


def score_grasp(
    pcd: o3d.geometry.PointCloud,
    c1: np.ndarray,
    c2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    kdtree: o3d.geometry.KDTreeFlann,
    radius: float = 0.01,
) -> float:
    """
    Score a grasp candidate by surface flatness at both contact points.
    Higher is better. Range approximately 0 to 1.
    """
    points = np.asarray(pcd.points)

    def flatness(center):
        _, idxs, _ = kdtree.search_radius_vector_3d(center, radius)
        if len(idxs) < 4:
            return 0.0
        neighborhood = points[list(idxs)]
        centered     = neighborhood - neighborhood.mean(axis=0)
        cov          = centered.T @ centered
        eigenvalues  = np.linalg.eigvalsh(cov)
        eigenvalues  = np.sort(eigenvalues)
        # flatness: small smallest eigenvalue relative to others = flat
        if eigenvalues[2] < 1e-12:
            return 0.0
        return 1.0 - (eigenvalues[0] / eigenvalues[2])

    f1 = flatness(c1)
    f2 = flatness(c2)

    # antipodal quality: how well normals oppose each other
    grasp_axis     = (c2 - c1) / np.linalg.norm(c2 - c1)
    antipodal_qual = (np.dot(n1, -grasp_axis) + np.dot(n2, grasp_axis)) / 2

    return 0.5 * (f1 + f2) + 0.5 * antipodal_qual


def best_antipodal_grasp(candidates: list[dict]) -> dict | None:
    """Return the highest-scoring candidate."""
    if not candidates:
        return None
    return max(candidates, key=lambda c: c["score"])


def depth_consistency_check(
    depth_map: np.ndarray,
    mask: np.ndarray,
    threshold: float = 0.15,
) -> bool:
    """
    Check if depth within the mask is consistent.
    High variance suggests noisy depth (e.g. transparent packet).
    Returns True if depth is consistent, False if noisy.
    """
    masked_depth = depth_map[mask]
    if len(masked_depth) == 0:
        return False
    variance = float(np.std(masked_depth))
    return variance < threshold


def print_antipodal_grasp(grasp: dict, label: str = ""):
    """Print antipodal grasp parameters."""
    prefix = f"[{label}] " if label else ""
    c1 = grasp["contact1"]
    c2 = grasp["contact2"]
    m  = grasp["midpoint"]
    a  = grasp["approach"]
    print(f"{prefix}Contact 1:   [{c1[0]:.4f}, {c1[1]:.4f}, {c1[2]:.4f}]")
    print(f"{prefix}Contact 2:   [{c2[0]:.4f}, {c2[1]:.4f}, {c2[2]:.4f}]")
    print(f"{prefix}Midpoint:    [{m[0]:.4f}, {m[1]:.4f}, {m[2]:.4f}]")
    print(f"{prefix}Approach:    [{a[0]:.4f}, {a[1]:.4f}, {a[2]:.4f}]")
    print(f"{prefix}Width:       {grasp['width']*1000:.1f} mm")
    print(f"{prefix}Score:       {grasp['score']:.3f}")


if __name__ == "__main__":
    import torch
    from src.detect import load_detector, detect, best_detection
    from src.segment import load_sam, segment_from_box
    from src.depth import load_depth_model, estimate_depth, depth_at_mask
    from src.pointcloud import mask_to_pointcloud, filter_cloud, estimate_normal

    image_path = sys.argv[1] if len(sys.argv) > 1 else "demo/images/apple.jpg"
    prompt     = sys.argv[2] if len(sys.argv) > 2 else "apple"

    detector = load_detector()
    det      = detect(detector, image_path, prompt)
    top      = best_detection(det)
    if top is None:
        print("Nothing detected.")
        sys.exit(1)
    print(f"Detection: {top['label']}  score={top['score']:.3f}")
    del detector
    torch.cuda.empty_cache()

    predictor = load_sam()
    seg       = segment_from_box(predictor, det["image_rgb"], top["box"])
    del predictor
    torch.cuda.empty_cache()

    depth_model = load_depth_model()
    depth_map   = estimate_depth(depth_model, det["image_rgb"])
    stats       = depth_at_mask(depth_map, seg["mask"], label=top["label"], box=top["box"])
    del depth_model
    torch.cuda.empty_cache()

    consistent = depth_consistency_check(depth_map, seg["mask"])
    print(f"Depth consistent: {consistent}")

    pcd    = mask_to_pointcloud(
        depth_map, seg["mask"], det["image_rgb"],
        scale_factor=stats["scale_factor"],
    )
    pcd    = filter_cloud(pcd, voxel_size=0.001)
    result = estimate_normal(pcd)

    print(f"Point cloud: {len(pcd.points)} points")
    print(f"Sampling antipodal grasps...")

    candidates = sample_antipodal_grasps(
        result["pcd"], result["centroid"], n_candidates=20
    )
    print(f"Valid candidates: {len(candidates)}")

    best = best_antipodal_grasp(candidates)
    if best:
        print()
        print_antipodal_grasp(best, label=top["label"])
    else:
        print("No valid antipodal grasps found — falling back to centroid grasp")
