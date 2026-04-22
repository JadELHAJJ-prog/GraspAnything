"""
pointcloud.py

Back-projects masked depth pixels into a 3D point cloud.
Applies voxel downsampling, outlier removal, and surface normal estimation.
"""

from __future__ import annotations
import numpy as np
import open3d as o3d
import cv2


def mask_to_pointcloud(
    depth_map: np.ndarray,
    mask: np.ndarray,
    image_rgb: np.ndarray,
    scale_factor: float,
    fx: float | None = None,
    fy: float | None = None,
) -> o3d.geometry.PointCloud:
    """
    Back-project masked pixels into 3D using the pinhole camera model.

    Args:
        depth_map:    (H, W) float32 normalised relative depth [0, 1]
        mask:         (H, W) bool, True = object pixels
        image_rgb:    (H, W, 3) uint8 RGB, used for point colours
        scale_factor: from depth_at_mask(), converts relative to metric depth
        fx, fy:       focal lengths in pixels; estimated from image size if None

    Returns:
        open3d PointCloud with positions and colours
    """
    H, W = depth_map.shape

    # estimate camera intrinsics if not provided
    if fx is None:
        fx = max(H, W) * 0.7
    if fy is None:
        fy = fx
    cx = W / 2.0
    cy = H / 2.0

    # get pixel coordinates of masked pixels
    ys, xs = np.where(mask)

    # compute metric depth at each masked pixel
    z = depth_map[ys, xs] * scale_factor  # shape (N,)

    # back-project to 3D
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy

    points = np.stack([x, y, z], axis=1)  # (N, 3)

    # get colours for each point
    colors = image_rgb[ys, xs] / 255.0   # (N, 3) float in [0, 1]

    # remove points with zero or near-zero depth
    valid = z > 0.001
    points = points[valid]
    colors = colors[valid]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def filter_cloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.003,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """
    Downsample and remove outliers from a point cloud.

    Args:
        pcd:          input point cloud
        voxel_size:   voxel grid size in metres for downsampling
        nb_neighbors: neighbours to consider for outlier detection
        std_ratio:    points beyond this many std devs are removed

    Returns:
        cleaned point cloud
    """
    # voxel downsample
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    # statistical outlier removal
    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )

    return pcd


def estimate_normal(
    pcd: o3d.geometry.PointCloud,
    radius: float = 0.05,
    max_nn: int = 30,
) -> dict:
    """
    Estimate surface normals and compute centroid.

    Args:
        pcd:    input point cloud
        radius: search radius for normal estimation
        max_nn: max neighbours to use per point

    Returns:
        dict with keys:
            centroid      (3,) array, mean position
            normal        (3,) unit vector, dominant surface normal
            pcd           point cloud with normals attached
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, max_nn=max_nn
        )
    )

    # orient normals toward the camera (origin)
    pcd.orient_normals_towards_camera_location(
        camera_location=np.array([0.0, 0.0, 0.0])
    )

    points  = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    centroid = points.mean(axis=0)

    # dominant normal: mean of all normals, then normalise
    mean_normal = normals.mean(axis=0)
    norm = np.linalg.norm(mean_normal)
    if norm > 1e-6:
        mean_normal = mean_normal / norm

    return {
        "centroid": centroid,
        "normal":   mean_normal,
        "pcd":      pcd,
    }


def save_pointcloud(pcd: o3d.geometry.PointCloud, path: str):
    """Save point cloud to .pcd file."""
    o3d.io.write_point_cloud(path, pcd)
    n = len(pcd.points)
    print(f"Saved: {path}  ({n} points)")


def render_pointcloud_image(
    pcd: o3d.geometry.PointCloud,
    centroid: np.ndarray,
    normal: np.ndarray,
    save_path: str | None = None,
) -> np.ndarray:
    """
    Render the point cloud to an image using Open3D offscreen rendering.
    Draws centroid and normal direction.
    Returns BGR numpy array.
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=800, height=600)
    vis.add_geometry(pcd)

    # add a small sphere at the centroid
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
    sphere.translate(centroid)
    sphere.paint_uniform_color([1.0, 0.0, 0.0])
    vis.add_geometry(sphere)

    # add a line segment showing the normal direction
    tip = centroid + normal * 0.05
    points_line = [centroid.tolist(), tip.tolist()]
    lines       = [[0, 1]]
    line_set    = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points_line)
    line_set.lines  = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([[0.0, 1.0, 0.0]])
    vis.add_geometry(line_set)

    vis.poll_events()
    vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    vis.destroy_window()

    img_bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    if save_path:
        cv2.imwrite(save_path, img_bgr)
        print(f"Saved: {save_path}")

    return img_bgr


if __name__ == "__main__":
    import sys
    import os
    import torch
    sys.path.insert(0, os.getcwd())
    from src.detect import load_detector, detect, best_detection
    from src.segment import load_sam, segment_from_box
    from src.depth import load_depth_model, estimate_depth, depth_at_mask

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
    print(f"Mask: score={seg['score']:.3f}  coverage={seg['mask'].mean()*100:.1f}%")
    del predictor
    torch.cuda.empty_cache()

    # depth
    depth_model = load_depth_model()
    depth_map   = estimate_depth(depth_model, det["image_rgb"])
    stats       = depth_at_mask(depth_map, seg["mask"], label=top["label"], box=top["box"])
    print(f"Depth: {stats['metric_estimate']:.3f} m")
    del depth_model
    torch.cuda.empty_cache()

    # point cloud
    pcd = mask_to_pointcloud(
        depth_map, seg["mask"], det["image_rgb"],
        scale_factor=stats["scale_factor"],
    )
    print(f"Raw cloud: {len(pcd.points)} points")

    pcd = filter_cloud(pcd)
    print(f"Filtered cloud: {len(pcd.points)} points")

    result = estimate_normal(pcd)
    print(f"\nCentroid: {result['centroid']}")
    print(f"Normal:   {result['normal']}")

    save_pointcloud(pcd, f"demo/outputs/day04_{top['label']}.pcd")

    render_pointcloud_image(
        result["pcd"], result["centroid"], result["normal"],
        save_path="demo/outputs/day04_render.jpg",
    )
