"""
visualise.py

3D visualisation of point clouds with grasp overlays.
Uses Open3D offscreen rendering to produce images for the book and README.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.getcwd())

import numpy as np
import open3d as o3d
import cv2
import pathlib


def make_arrow(
    origin: np.ndarray,
    direction: np.ndarray,
    length: float = 0.04,
    color: list = [0.0, 1.0, 0.0],
) -> o3d.geometry.TriangleMesh:
    """Create an arrow mesh from origin in direction."""
    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.003,
        cone_radius=0.006,
        cylinder_height=length * 0.75,
        cone_height=length * 0.25,
    )
    arrow.paint_uniform_color(color)

    # default arrow points in +Z, rotate to point in direction
    z = np.array([0.0, 0.0, 1.0])
    direction = direction / np.linalg.norm(direction)
    axis = np.cross(z, direction)
    axis_norm = np.linalg.norm(axis)

    if axis_norm > 1e-6:
        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(z, direction), -1, 1))
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
        arrow.rotate(R, center=np.zeros(3))

    arrow.translate(origin)
    return arrow


def render_grasp_scene(
    pcd: o3d.geometry.PointCloud,
    centroid: np.ndarray,
    normal: np.ndarray,
    approach: np.ndarray,
    save_path: str | None = None,
    width: int = 1024,
    height: int = 768,
) -> np.ndarray:
    """
    Render the point cloud with centroid sphere, normal arrow,
    and approach arrow using offscreen rendering.

    Returns BGR numpy array.
    """
    geometries = []

    # point cloud
    geometries.append(pcd)

    # red sphere at centroid
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.004)
    sphere.translate(centroid)
    sphere.paint_uniform_color([1.0, 0.2, 0.2])
    sphere.compute_vertex_normals()
    geometries.append(sphere)

    # green arrow: surface normal direction
    normal_arrow = make_arrow(centroid, normal, length=0.04, color=[0.0, 0.9, 0.2])
    normal_arrow.compute_vertex_normals()
    geometries.append(normal_arrow)

    # blue arrow: approach direction (opposite to normal)
    approach_arrow = make_arrow(centroid, approach, length=0.06, color=[0.2, 0.4, 1.0])
    approach_arrow.compute_vertex_normals()
    geometries.append(approach_arrow)

    # coordinate frame at origin
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.02)
    geometries.append(frame)

    # offscreen render
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0.12, 0.12, 0.14, 1.0])

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"

    for i, geom in enumerate(geometries):
        renderer.scene.add_geometry(f"geom_{i}", geom, mat)

    # set camera to look at centroid from a useful angle
    # position camera above and in front of the object
    extent = np.asarray(pcd.get_axis_aligned_bounding_box().get_extent())
    dist   = float(np.linalg.norm(extent)) * 2.5
    eye    = centroid + np.array([0.0, -dist * 0.5, -dist])
    up     = np.array([0.0, -1.0, 0.0])
    renderer.setup_camera(60.0,
                          centroid.astype(np.float32),
                          eye.astype(np.float32),
                          up.astype(np.float32))

    img = np.asarray(renderer.render_to_image())
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    if save_path:
        cv2.imwrite(save_path, img_bgr)
        print(f"Saved: {save_path}")

    return img_bgr


def render_all_objects(output_dir: str = "demo/outputs"):
    """
    Render 3D visualisations for all three objects using saved .pcd files.
    Recomputes normals and grasp from the loaded cloud.
    """
    from src.pointcloud import estimate_normal
    from src.grasp import compute_grasp_point

    objects = [
        ("demo/outputs/pipeline_apple.pcd",      "apple"),
        ("demo/outputs/pipeline_softdrink.pcd",  "can"),
        ("demo/outputs/pipeline_packet.pcd",     "packet"),
    ]

    for pcd_path, label in objects:
        if not pathlib.Path(pcd_path).exists():
            print(f"Skipping {label}: {pcd_path} not found")
            continue

        print(f"\nRendering {label}...")
        pcd    = o3d.io.read_point_cloud(pcd_path)
        result = estimate_normal(pcd)
        grasp  = compute_grasp_point(result["centroid"], result["normal"])

        render_grasp_scene(
            result["pcd"],
            result["centroid"],
            result["normal"],
            grasp["approach_vector"],
            save_path=f"{output_dir}/day09_{label}_3d.jpg",
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        render_all_objects()
    else:
        # render a single pcd if path provided
        pcd_path = sys.argv[1] if len(sys.argv) > 1 else "demo/outputs/pipeline_apple.pcd"
        label    = sys.argv[2] if len(sys.argv) > 2 else "apple"

        from src.pointcloud import estimate_normal
        from src.grasp import compute_grasp_point

        pcd    = o3d.io.read_point_cloud(pcd_path)
        result = estimate_normal(pcd)
        grasp  = compute_grasp_point(result["centroid"], result["normal"])

        render_grasp_scene(
            result["pcd"],
            result["centroid"],
            result["normal"],
            grasp["approach_vector"],
            save_path=f"demo/outputs/day09_{label}_3d.jpg",
        )
