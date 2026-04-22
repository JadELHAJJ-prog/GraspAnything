# Chapter 4: From Pixels to 3D Points

We have a mask (which pixels are the object) and a depth map (how far each pixel is). This chapter turns those two arrays into a 3D point cloud, cleans it up, and extracts the surface normal that the grasp computation needs.

---

## The pinhole camera model

A pinhole camera maps 3D world points to 2D image pixels through perspective projection. The inverse -- back-projection -- maps pixels to rays. With a depth value, each ray reduces to a single 3D point.

The back-projection formula:

```
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
Z = Z
```

Where `(u, v)` is the pixel coordinate, `Z` is the metric depth at that pixel, and `(cx, cy, fx, fy)` are the camera intrinsics.

`fx` and `fy` are the focal lengths in pixels. A larger focal length means a narrower field of view and less distortion at the edges. `cx` and `cy` are the principal point -- where the optical axis meets the image plane -- and are approximately `(W/2, H/2)` for a well-centered lens.

![Back-projection geometry](../assets/ch04_backprojection.svg)

Since this system has no calibration target, intrinsics are estimated:

```python
fx = max(H, W) * 0.7   # same estimate used in depth.py
fy = fx
cx = W / 2.0
cy = H / 2.0
```

This is consistent with the scale correction in Chapter 3. Both use `max(H, W) * 0.7` for the focal length, so the metric depth and the back-projection produce geometrically consistent points.

---

## Back-projecting the mask

```python
ys, xs = np.where(mask)           # pixel row and column indices of True pixels

z = depth_map[ys, xs] * scale_factor   # relative depth -> metric depth

x = (xs - cx) * z / fx
y = (ys - cy) * z / fy

points = np.stack([x, y, z], axis=1)   # (N, 3)
colors = image_rgb[ys, xs] / 255.0     # RGB colors per point

valid  = z > 0.001
points = points[valid]
colors = colors[valid]
```

`np.where(mask)` returns two arrays: row indices and column indices of every True pixel. These are used as integer indices into both `depth_map` and `image_rgb`. The result is a NumPy array of 3D points, one per masked pixel.

The `valid = z > 0.001` filter removes points where the depth estimate collapsed to near-zero. This happens at object boundaries where the normalized depth falls below the numerical floor.

---

## Voxel downsampling

The raw point cloud has one point per masked pixel. For a 600x400 object mask that is up to 240,000 points. Most of those points carry no additional information -- they are just spatial noise from the depth estimation.

Voxel downsampling divides space into a 3D grid and replaces all points within each voxel cell with their centroid:

```python
pcd = pcd.voxel_down_sample(voxel_size=0.003)
```

`voxel_size=0.003` means 3 mm voxels. For the apple at 10 cm distance, this gives ~742 points after downsampling from the raw cloud of several thousand. The shape is preserved; the noise is reduced.

**Voxel size tradeoffs:**

| voxel_size | Points (apple) | Notes |
|------------|---------------|-------|
| 0.005 m    | ~280           | Fast, good for large objects at distance |
| 0.003 m    | ~742           | Default. Good balance. |
| 0.001 m    | ~5798          | Dense. Risks GPU OOM on large images. |

The antipodal grasp sampler in Chapter 8 needs at least 2000 points to find valid candidates reliably. If you plan to use antipodal grasping, use `voxel_size=0.001` for close-up objects.

---

## Statistical outlier removal

After downsampling, some points remain that are geometrically distant from their neighbors. These are depth estimation artifacts -- pixels where the depth model was uncertain and produced an anomalous value.

```python
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
```

For each point, Open3D computes the mean distance to its 20 nearest neighbors. Points whose mean distance is more than 2 standard deviations above the global mean are removed. For the apple, this typically removes 20-50 points that would otherwise skew the centroid calculation.

---

## Surface normal via PCA

A surface normal is a unit vector perpendicular to the surface at a given point. For grasping, we want the dominant normal of the object's facing surface -- the direction that points toward the camera.

Open3D estimates per-point normals by fitting a plane to each point's neighborhood:

```python
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
)
pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
```

PCA on the neighborhood covariance matrix gives three eigenvalues. The eigenvector corresponding to the smallest eigenvalue is the normal direction (the direction of least variance -- perpendicular to the local plane).

`orient_normals_towards_camera_location` flips each normal so that it points toward the camera origin `[0, 0, 0]`. Without this, roughly half the normals point away from the camera, and the mean normal in the next step would cancel out.

The dominant surface normal is the mean of all per-point normals:

```python
normals     = np.asarray(pcd.normals)
mean_normal = normals.mean(axis=0)
mean_normal = mean_normal / np.linalg.norm(mean_normal)
```

Taking the mean is more robust than taking the normal at the centroid point, because the centroid may not fall exactly on a point in the cloud.

**Common bug:** not calling `orient_normals_towards_camera_location` before computing the mean. If half the normals point forward and half point backward, the mean is close to zero and the normalization divides by a near-zero value, producing nonsense.

---

## Full annotated walkthrough of `src/pointcloud.py`

```python
def mask_to_pointcloud(depth_map, mask, image_rgb, scale_factor, fx=None, fy=None):
    H, W = depth_map.shape
    if fx is None:
        fx = max(H, W) * 0.7   # consistent with depth.py estimate
    cx = W / 2.0
    cy = H / 2.0

    ys, xs = np.where(mask)
    z = depth_map[ys, xs] * scale_factor

    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy

    points = np.stack([x, y, z], axis=1)
    colors = image_rgb[ys, xs] / 255.0

    valid  = z > 0.001
    points = points[valid]
    colors = colors[valid]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd
```

The color assignment `image_rgb[ys, xs]` uses NumPy fancy indexing: `ys` and `xs` are integer arrays used as row and column indices simultaneously. This is equivalent to a loop over all masked pixels but runs at C speed.

---

## How to run

```bash
python -m src.pointcloud demo/images/apple.jpg "apple"
```

Expected output:

```
Depth: 0.098 m
Raw cloud: 18432 points
Filtered cloud: 742 points

Centroid: [0.0019, 0.0025, 0.0799]
Normal:   [0.2762, -0.0231, -0.9608]
Saved: demo/outputs/day04_apple.pcd  (742 points)
```

The `.pcd` file can be opened with Open3D's interactive viewer or MeshLab.

---

## Summary

- Back-projection uses the pinhole camera formula `X = (u-cx)*Z/fx` to convert each masked pixel to a 3D point.
- The same focal length estimate (`max(H,W)*0.7`) is used in both depth.py and pointcloud.py so that scale is consistent.
- Voxel downsampling at 3 mm gives ~742 points for a close-up apple, enough for normal estimation.
- Statistical outlier removal eliminates depth artifacts before normal computation.
- Per-point normals are computed by PCA; orient toward camera before averaging to get the dominant surface normal.

---

[Prev: Chapter 3 -- Depth](03_depth.md) | [Next: Chapter 5 -- Geometry](05_geometry.md)
