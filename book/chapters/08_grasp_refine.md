# Chapter 8: Antipodal Grasp Refinement

The centroid-based grasp from Chapter 5 works well for convex objects. It assumes the best contact point is the center of mass and the best approach direction is the dominant surface normal. For objects with complex geometry, multiple valid grasps exist, and some are more stable than others.

This chapter introduces antipodal grasping: finding pairs of contact points where the surface normals oppose each other, and scoring them by surface flatness.

![Antipodal grasp model](../assets/ch08_antipodal.svg)

---

## What an antipodal grasp is

An antipodal grasp is one where:
- Two contact points `c1` and `c2` are on opposite sides of the object
- The line connecting them (the grasp axis) is approximately aligned with the surface normals at both contacts
- The gripper opens wide enough to span the distance between them

The alignment condition is the key insight. At a stable contact point, the surface normal points along the grasp axis: `n1 ~ -grasp_axis` and `n2 ~ +grasp_axis`. When this is true, the contact force is normal to the surface (no tangential slip), which is the condition for a force-closure grasp.

---

## Finding antipodal candidates

The sampler picks a random surface point as `c1`, then uses its surface normal to estimate where `c2` should be:

```python
idx1 = np.random.randint(n)
c1   = points[idx1]
n1   = normals[idx1]

c2_est = c1 - n1 * search_dist   # search in the -n1 direction
_, idx2_list, _ = kdtree.search_knn_vector_3d(c2_est, 1)
idx2 = idx2_list[0]
c2   = points[idx2]
```

The KD-tree finds the nearest actual surface point to the estimated `c2`. This is faster than searching all pairs of points: instead of O(N^2) pair comparisons, we search the expected location of `c2` directly.

Then check the geometric constraints:

```python
width = np.linalg.norm(c2 - c1)
if width > gripper_width or width < 0.002:
    continue

grasp_axis = (c2 - c1) / (width + 1e-9)
dot1 = abs(np.dot(n1, grasp_axis))
dot2 = abs(np.dot(n2, grasp_axis))
if dot1 < 0.05 or dot2 < 0.05:
    continue
```

The width check rejects pairs too wide for the gripper (>8 cm) or too narrow (near-zero). The dot product check is a loose antipodal condition: if either normal is almost perpendicular to the grasp axis, the contact would require large friction to maintain.

The threshold `0.05` is intentionally loose. A strict antipodal condition would require `dot > cos(10deg) = 0.98`, but the point cloud surface normals have noise from the depth estimation. Using 0.05 accepts grasps within about 87 degrees of true antipodal -- essentially any grasp that is not nearly perpendicular.

---

## Stability scoring by surface flatness

Once a candidate is found, it is scored by how flat the surface is at each contact point:

```python
def flatness(center):
    _, idxs, _ = kdtree.search_radius_vector_3d(center, radius=0.01)
    if len(idxs) < 4:
        return 0.0
    neighborhood = points[list(idxs)]
    centered     = neighborhood - neighborhood.mean(axis=0)
    cov          = centered.T @ centered
    eigenvalues  = np.linalg.eigvalsh(cov)
    eigenvalues  = np.sort(eigenvalues)
    if eigenvalues[2] < 1e-12:
        return 0.0
    return 1.0 - (eigenvalues[0] / eigenvalues[2])
```

PCA on the neighborhood covariance gives three eigenvalues. For a perfectly flat surface, the smallest eigenvalue (perpendicular to the plane) is near zero. The flatness score is `1 - lambda_min / lambda_max`, which approaches 1 for flat surfaces and 0 for isotropic clouds (corners, edges).

The total score combines flatness at both contacts with the antipodal quality:

```python
antipodal_qual = (np.dot(n1, -grasp_axis) + np.dot(n2, grasp_axis)) / 2
score = 0.5 * (f1 + f2) + 0.5 * antipodal_qual
```

Flat contact surfaces score high. Well-aligned normals score high. A perfect grasp on a box would score close to 1.0.

---

## The depth consistency check for shiny objects

The packet in the demo is slightly shiny. Depth estimates on specular surfaces are unreliable: the pixel reflects the depth camera's structured light (or in this case, the Depth Anything V2 model is uncertain) and produces high variance.

```python
def depth_consistency_check(depth_map, mask, threshold=0.15):
    masked_depth = depth_map[mask]
    if len(masked_depth) == 0:
        return False
    variance = float(np.std(masked_depth))
    return variance < threshold
```

If the standard deviation of the normalized depth values within the mask exceeds 0.15, the depth estimate is too noisy to trust for antipodal sampling. In this case, fall back to the centroid-based grasp from Chapter 5.

For the apple: `std(depth) ~= 0.04` (smooth, consistent). For the packet: `std(depth) ~= 0.18` (noisier, flat but specular). For the can: `std(depth) ~= 0.09` (cylindrical, moderate).

---

## Why 2000 points are needed

The antipodal sampler makes `n_candidates * 30` attempts to find `n_candidates` valid grasps. With 20 candidates and 30 max attempts each, it runs up to 600 iterations. Each iteration picks a random point from the cloud.

With a sparse cloud (742 points from 3 mm voxels), many random points are near the object edge where normals are noisy and width constraints fail. The hit rate is roughly 5-15%.

With a dense cloud (5798 points from 1 mm voxels), the edge artifacts are diluted among more interior points and the hit rate rises to 30-50%. With 2000+ points, the sampler reliably finds 15-20 valid candidates within the attempt budget.

Run with smaller voxels for antipodal grasping:

```python
pcd = filter_cloud(pcd, voxel_size=0.001)   # 5798 points vs default 742
```

---

## Full annotated walkthrough of `src/grasp_refine.py`

```python
def sample_antipodal_grasps(pcd, centroid, n_candidates=20, gripper_width=0.08):
    points  = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    n       = len(points)

    if n < 10:
        return []

    kdtree = o3d.geometry.KDTreeFlann(pcd)
```

`KDTreeFlann` is built from the point cloud once and reused for all candidate queries. Building the tree is O(N log N); each query is O(log N). The alternative (brute-force nearest neighbor) would be O(N) per query and too slow for 600 iterations.

```python
    approach = np.cross(grasp_axis, up)
    approach_norm = np.linalg.norm(approach)
    if approach_norm < 1e-6:
        approach = np.array([0.0, 0.0, 1.0])
    else:
        approach = approach / approach_norm
    if approach[2] < 0:
        approach = -approach
```

The approach direction is perpendicular to the grasp axis and to the `up` vector. If the grasp axis is nearly vertical, the cross product is near zero and we fall back to the forward direction `[0, 0, 1]`. The `approach[2] < 0` check ensures the approach always moves toward the object (positive Z in camera frame).

---

## How to run

```bash
python -m src.grasp_refine demo/images/apple.jpg "apple"
```

Expected output:

```
Detection: apple  score=0.972
Mask: score=0.996  coverage=7.8%
Depth: 0.098 m
Depth consistent: True
Point cloud: 5798 points
Sampling antipodal grasps...
Valid candidates: 17

[apple] Contact 1:   [0.0023, 0.0019, 0.0792]
[apple] Contact 2:   [-0.0044, 0.0031, 0.0807]
[apple] Midpoint:    [-0.0011, 0.0025, 0.0800]
[apple] Approach:    [-0.0042, -0.9999, 0.0122]
[apple] Width:       6.8 mm
[apple] Score:       0.731
```

---

## Summary

- Antipodal grasps find two contact points where surface normals align with the grasp axis, ensuring force-closure.
- The KD-tree sampler searches in the expected `c2` location rather than comparing all pairs, making it O(N log N) rather than O(N^2).
- Stability scoring uses PCA-based surface flatness at both contacts plus the antipodal alignment quality.
- Use `voxel_size=0.001` (5798 points) for antipodal grasping; the default 3 mm voxels give too few points for reliable sampling.
- The depth consistency check (`std < 0.15`) flags shiny or transparent objects and falls back to the centroid grasp.

---

[Prev: Chapter 7 -- Video](07_video.md) | [Next: Epilogue](09_epilogue.md)
