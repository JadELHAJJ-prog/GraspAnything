# Chapter 5: Grasp Geometry

We have a centroid (where the object is in 3D) and a surface normal (which way the object faces). This chapter converts those into a gripper pose: position, approach vector, and orientation quaternion.

The 3D renders below show the output for all three test objects.

Apple:

![Apple 3D render](../assets/apple_3d.jpg)

Can:

![Can 3D render](../assets/can_3d.jpg)

Packet:

![Packet 3D render](../assets/packet_3d.jpg)

---

## Centroid and approach vector

The grasp position is the object centroid -- the mean of all point cloud points. For a nearly convex object like an apple or a can, the centroid is close to the geometric center, which is a good contact point for a parallel-jaw gripper.

The approach vector is the direction the robot moves to bring the gripper to the contact point. It should be perpendicular to the surface being grasped:

```python
approach = -normal   # surface normal points toward camera; approach is toward object
approach = approach / np.linalg.norm(approach)
```

The surface normal from Chapter 4 points toward the camera (because we oriented it that way). The approach direction is opposite: the robot moves away from the camera and toward the object.

The pre-grasp position is 10 cm back along the approach vector:

```python
pregrasp = centroid - approach * standoff   # standoff = 0.10 m
```

The robot moves to `pregrasp_position` first, then along the approach vector to `grasp_position`. This avoids collisions with objects near the target.

---

## Building the gripper coordinate frame

A gripper orientation is a rotation: how is the gripper rotated relative to the camera frame. We construct this as a 3x3 rotation matrix, then convert to a quaternion.

The z-axis of the gripper frame is the approach direction:

```python
z_axis = approach
```

We need two more orthogonal axes. Choose a stable "up" vector that is not parallel to z:

```python
up = np.array([0.0, -1.0, 0.0])
if abs(np.dot(z_axis, up)) > 0.9:
    up = np.array([1.0, 0.0, 0.0])
```

The `abs(dot) > 0.9` check catches the degenerate case where the approach direction is nearly vertical (the object is directly below the camera). In that case, swap to a horizontal up vector.

The x-axis is perpendicular to both z and up (cross product):

```python
x_axis = np.cross(up, z_axis)
x_axis = x_axis / np.linalg.norm(x_axis)
```

The y-axis completes the right-handed frame:

```python
y_axis = np.cross(z_axis, x_axis)
y_axis = y_axis / np.linalg.norm(y_axis)
```

The rotation matrix has these axes as its columns:

```python
R = np.column_stack([x_axis, y_axis, z_axis])
```

This is the standard convention: the i-th column of a rotation matrix is where the i-th basis vector of the destination frame maps to in the source frame.

---

## Shepperd's method for rotation matrix to quaternion

A quaternion `[qx, qy, qz, qw]` encodes a rotation as a 4D unit vector. It avoids gimbal lock (a limitation of Euler angles) and is the standard representation used by robot controllers and ROS.

Naive conversion from a rotation matrix to a quaternion involves computing `sqrt(1 + trace(R))` where `trace(R) = R[0,0] + R[1,1] + R[2,2]`. When the rotation is close to 180 degrees, this trace is close to -1 and the sqrt of a small number amplifies floating-point error.

Shepperd's method chooses the computation path based on which diagonal element is largest, keeping the denominator away from zero in each case:

```python
def rotation_matrix_to_quaternion(R):
    trace = R[0,0] + R[1,1] + R[2,2]

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2,1] - R[1,2]) * s
        y = (R[0,2] - R[2,0]) * s
        z = (R[1,0] - R[0,1]) * s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        w = (R[2,1] - R[1,2]) / s
        x = 0.25 * s
        y = (R[0,1] + R[1,0]) / s
        z = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        s = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        w = (R[0,2] - R[2,0]) / s
        x = (R[0,1] + R[1,0]) / s
        y = 0.25 * s
        z = (R[1,2] + R[2,1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        w = (R[1,0] - R[0,1]) / s
        x = (R[0,2] + R[2,0]) / s
        y = (R[1,2] + R[2,1]) / s
        z = 0.25 * s

    return np.array([x, y, z, w])
```

Each branch handles one of the four cases: trace positive, or x, y, z being the largest diagonal. In every case the denominator `s` is computed from the largest available value, keeping the division well-conditioned.

**Common bug:** using the trace-only formula without checking which diagonal is largest. This works for rotations close to identity but produces NaN or large error near 180 degrees.

---

## Reading the output quaternion

The quaternion for the apple is `[-0.1395, 0.0114, 0.9902, 0.0016]` in `[qx, qy, qz, qw]` format.

`qw = cos(theta/2)` where `theta` is the rotation angle. `qw = 0.0016` means `theta = 2 * arccos(0.0016) = ~179.8 degrees`. The gripper is rotated ~180 degrees around a nearly-pure z-axis. This is correct: the approach vector points forward (+Z in camera frame) which requires the gripper to be flipped relative to the default orientation.

To verify: check that the output quaternion is unit length. `|q|^2 = 0.1395^2 + 0.0114^2 + 0.9902^2 + 0.0016^2 = 0.01946 + 0.00013 + 0.98049 + 0.000003 = 1.000`. Good.

---

## Full annotated walkthrough of `src/grasp.py`

```python
STANDOFF_DISTANCE = 0.10  # metres: pre-grasp position offset from surface
```

10 cm is chosen as a safe clearance for a typical parallel-jaw gripper. Reduce to 5 cm for tight spaces.

```python
def compute_grasp_point(centroid, normal, standoff=STANDOFF_DISTANCE):
    approach = -normal
    approach = approach / np.linalg.norm(approach)

    z_axis = approach
    up     = np.array([0.0, -1.0, 0.0])
    if abs(np.dot(z_axis, up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])

    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)

    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    R         = np.column_stack([x_axis, y_axis, z_axis])
    quaternion = rotation_matrix_to_quaternion(R)
    pregrasp   = centroid - approach * standoff

    return {
        "grasp_position":    centroid.copy(),
        "approach_vector":   approach,
        "pregrasp_position": pregrasp,
        "quaternion":        quaternion,
        "rotation_matrix":   R,
    }
```

The `centroid.copy()` is important. Without it, if the caller modifies `centroid` after calling this function, `grasp_position` in the returned dict would also change.

---

## How to run

```bash
python -m src.grasp demo/images/apple.jpg "apple"
```

Expected output:

```text
[apple] Grasp position:    [0.0019, 0.0025, 0.0799] m
[apple] Approach vector:   [-0.2762, 0.0231, 0.9608]
[apple] Pre-grasp pos:     [0.0295, 0.0002, -0.0162] m
[apple] Quaternion:        [-0.1395, 0.0114, 0.9902, 0.0016]
```

---

## Summary

- The grasp position is the point cloud centroid; the approach vector is the negated surface normal.
- The gripper frame is built by choosing a stable up vector and computing two cross products.
- Shepperd's method converts the rotation matrix to a quaternion by choosing the computation branch based on the largest diagonal, avoiding numerical instability near 180 degrees.
- The pre-grasp position is 10 cm back along the approach vector.
- Verify the output quaternion is unit length before sending to a robot controller.

---

[Prev: Chapter 4 -- Point Cloud](04_pointcloud.md) | [Next: Chapter 6 -- Pipeline](06_pipeline.md)
