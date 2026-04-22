# Epilogue: What Was Built

This system takes a single RGB image and a text description of an object and returns the 3D position, approach vector, and gripper quaternion needed to pick it up. No training data. No depth camera. No CAD model.

The apple result in numbers:

- Detection: Grounded-DINO, score 0.972
- Segmentation: SAM 2, mask score 0.996, coverage 14%
- Depth: 0.098 m
- Point cloud: 742 points at 3 mm voxels
- Grasp: centroid `[0.0019, 0.0025, 0.0799]`, quaternion `[-0.1395, 0.0114, 0.9902, 0.0016]`
- Total time: 9.05 seconds cold, ~1.2 seconds warm

The same code, with only a text prompt change, produced valid grasps for a cylindrical can and a flat packet. No retraining. No parameter tuning beyond the voxel size.

---

## What each stage contributed

**Grounded-DINO** solved the open-vocabulary detection problem. Before foundation models, detecting an arbitrary object label required a labeled dataset for that label. The cross-attention mechanism that fuses BERT token embeddings with Swin-T patch features makes zero-shot detection possible.

**SAM 2** solved the pixel-precision segmentation problem. The mask quality (score 0.996 for the apple) is consistently better than classical methods on object images, and it requires no object-specific training.

**Depth Anything V2** solved the monocular depth problem well enough for grasping. The depth estimate is approximate (accurate to ~10-20% for objects within 0.5 m) but sufficient to place the gripper at the right distance.

**Open3D** provided the 3D geometry tools: voxel downsampling, statistical outlier removal, PCA normal estimation, and KD-tree queries for antipodal sampling. These are classical algorithms applied to a point cloud that exists only because of the three foundation models above.

**Shepperd's method** produced a numerically stable quaternion from any rotation matrix. This is a solved problem from 1978, unchanged by deep learning, and it still needs to be implemented carefully.

---

## Limitations

**Depth accuracy.** The scale correction using known object size works because common graspable objects fall in a predictable size range. An object with an unusual size (a tiny screw, a large box) will get the wrong scale. For production use, replace the focal-length estimate with calibrated intrinsics and the scale correction with a metric depth model.

**One object per run.** `best_detection` selects the highest-confidence detection. When multiple instances are present (two apples), it picks one arbitrarily. Add a selection step (pick the closest, pick the largest, pick the one in a given region of interest) for multi-instance scenes.

**Grasp quality.** The centroid-based grasp works for convex objects. The antipodal sampler improves on this but still has limitations: it only finds pinch grasps (two contact points), not wrapping grasps. For irregularly shaped objects, the sampler may not find stable candidates even at high point cloud density.

**Speed.** 9 seconds per image on a cold start is too slow for reactive grasping. Keeping models in memory reduces this to ~1.2 seconds. Further speedup requires smaller model variants (Grounded-DINO SwinB instead of SwinT is not faster; a YOLO-World alternative to Grounded-DINO runs in 0.1 seconds but with lower accuracy) or batched inference.

---

## What FoundationPose would add

FoundationPose (2024, from NVIDIA) is the next step after this system. It estimates a 6-DOF pose (not just a grasp direction) using a render-and-compare approach: generate candidate poses, render the CAD model at each pose, compare to the observed image, and select the best fit.

What FoundationPose adds:
- Full 6-DOF pose (not just position + approach direction)
- Pose tracking across frames at 120 Hz
- Better accuracy on symmetric and textureless objects

What it requires that this system avoids:
- A CAD model of the object
- A render pipeline (typically requires NVidia Warp or a mesh renderer)
- 10-30x more computation per frame

This system is useful when you do not have a CAD model. FoundationPose is useful when you do and need precise 6-DOF pose rather than an approximate grasp direction.

---

## Where to go next

**Make depth metric.** Replace `Depth Anything V2 Base` with `Depth Anything V2 Metric` (fine-tuned on indoor scenes) or use `ZoeDepth` (metric monocular depth). This removes the scale correction and its inaccuracy.

**Add grasp width estimation.** The current system outputs a contact point and orientation but not a gripper opening width. Estimate it from the point cloud diameter along the grasp axis.

**Connect to a robot.** The output JSON is in camera-optical frame. A TF2 transform (or a fixed homogeneous matrix if the camera is rigidly mounted) converts it to the robot's base frame. In ROS 2, publish the result as a `geometry_msgs/PoseStamped` message.

**Add a refinement loop.** Run the pipeline, move the robot to the pre-grasp position, take a new image from the closer vantage point, run the pipeline again. The closer image gives a finer point cloud and a more accurate grasp.

**Replace Grounded-DINO with YOLO-World.** YOLO-World is a real-time open-vocabulary detector that runs in ~100ms instead of 4 seconds. The box quality is slightly lower but sufficient for SAM 2 prompting.

---

[Prev: Chapter 8 -- Grasp Refinement](08_grasp_refine.md)
