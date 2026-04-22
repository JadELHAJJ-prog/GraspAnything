# Prologue: The Grasping Problem

A robot arm needs to pick up an apple sitting on a table. The arm has a camera. The arm has a gripper. What does it need to know before it can close its fingers?

Three things: where the apple is in 3D space, which direction to approach from, and how wide to open the gripper. Everything else -- motion planning, arm kinematics, force control -- depends on these three numbers being correct.

This book is about computing those three numbers from a single RGB image and a text description of the object.

---

## What classical detectors need

Every classical object detector -- YOLO, Faster R-CNN, SSD -- is trained on a fixed set of categories. To detect an apple, you need thousands of labeled apple images, a GPU training run, and a weight file specific to that detector.

When the object category changes, you start over. A warehouse robot that needs to pick apples today and circuit boards tomorrow needs two separate detectors, two separate datasets, and two separate training pipelines.

The deeper problem is not the training cost. It is the assumption that you can enumerate the objects in advance. In unstructured environments -- a kitchen counter, a cluttered workshop, a shipping bin -- you cannot.

---

## What a depth camera does not solve

Adding a depth camera gives you a Z coordinate for every pixel. That helps, but it does not solve the object identification problem. You still need to know which pixels belong to the object you want to pick.

Depth cameras also fail on transparent and reflective surfaces. A depth camera works by projecting an infrared pattern and measuring its distortion. A glass bottle transmits infrared. A shiny packet reflects it at unexpected angles. Both return zero or noise in the depth buffer.

This system uses no depth camera. It estimates depth from the single RGB image, which sidesteps the reflectance problem entirely.

---

## What foundation models change

In 2023-2024, three models arrived that make this problem tractable:

**Grounded-DINO** extends the DINO transformer detector with a BERT text encoder and a cross-attention mechanism that fuses language and image representations. You give it any text label. It finds the matching region in the image. No category list. No prior training on that category.

**SAM 2** is Meta's Segment Anything Model, second generation. Given a bounding box as a prompt, it produces a pixel-precise binary mask in under two seconds. The mask is better than anything classical watershed or GrabCut produces, and it requires no domain-specific training.

**Depth Anything V2** is a monocular depth estimator trained on 62 million images. Given one RGB frame, it produces a dense depth map. The depth is relative, not metric -- it tells you which pixels are closer and farther, but not by how many metres. A scale correction using the known size of common objects converts it to approximate metric depth.

Chain these three models: detect, segment, depth. Then back-project the masked pixels into 3D, estimate the surface normal by PCA, and compute a gripper quaternion. That is the entire system.

---

## Why this is worth understanding carefully

Each model in this chain is a transformer-based architecture that was trained on hundreds of millions of samples at a scale only large labs can afford. But the way you use them -- the prompting strategy, the threshold choices, the scale correction formula, the voxel size, the outlier removal parameters -- is entirely in your hands.

Getting any of these wrong produces plausible-looking output that is geometrically incorrect. A quaternion that looks reasonable but points the gripper 30 degrees off will fail the grasp silently.

The goal of this book is to give you enough understanding of each stage that when something goes wrong you know where to look.

---

[Next: Chapter 1 -- Detection](01_detection.md)
