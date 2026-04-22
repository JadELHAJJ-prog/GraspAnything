# Chapter 3: Monocular Depth with Depth Anything V2

A mask tells you which pixels are the object. A depth map tells you how far each pixel is from the camera. Together they give you a 3D shape.

The problem: we have only one RGB image, no depth camera. This chapter explains how Depth Anything V2 estimates depth from a single frame, why the output is relative, and how a single scale correction formula converts it to approximate metric depth.

---

## Relative vs metric depth

Depth Anything V2 was trained on a combination of labeled metric depth datasets and a large collection of unlabeled internet images. On unlabeled images it was trained with a relative loss: the model is asked to correctly rank pixel depths (A is closer than B) without knowing the absolute values.

The result is a model that produces excellent depth topology -- the shape of objects, the layering of foreground and background, fine detail at edges -- but whose output values are in arbitrary units. A value of 0.7 in the output does not mean 0.7 metres.

The normalized output from `estimate_depth` is in `[0, 1]` where higher values mean closer to the camera (inverted convention, matching the original training convention).

---

## The scale correction formula

To convert relative depth to approximate metric depth, use the pinhole camera relationship:

```
real_size / pixel_size = depth_metres / focal_length_pixels
=> depth_metres = real_size * focal_length_pixels / pixel_size
```

Where:
- `real_size` is the known real-world size of the object in metres (e.g. 0.08 m for an apple)
- `focal_length_pixels` is estimated as `max(H, W) * 0.7` for phone cameras
- `pixel_size` is the largest dimension of the bounding box in pixels
- The resulting `scale` converts the normalized depth value to metres

```python
real_size  = KNOWN_SIZES.get(label.lower(), KNOWN_SIZES["default"])
focal_px   = max(depth_map.shape) * 0.7

pixel_size = max(x2 - x1, y2 - y1)
scale      = (real_size * focal_px) / pixel_size
metric_est = median_rel * scale
```

`max(H, W) * 0.7` is the field-of-view rule of thumb for typical smartphone optics (roughly 70-degree diagonal FOV). For a calibrated camera you would use the true `fx` or `fy` from the camera matrix.

The median relative depth in the mask is used rather than the mean because depth maps have high-frequency noise at object edges. The median is robust to these outliers.

---

## Why this formula works

This is just the thin-lens equation rearranged. An object of real size `S` at distance `Z` from a camera with focal length `f` projects to `S * f / Z` pixels. Solve for `Z`:

```
Z = S * f / pixel_size
```

Substitute `median_rel` (the normalized depth value) for `Z` to get the scale factor:

```
scale = Z / median_rel = (S * f) / (pixel_size * median_rel)
metric_depth = median_rel * scale = S * f / pixel_size
```

The `median_rel` cancels. What you are actually computing is the metric depth using the known object size as a ruler.

**This only works if you know the real size.** The `KNOWN_SIZES` dict contains pre-measured values for the objects used in this project. For an unknown object, `"default": 0.10` (10 cm) is a safe fallback that is accurate to within a factor of 2 for most graspable objects.

---

## Why Depth Anything V2 does not use the `pipeline` API

The standard HuggingFace way to run a depth model is:

```python
from transformers import pipeline
pipe = pipeline("depth-estimation", model="depth-anything/...")
```

This stopped working when the `depth_anything` model type was not registered in `transformers` 4.36, the version that was pinned at the time this project was set up. The fix is to use `AutoImageProcessor` and `AutoModelForDepthEstimation` directly:

```python
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model     = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
```

This skips the model-type registry entirely and loads the class based on the config file's `architectures` field. It works on all transformers versions that support the base classes.

---

## Full annotated walkthrough of `src/depth.py`

```python
MODEL_ID = "depth-anything/Depth-Anything-V2-Base-hf"
```

The Base variant (97M parameters) runs in ~1.7 seconds on an RTX 4060. The Large variant (335M parameters) runs in ~3.5 seconds and gives marginally better edge detail. For grasping, Base is sufficient.

```python
def estimate_depth(model_tuple, image_rgb):
    processor, model = model_tuple
    pil_image = Image.fromarray(image_rgb)
    inputs    = processor(images=pil_image, return_tensors="pt")
    inputs    = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    depth = outputs.predicted_depth.squeeze().cpu().numpy().astype(np.float32)
```

`predicted_depth` is a `(1, H', W')` tensor where H' and W' may differ from the input image size. The processor resizes to 518x518 internally; the model output is at that resolution.

```python
    if depth.shape != image_rgb.shape[:2]:
        depth = cv2.resize(depth, (image_rgb.shape[1], image_rgb.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
```

Always check and resize. The mask from SAM 2 is at the original image resolution; both must be the same shape before you can apply `depth_map[mask]`.

```python
    d_min, d_max = depth.min(), depth.max()
    if d_max > d_min:
        depth = (depth - d_min) / (d_max - d_min)
```

Normalize to `[0, 1]`. The raw `predicted_depth` values are in an arbitrary positive range. Normalizing makes the scale correction formula independent of the model's internal scaling.

**Common bug:** not normalizing, then using the raw values as if they were metres. The raw values are typically in the range 0 to 20 and correlate with depth rank, not depth magnitude.

---

## How to run

```bash
python -m src.depth demo/images/apple.jpg "apple"
```

Expected output:

```
Grounded-DINO loaded on cuda
apple  score=0.972

SAM 2 loaded on cuda
Mask score: 0.996  coverage: 7.8%

Depth Anything V2 loaded on cuda

Depth results:
  mean relative:    0.614
  median relative:  0.623
  metric estimate:  0.098 m
  scale factor:     0.1572
Saved: demo/outputs/day03_depth.jpg
```

---

## How to tune the scale

If you have a tape measure and can verify that the apple is actually at 0.25 m but the estimate says 0.10 m, the problem is usually one of three things:

1. The bounding box pixel size is wrong (box is much larger than the object in the image).
2. The focal length estimate is wrong (the camera has a wide-angle lens and 0.7 is too high).
3. The `KNOWN_SIZES` entry for the label is wrong.

To debug, print `pixel_size`, `focal_px`, and `real_size` and check each against reality. The most common problem in practice is the focal length: for a GoPro or fisheye lens, the multiplier should be 0.4-0.5, not 0.7.

---

## Summary

- Depth Anything V2 produces relative depth maps. The values rank pixels by closeness but are not in metres.
- The scale correction uses the known real size of the object and the pinhole camera equation to convert relative to metric depth.
- `focal_length = max(H, W) * 0.7` approximates a typical phone camera. Use the actual `fx` if you have camera calibration.
- Use `AutoImageProcessor` and `AutoModelForDepthEstimation` directly, not `pipeline()`, to avoid the model registry issue.
- Always normalize the raw output to `[0, 1]` before applying the scale.

---

[Prev: Chapter 2 -- Segmentation](02_segmentation.md) | [Next: Chapter 4 -- Point Cloud](04_pointcloud.md)
