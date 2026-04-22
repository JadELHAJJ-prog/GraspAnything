# Chapter 6: The Full Pipeline

The five stages from the previous chapters are useful in isolation, but the goal is to run them in sequence: image in, grasp pose out, in a single function call. This chapter explains how `src/pipeline.py` chains the stages, why it loads and deletes models one at a time, and where the time goes.

---

## VRAM management strategy

Each model uses GPU memory while it is loaded. The five models together would need more VRAM than a consumer GPU has:

| Model | VRAM |
|-------|------|
| Grounded-DINO (SwinT) | ~1.8 GB |
| SAM 2.1 Large | ~3.5 GB |
| Depth Anything V2 Base | ~0.8 GB |

Together: ~6.1 GB. An RTX 4060 has 8 GB. Running all three simultaneously leaves only 1.9 GB for intermediate tensors, which is not enough for large images.

The solution: load each model, run it, delete it, and empty the cache before loading the next one.

```python
detector = load_detector()
det      = detect(detector, image_path, prompt, ...)
del detector
torch.cuda.empty_cache()

predictor = load_sam()
seg       = segment_from_box(predictor, det["image_rgb"], top["box"])
del predictor
torch.cuda.empty_cache()

depth_model = load_depth_model()
depth_map   = estimate_depth(depth_model, det["image_rgb"])
stats       = depth_at_mask(depth_map, seg["mask"], ...)
del depth_model
torch.cuda.empty_cache()
```

`del model` removes the Python reference. `torch.cuda.empty_cache()` releases the VRAM back to the CUDA allocator. Without `empty_cache()`, PyTorch holds onto the memory in its cache and the next model load may fail with `OutOfMemoryError` even though the first model is deleted.

**Common bug:** deleting the model but forgetting `empty_cache()`. The cache holds memory that was allocated for the deleted model but not yet returned. On an 8 GB card this typically causes OOM on the SAM 2 load.

---

## Timing breakdown

Real timing from the apple image on an RTX 4060:

| Stage | Time |
|-------|------|
| Detect (load + run) | 4.76 s |
| Segment (load + run) | 2.01 s |
| Depth (load + run) | 1.72 s |
| Point cloud | 0.20 s |
| Grasp | 0.00 s |
| **Total** | **9.05 s** |

Detection dominates because Grounded-DINO loads both a Swin-T vision backbone and a BERT text encoder. SAM 2 is second because the Hiera encoder is large. Depth Anything V2 Base is fastest of the three foundation models.

The point cloud and grasp stages are pure CPU/NumPy operations on a few thousand points. They are negligible.

On a warm run (models already loaded and cached in GPU memory), total time drops to ~1.2 seconds.

---

## Full annotated walkthrough of `src/pipeline.py`

```python
def run(image_path, prompt, output_dir="demo/outputs",
        box_threshold=0.30, text_threshold=0.25,
        save_outputs=True, verbose=True):
```

`save_outputs=True` writes annotated images (detection, mask, depth), a `.pcd` file, and the result JSON to `output_dir`. Set to `False` for batch processing where you only want the dict.

```python
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timing = {}
```

`exist_ok=True` prevents a race condition if two pipeline runs write to the same directory simultaneously.

```python
    t = time.time()
    detector = load_detector()
    det      = detect(detector, image_path, prompt, box_threshold, text_threshold)
    top      = best_detection(det)
    timing["detect"] = round(time.time() - t, 2)

    if top is None:
        del detector
        torch.cuda.empty_cache()
        return None
```

If nothing is detected, the function returns `None` early and frees the detector. Not checking for `None` here and continuing to the SAM 2 stage would crash with a `NoneType has no attribute 'box'` error.

```python
    if save_outputs:
        draw_detections(det, save_path=f"{output_dir}/pipeline_detection.jpg")

    del detector
    torch.cuda.empty_cache()
```

Save the annotated detection image before deleting the model. The `det` dict contains the original `image_rgb` array; the model's state is not needed for drawing.

```python
    output = {
        "label":             top["label"],
        "detection_score":   top["score"],
        "mask_score":        seg["score"],
        "depth_m":           stats["metric_estimate"],
        "centroid":          result["centroid"].tolist(),
        "normal":            result["normal"].tolist(),
        "grasp_position":    grasp["grasp_position"].tolist(),
        "approach_vector":   grasp["approach_vector"].tolist(),
        "pregrasp_position": grasp["pregrasp_position"].tolist(),
        "quaternion":        grasp["quaternion"].tolist(),
        "timing":            timing,
    }
```

`.tolist()` converts NumPy arrays to Python lists so the dict is JSON-serializable. `json.dumps` will fail if the values are `np.ndarray` or `np.float32`.

---

## The result JSON

```json
{
  "label": "apple",
  "detection_score": 0.9721526503562927,
  "mask_score": 0.99609375,
  "depth_m": 0.09784047992516917,
  "centroid": [0.001852602543656112, 0.002460536884571966, 0.0799000653476575],
  "normal": [0.2762273152007533, -0.023052410458895164, -0.9608158287148576],
  "grasp_position": [0.001852602543656112, 0.002460536884571966, 0.0799000653476575],
  "approach_vector": [-0.2762273152007533, 0.023052410458895164, 0.9608158287148576],
  "pregrasp_position": [0.02947533406373144, 0.00015529583868244962, -0.016181517523828265],
  "quaternion": [-0.1395055584363536, 0.011414237071850443, 0.990154194104964, 0.0016081833782189924],
  "timing": {"detect": 4.76, "segment": 2.01, "depth": 1.72, "pointcloud": 0.2, "grasp": 0.0, "total": 9.05}
}
```

`centroid` and `grasp_position` are identical: the grasp contact point is the centroid. `normal` and `approach_vector` are negatives of each other: the surface normal points toward the camera, the approach vector points away from it. `pregrasp_position` is 10 cm back along the approach from the centroid.

---

## How to run

```bash
python -m src.pipeline demo/images/apple.jpg "apple"
python -m src.pipeline demo/images/can.jpg "can"
python -m src.pipeline demo/images/packet.jpg "packet"
```

Or as a Python import:

```python
from src.pipeline import run

result = run("demo/images/apple.jpg", "apple")
if result:
    print(result["quaternion"])
```

---

## Summary

- Load each model, run it, delete it, and call `torch.cuda.empty_cache()` before loading the next one.
- Forgetting `empty_cache()` after `del model` causes OOM on the next load.
- Detection takes 4.76 s (model load dominates). Total pipeline: 9.05 s cold, ~1.2 s warm.
- Convert all NumPy arrays to lists with `.tolist()` before JSON serialization.
- `run()` returns `None` if detection fails; always check before accessing the result.

---

[Prev: Chapter 5 -- Geometry](05_geometry.md) | [Next: Chapter 7 -- Video](07_video.md)
