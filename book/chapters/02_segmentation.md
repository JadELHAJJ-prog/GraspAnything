# Chapter 2: Promptable Segmentation with SAM 2

A bounding box from Chapter 1 tells you approximately where the object is. It does not tell you which pixels are object and which are background. For grasping, you need pixel-level precision: only the depth values inside the object mask should contribute to the point cloud.

SAM 2 takes the bounding box and returns a binary mask where every True pixel belongs to the object. This chapter explains how it works and how to use it reliably.

---

## Promptable segmentation

The original SAM (2023) was trained on 1 billion masks to learn the structure of visual segments. SAM 2 extends this with video support and a refined architecture. The core capability is the same: given a prompt (a point, a box, or a mask), the model finds the segment that best matches the prompt.

A bounding box prompt tells the model: the object you want is somewhere inside this rectangle. The model's decoder attends to the image features within and around the box and produces a mask.

This is different from semantic segmentation (which assigns every pixel a class label). SAM 2 produces instance masks -- one mask per prompted object, with no class label attached.

---

## How a box becomes a pixel mask

SAM 2 uses a two-part architecture:

**Image encoder:** a Hiera transformer (hierarchical vision transformer) that processes the image into multi-scale feature maps. This runs once per image regardless of how many prompts you give.

**Prompt encoder + mask decoder:** the bounding box is encoded as a pair of special tokens (top-left corner, bottom-right corner). These tokens attend to the image features via cross-attention. A lightweight upsampling decoder then produces the mask at the original image resolution.

The decoder outputs three candidate masks per prompt (`multimask_output=True`). Each mask has a quality score. The system takes the highest-scoring mask.

```python
masks, scores, _ = predictor.predict(
    point_coords=None,
    point_labels=None,
    box=box_array[None],   # shape (1, 4), SAM 2 expects a batch dimension
    multimask_output=True,
)
best = int(np.argmax(scores))
mask = masks[best].astype(bool)
```

**Common bug:** passing `box` as shape `(4,)` instead of `(1, 4)`. SAM 2 silently accepts the wrong shape but produces a degenerate mask that covers the entire image or nothing. Always add `[None]` or `np.newaxis` to make it `(1, 4)`.

---

## The memory mechanism

SAM 2 introduced a memory bank for video. When processing a video frame, the model can look at the segmentation it produced for previous frames and use those as soft context. This allows the mask to track the object even as it moves, rotates, or is temporarily occluded.

For single-image segmentation (`SAM2ImagePredictor`), the memory bank is not used. For video (`build_sam2_video_predictor`), the memory bank propagates the mask forward and backward through the frame sequence. Chapter 7 covers this in detail.

---

## Full annotated walkthrough of `src/segment.py`

```python
SAM2_CHECKPOINT = "weights/sam2/sam2.1_hiera_large.pt"
SAM2_CONFIG     = "configs/sam2.1/sam2.1_hiera_l"
```

The config string is a path relative to where SAM 2 was installed, not an absolute path. The `sam2.1_hiera_l` suffix means the Large model variant. There are also Base (`b`) and Small (`s`) variants -- the Large gives the best mask quality.

```python
def load_sam():
    predictor = SAM2ImagePredictor(
        build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
    )
    return predictor
```

`build_sam2` constructs the model from the config and loads the checkpoint. `SAM2ImagePredictor` wraps it with the image-mode API.

```python
def segment_from_box(predictor, image_rgb, box):
    with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        predictor.set_image(image_rgb)
```

`set_image` runs the image encoder. This is the expensive step (~1.5 seconds). The features are cached; subsequent calls to `predict` with different prompts on the same image are fast.

```python
        box_array = np.array(box, dtype=np.float32)
        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box_array[None],
            multimask_output=True,
        )
```

`torch.autocast` uses bfloat16 for the forward pass. This halves memory usage and speeds up inference on Ampere+ GPUs with no quality loss. Do not use `float16` on this model -- the Hiera encoder has activations that go out of range and produce NaN masks.

```python
    best = int(np.argmax(scores))
    mask = masks[best].astype(bool)
    return {"mask": mask, "score": float(scores[best]), "box": box}
```

`masks` has shape `(3, H, W)`. The three candidates correspond to whole-object, part, and sub-part interpretations of the same prompt. For grasping you almost always want the whole-object mask (highest score).

---

## How to run

```bash
python -m src.segment demo/images/apple.jpg "apple"
```

Expected output:

```
Grounded-DINO loaded on cuda
apple  score=0.972  box=[312, 198, 589, 467]

SAM 2 loaded on cuda
Mask score:  0.996
Mask pixels: 162540 / 2073600
Coverage:    7.8%
Saved: demo/outputs/day02_mask.jpg
```

---

## What to expect

- Mask score above 0.95 means the mask is clean and complete.
- Scores between 0.85 and 0.95 usually indicate partial occlusion or an unusual object shape. The mask is still usable.
- Scores below 0.80 indicate the model is uncertain. Inspect the mask visually.
- For the apple at this distance, coverage is about 7-14% depending on image resolution. If coverage is above 40%, the box was probably too large and captured background.
- Transparent objects (glass, clear film): SAM 2 segments the visible boundary but the interior may be hollow or contain background pixels. The resulting point cloud will be a shell, not a solid. This still works for grasping as long as you use the centroid, not individual surface points.

---

## Summary

- SAM 2 takes a bounding box prompt and produces a pixel-precise binary mask via a Hiera image encoder and a cross-attention mask decoder.
- Pass `box=box_array[None]` to add the required batch dimension.
- Use `torch.autocast(dtype=torch.bfloat16)`, not float16.
- Three candidate masks are produced; take the one with the highest score.
- The memory mechanism is used only in video mode; Chapter 7 covers it.

---

[Prev: Chapter 1 -- Detection](01_detection.md) | [Next: Chapter 3 -- Depth](03_depth.md)
