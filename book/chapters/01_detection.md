# Chapter 1: Zero-Shot Detection with Grounded-DINO

Classical object detectors are closed-vocabulary. Give YOLO an image; it outputs bounding boxes for the 80 COCO categories it was trained on. If your object is not in those 80 categories, it returns nothing.

Grounded-DINO is open-vocabulary. Give it any text phrase; it finds the matching region. No prior training on that category is required. This chapter explains why that works and how to use it reliably.

---

## The architecture in one paragraph

Grounded-DINO is built on DINO (Detection TRansformer with Improved deNoising), a DETR-style detector that uses a transformer encoder-decoder to predict bounding boxes without anchor proposals. Grounded-DINO adds a BERT text encoder and inserts cross-attention layers between the vision and language streams at multiple depths. Each cross-attention layer lets image patch tokens query the token embeddings of your text prompt. Patches that are semantically close to a token produce high attention weights; those regions become box candidates.

The result is that "apple" in your prompt creates attention patterns that overlap with the red spherical region in the image, even if the model has never been explicitly trained to label apples. The concept was learned from the massive language pre-training of BERT, carried into the vision stream by cross-attention.

![Cross-attention mechanism](../assets/ch01_cross_attention.svg)

---

## The period separator

When you want to detect multiple objects in one forward pass, separate the labels with a period and a space:

```python
prompt = "apple . can . packet"
```

This is not punctuation -- it is a tokenizer signal. Grounded-DINO splits the text at periods to identify individual query concepts. Without the period, "apple can packet" is parsed as a single noun phrase. With periods, it generates one set of region proposals per label.

If you omit the space around the period, tokenization breaks in some BERT vocab configurations. Always use `" . "`.

---

## Threshold tuning

Two thresholds control what gets returned:

```python
box_threshold  = 0.30   # minimum region confidence
text_threshold = 0.25   # minimum text alignment score
```

`box_threshold` is the detection confidence. Lower it to find objects that are partially occluded, at an unusual angle, or small in the frame. Lower too far and you get hallucinated boxes.

`text_threshold` is the cross-attention alignment score between the region and the text token. It filters out regions that match geometrically but not semantically.

For robotic grasping, start at `box_threshold=0.30`, `text_threshold=0.25`. If you get no detections for an object that is clearly in the frame, drop `box_threshold` to 0.20. If you get spurious detections for objects that are not there, raise it to 0.40.

**Common bug:** both thresholds must be satisfied. If `box_threshold` is high but `text_threshold` is low, you get few but noisier boxes. The safest regime is both above 0.25.

---

## The transformers version conflict

GroundingDINO was written for `transformers` 4.x. On `transformers` 5.x (which SAM 2 and Depth Anything V2 require), two methods changed signature.

**Patch 1** -- `bertwarper.py` line with `get_head_mask`:

```python
# before (breaks on transformers 5.x)
input_shape = input_ids.size()
extended_attention_mask = self.get_extended_attention_mask(
    attention_mask, input_shape, device
)
head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

# after
input_shape = input_ids.size()
extended_attention_mask = self.get_extended_attention_mask(
    attention_mask, input_shape
)
head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)
```

The `device` argument was removed from `get_extended_attention_mask` in transformers 5.0.

**Patch 2** -- CUDA extension not compiled. The multi-scale deformable attention op in `ms_deform_attn.py` tries to call `_C.ms_deform_attn_forward`, which requires a compiled C extension. If you did not run `pip install -e . --no-build-isolation`, that extension is missing.

Replace the call with the pure-Python fallback that ships in the same file:

```python
# in vendor/GroundingDINO/groundingdino/models/GroundingDINO/ms_deform_attn.py
# find the line:
output = _C.ms_deform_attn_forward(...)

# replace with:
output = multi_scale_deformable_attn_pytorch(...)
```

`multi_scale_deformable_attn_pytorch` is defined earlier in the same file. This is slower than the CUDA kernel (roughly 1.5x on the detection stage) but numerically identical and requires no compilation.

---

## Full annotated walkthrough of `src/detect.py`

```python
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # prevents a HuggingFace deadlock warning
```

```python
CONFIG_PATH  = "weights/GroundingDINO_SwinT_OGC.py"
WEIGHTS_PATH = "weights/groundingdino_swint_ogc.pth"
```

The config is the model architecture description (Swin-T backbone, feature pyramid sizes, etc.). The weights are the trained parameters. Both must match -- mixing configs and weights from different checkpoints produces silent garbage output.

```python
def load_detector():
    model = load_model(CONFIG_PATH, WEIGHTS_PATH)
    model = model.to(DEVICE)
    model.eval()
    return model
```

`load_model` is from `groundingdino.util.inference`. It reads the config, builds the model, loads the weights, and returns the module. Call this once and reuse the model object; loading takes ~4 seconds on a cold start.

```python
def detect(model, image_path, prompt, box_threshold=0.30, text_threshold=0.25):
    image_source, image_tensor = load_image(image_path)
```

`load_image` returns two things: the original image as a numpy RGB array (`image_source`) and a normalized tensor ready for the model (`image_tensor`). The tensor uses ImageNet normalization and is resized to 800x1333 internally.

```python
    with torch.no_grad():
        boxes, scores, labels = predict(
            model=model, image=image_tensor, caption=prompt,
            box_threshold=box_threshold, text_threshold=text_threshold, device=DEVICE,
        )
```

`predict` returns boxes in normalized `(cx, cy, w, h)` format where all values are in `[0, 1]` relative to image dimensions. This is not pixel coordinates.

```python
    for box in boxes:
        cx, cy, w, h = box.tolist()
        x1 = int((cx - w / 2) * image_w)
        y1 = int((cy - h / 2) * image_h)
        x2 = int((cx + w / 2) * image_w)
        y2 = int((cy + h / 2) * image_h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image_w, x2), min(image_h, y2)
```

Convert from normalized center-width-height to pixel corner format. The `max(0, ...)` and `min(image_w, ...)` clamps prevent boxes from going off the image edge, which happens when the object is near a border.

**Common bug:** forgetting the clamp. If you pass a box with `x1 < 0` to SAM 2, it silently clips or returns a malformed mask.

---

## How to run

```bash
# from the project root
python -m src.detect demo/images/apple.jpg "apple"
python -m src.detect demo/images/apple.jpg "apple . can . packet"
```

Expected output for the apple image:

```
Grounded-DINO loaded on cuda

Found 1 object(s):

  apple                score=0.972  box=[312, 198, 589, 467]

Best: apple  score=0.972  box=[312, 198, 589, 467]
```

The annotated image is saved to `demo/outputs/day01_detections.jpg`.

---

## What to expect

- Detection takes 4-5 seconds the first time (model load). Subsequent calls on the same loaded model take ~0.3 seconds.
- On common household objects the detection score is typically 0.85-0.98.
- Scores below 0.5 are unreliable. The box will roughly surround the object but will have wrong proportions.
- If the object is transparent (glass, clear bag), detection often works (the shape is still visible) but the score will be lower: 0.5-0.75.

---

## Summary

- Grounded-DINO uses language-image cross-attention to detect arbitrary text labels without class-specific training.
- The period separator splits multi-object prompts into independent concept queries.
- Two patches are required on transformers 5.x: remove the `device` argument from `get_extended_attention_mask`, and replace the CUDA multi-scale deformable attention with the pure-Python fallback.
- Output boxes are in normalized `(cx, cy, w, h)` and must be converted to pixel coordinates before passing to SAM 2.
- Start with `box_threshold=0.30`, `text_threshold=0.25`. Tune downward only when a real object is missed.

---

[Prev: Prologue](00_prologue.md) | [Next: Chapter 2 -- Segmentation](02_segmentation.md)
