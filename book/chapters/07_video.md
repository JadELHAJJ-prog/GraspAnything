# Chapter 7: Video Tracking with SAM 2

The single-image pipeline runs detection and segmentation on every frame independently. For video, this is wasteful and inconsistent: the detection score will vary frame to frame, and the mask may jump between adjacent frames.

SAM 2 has a video predictor that solves this. Prompt it once on the first frame; it propagates the mask through the entire video using a memory bank. This chapter explains how the memory bank works, how to use it from Python, and the design of `src/video_pipeline.py`.

---

## Image predictor vs video predictor

`SAM2ImagePredictor` processes one image at a time. Each call to `set_image` is independent. There is no memory of previous frames.

`build_sam2_video_predictor` builds a different object: a stateful predictor that maintains a memory bank. The memory bank is a dictionary from frame index to mask embeddings. When processing frame `t`, the model can attend to stored features from frames `t-1`, `t-2`, and so on.

```python
from sam2.build_sam import build_sam2_video_predictor

video_predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
```

The predictor expects video frames as JPEG files in a directory, numbered sequentially (e.g. `000000.jpg`, `000001.jpg`, ...). The pipeline extracts frames from the video file to a temporary directory before calling the predictor.

---

## Memory bank across frames

The memory bank stores:
- The mask logits for a set of "memory frames"
- The dense image features for those frames

When propagating forward to frame `t`, the model's decoder attends to the stored memory features in addition to the current frame's features. This allows the mask to track the object even when it is partially occluded or rotates, because the model can "remember" what the object looked like in earlier frames.

The memory is selective: not every frame is stored. The predictor stores the conditioning frame (the frame where you gave the box prompt) and a sliding window of recent frames. Frames that are very similar to stored frames contribute less to memory.

---

## Keyframe strategy

Detection runs only on frame 0. The box prompt from that detection initializes the SAM 2 state:

```python
state = video_predictor.init_state(video_path=work_dir)
video_predictor.reset_state(state)

box = np.array(top["box"], dtype=np.float32)
_, _, mask_logits = video_predictor.add_new_points_or_box(
    inference_state=state,
    frame_idx=0,
    obj_id=1,
    box=box,
)
```

`obj_id=1` is an arbitrary integer identifier for this object. If you want to track multiple objects simultaneously, give each a different `obj_id` and call `add_new_points_or_box` once per object.

Propagation then runs through all frames:

```python
masks = {}
for frame_idx, obj_ids, mask_logits in video_predictor.propagate_in_video(state):
    mask = (mask_logits[0, 0] > 0.0).cpu().numpy()
    masks[frame_idx] = mask
```

`mask_logits` has shape `(num_objects, 1, H, W)`. Threshold at 0.0 (the logit boundary) to get a binary mask. The `> 0.0` threshold is equivalent to `sigmoid(x) > 0.5`.

**Common bug:** indexing `mask_logits[0]` instead of `mask_logits[0, 0]`. The shape has a leading singleton dimension for the multi-mask output; if you drop the wrong axis you get shape `(1, H, W)` and the boolean operation produces the wrong result.

---

## Depth and grasp every N frames

Running depth estimation on every frame is expensive (~1.7 s per frame). For a 30fps video, that is 51 seconds per second of video. The practical solution is to run depth every `N` frames and reuse the last result:

```python
GRASP_EVERY_N = 10

grasp_cache = None

for i, frame_path in enumerate(frame_paths):
    mask = masks.get(i, np.zeros((H, W), dtype=bool))

    if i % GRASP_EVERY_N == 0 and mask.sum() > 100:
        depth_map = estimate_depth(depth_model, frame_rgb)
        stats     = depth_at_mask(depth_map, mask, ...)
        pcd       = mask_to_pointcloud(depth_map, mask, frame_rgb, scale_factor=stats["scale_factor"])
        if len(pcd.points) > 10:
            pcd       = filter_cloud(pcd)
            result    = estimate_normal(pcd)
            grasp     = compute_grasp_point(result["centroid"], result["normal"])
            grasp_cache = {
                "grasp_position": grasp["grasp_position"].tolist(),
                "approach_vector": grasp["approach_vector"].tolist(),
                "quaternion": grasp["quaternion"].tolist(),
                "depth_m": stats["metric_estimate"],
            }
```

`mask.sum() > 100` skips grasp computation when the propagated mask is too small or empty. This happens when the object moves out of frame or is fully occluded.

`grasp_cache` holds the most recently computed grasp. Every frame that is not a keyframe displays this cached value. The grasp pose is drawn on every frame, updating every 10 frames.

---

## Full annotated walkthrough of `src/video_pipeline.py`

```python
def extract_frames(video_path, work_dir):
    pathlib.Path(work_dir).mkdir(parents=True, exist_ok=True)
    cap   = cv2.VideoCapture(video_path)
    paths = []
    idx   = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        p = f"{work_dir}/{idx:06d}.jpg"
        cv2.imwrite(p, frame)
        paths.append(p)
        idx += 1
    cap.release()
    return paths
```

`{idx:06d}` zero-pads to 6 digits. SAM 2's video predictor sorts frames lexicographically; without padding, frame `10.jpg` would sort before `9.jpg`.

```python
cap  = cv2.VideoCapture(video_path)
fps  = cap.get(cv2.CAP_PROP_FPS)
W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
```

Read metadata before opening the video for frame extraction. `CAP_PROP_FPS` is needed for the output writer and the frame timestamp overlay. `W` and `H` are needed for the output writer and for initializing empty mask arrays.

```python
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
```

`mp4v` produces an H.264-compatible MP4. Use `avc1` on macOS if `mp4v` produces a file that QuickTime refuses to play.

---

## How to run

```bash
python -m src.video_pipeline demo/images/apple_video.mp4 "apple"
```

Expected output:

```
Video: 1920x1080 @ 30.0fps
Extracted 90 frames to demo/outputs/frames

Stage 1: Detection on frame 0...
  apple  score=0.972  box=[312, 198, 589, 467]

Stage 2: SAM 2 video propagation...
  Propagated masks for 90 frames

Stage 3: Depth + grasp every 10 frames...
Stage 4: Writing output video...
  Frame 0/90
  Frame 30/90
  Frame 60/90

Done. Total time: 38.2s
Saved: demo/outputs/output_video.mp4
```

The output video overlays the green mask, mask contour, frame counter, and the current cached grasp pose on every frame.

---

## Summary

- `build_sam2_video_predictor` creates a stateful predictor with a memory bank; the image predictor (`SAM2ImagePredictor`) has no memory.
- Prompt on frame 0 with the detection box; `propagate_in_video` fills a frame-indexed mask dict.
- Index mask logits as `mask_logits[0, 0]` (objects, candidates, H, W); threshold at 0.0 for the binary mask.
- Run depth and grasp every `N=10` frames; cache the last result for intermediate frames.
- Frame filenames must be zero-padded so they sort correctly.

---

[Prev: Chapter 6 -- Pipeline](06_pipeline.md) | [Next: Chapter 8 -- Grasp Refinement](08_grasp_refine.md)
