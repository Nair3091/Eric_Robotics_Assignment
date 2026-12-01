# Object Detection + Distance Estimation for Robotics Navigation

Detects cones, barriers and stop signs, estimates each object's distance from the camera
using pinhole geometry, and compares ways of running the model on limited hardware.

## 1. Dataset (and why not BDD100K)

BDD100K's detection labels are pedestrian, rider, car, truck, bus, train, motorcycle,
bicycle, traffic light and traffic sign. It has no cone class, no barrier class, and stop
signs are lumped into a generic "traffic sign", so BDD100K alone cannot do this task.

Sources used (merged into 3 classes: `0 cone`, `1 barrier`, `2 stop_sign`):

- **nuImages** (nuScenes 2D): `movable_object.trafficcone` and `movable_object.barrier`,
  official train/val split. Randomly capped to 8,000 train and 1,500 val images.
  It also provides per-camera intrinsics (real focal lengths) used for distance.
- **COCO 2017**: `stop sign` images only.

Train set: 9,584 images (8,000 nuImages + 1,584 COCO) with 24,624 cone, 25,211 barrier and
1,794 stop-sign boxes. Validation set: 1,719 images (1,500 nuImages + 219 COCO) with 4,706
cone, 5,111 barrier and 264 stop-sign boxes.

Known limitations:
- **Label noise.** nuImages frames do not label stop signs, and COCO images do not label
  cones or barriers, so each source teaches the model that the other's classes are
  background. This probably costs some recall.
- **Class imbalance.** Stop signs are 3.5% of training boxes (1,794 of 51,629).
- **Stop-sign validation is COCO-only** (219 images), so its mAP does not measure stop signs
  in driving footage.
- nuImages sweeps are unlabeled and are not used for training.

## 2. Detection

Transfer learning: Ultralytics YOLOv8 pretrained on COCO, fine-tuned 30 epochs at 640 px
(batch 16) on an RTX 3070 Ti Laptop GPU.

| Model | Params | GFLOPs | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8s | 11.1M | 28.4 | 0.792 | 0.540 |
| YOLOv8n | 3.1M | 8.6 | 0.750 | 0.503 |

Per class (YOLOv8s, mAP50): cone 0.800, barrier 0.732, stop sign 0.843.

These are end-of-training validation numbers. The benchmark rows in section 4 are
re-validated at batch 1 and differ by up to 0.001.

## 3. Distance estimation

Pinhole model (similar triangles), per detected box:

    d = f_px * H_real / h_px

`f_px` is the camera's focal length in pixels (`fy` from nuImages calibration), `H_real`
the assumed real height, and `h_px` the box height in pixels.
Example: f_px = 1000, cone H = 0.70 m, box 140 px gives d = 1000 * 0.70 / 140 = 5.0 m.

Assumed real heights: cone 0.70 m, stop-sign face 0.75 m, barrier 1.0 m. These are
approximations; real objects vary in size, which directly scales the distance error.

For cones and barriers whose box is cut off at the top of the image, the box height
under-measures the object, so a ground-plane estimate is used instead:

    d = f_px * h_cam / (y_bottom - c_y)

with an assumed camera height `h_cam` = 1.5 m. This assumes a roughly level camera and an
object standing on flat ground.

Focal lengths differ by camera: e.g. about 1270 px for front cameras and about 868 px for
the CAM_BACK frames checked, so intrinsics are read per image. Images without intrinsics
(COCO) use an assumed 65 degree horizontal FOV, so their distances are only plausible
estimates.

No ground-truth distances are available in nuImages, so distances were checked by hand.
Worked example (CAM_BACK frame, fy = 868.17 px): a detected barrier with a 52 px tall box
gives d = 868.17 * 1.0 / 52 = 16.7 m, which matches the printed label. Distance error grows
for small boxes: one pixel of box height is worth about 1.8 m at a 22 px box (39 m away) but
about 0.3 m at a 52 px box (17 m away), because d is inversely proportional to box height.

Visual check on 12 nuImages val frames: boxes sat on the objects, and within each image
nearer objects received smaller distances than farther ones. This does not measure
accuracy; it only confirms the labels follow the formula and are ordered sensibly.

Annotated output looks like `Cone, 5.0m` (see `results/examples/`).

## 4. Edge optimization

Batch 1, 200 nuImages val frames spread across the val set, end to end (resize + inference +
NMS), after warm-up. mAP is computed on the full 1,719-image val set.
CPU: Ryzen 7 6800H (no AVX-512/VNNI). GPU: RTX 3070 Ti Laptop.

| Run | Device | ms/img | FPS | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| s_fp32_gpu | GPU | 7.06 | 141.6 | 0.791 | 0.541 |
| s_fp16_gpu | GPU | 7.49 | 133.5 | 0.792 | 0.540 |
| s_fp32_cpu | CPU | 42.80 | 23.4 | 0.791 | 0.542 |
| n_fp32_gpu | GPU | 7.17 | 139.5 | 0.750 | 0.504 |
| n_fp32_cpu | CPU | 20.90 | 47.9 | 0.750 | 0.505 |
| s_onnx_fp32_cpu | CPU | 61.62 | 16.2 | 0.793 | 0.543 |
| s_onnx_int8_cpu_v2 | CPU | 59.69 | 16.8 | 0.782 | 0.528 |
| s_pruned30_gpu | GPU | 7.47 | 133.8 | 0.790 | 0.541 |
| s_pruned30_cpu | CPU | 44.75 | 22.3 | 0.790 | 0.541 |

`s` = YOLOv8s, `n` = YOLOv8n. Rows without `onnx` run in PyTorch.

Findings:
- **Lighter backbone helps on CPU:** YOLOv8n runs 2.05x faster than YOLOv8s (47.9 vs 23.4 FPS)
  for 0.041 lower mAP50.
- **GPU:** neither FP16 nor the smaller model gave a speedup at batch 1 (about 134 to 142
  FPS for all three). Likely the pipeline is limited by per-frame overhead, not arithmetic;
  this was not profiled.
- **ONNX Runtime was slower than PyTorch on this CPU** (16.2 vs 23.4 FPS).
- **INT8 (ONNX Runtime static quantization, 200 calibration images from the train split):**
  mAP50 0.793 to 0.782, only about 1.04x faster than ONNX FP32 (16.8 vs 16.2 FPS) and slower
  than PyTorch FP32. A CPU without VNNI is a plausible reason for the small gain.
  Comparing annotated frames by eye, distances differed by about 0.3 m between INT8 and FP32,
  with no significant visible difference in detections.
- **Quantization pitfall:** the first INT8 model scored mAP 0.000 and is not in the table.
  The YOLO output tensor joins box coordinates (0 to 640) and class scores (0 to 1), so one
  quantization scale rounded every score to zero. Excluding the detection head's decoding
  tail (24 nodes) from quantization fixed it.
- **Pruning (global unstructured L1, 30% of conv weights zeroed, no fine-tuning):** mAP50
  0.791 to 0.790 and mAP50-95 unchanged at 0.541, but no speedup: 133.8 vs 141.6 FPS on GPU
  and 22.3 vs 23.4 FPS on CPU. The zeros are stored in dense tensors, so the same
  multiplications still run and the parameter count stays at 11.1M. A real speedup would
  need structured pruning or sparse kernels.

## Extra credit: disparity-depth relation (epipolar geometry)

Two identical, rectified cameras with focal length f (pixels), separated by baseline B along
the x axis. A point (X, Y, Z) in the left camera frame projects to

    x_left  = f * X / Z
    x_right = f * (X - B) / Z

The disparity is the difference:

    d = x_left - x_right = f * B / Z      so      Z = f * B / d

Rectification makes the epipolar lines horizontal, so matching a point only needs a search
along the same image row. Without rectification the constraint is x_right^T F x_left = 0,
with F the fundamental matrix.

Example: f = 1000 px, B = 0.12 m, d = 24 px gives Z = 1000 * 0.12 / 24 = 5.0 m.

Depth error from a disparity error: |dZ/dd| = f * B / d^2 = Z^2 / (f * B). At Z = 5 m with
f * B = 120 this is 25 / 120 = 0.21 m per pixel of disparity, and it grows with Z squared,
so stereo is accurate up close and poor far away.

Not run on data: nuImages provides single-camera images (as far as I know, no calibrated
stereo pairs), so this is a derivation only. The monocular pinhole method in section 3 is
what the pipeline uses.

## Extra credit: optical flow tracking of cones

Lucas-Kanade (OpenCV pyramidal LK, 31 px window, 4 pyramid levels) on consecutive
nuImages sweep frames, which are unlabeled but 0.5 s apart (checked from file timestamps).
For each cone detected by YOLOv8s in frame t, corner points inside its box are tracked to
frame t+1, points failing a forward-backward check (error above 2 px) are dropped, and the
box is shifted by the median point displacement. It is shifted only, not rescaled.

Result on 10 consecutive pairs from one scene (log n008-2018-09-18-14-18-33-0400, CAM_FRONT,
chosen automatically as the group with the most detections in its first frame):
46 cones detected in the first frames, 31 tracked, and 24 of those 31 (77%) overlap a
detection in the next frame (IoU 0.3 or more; median IoU of matches 0.73). Median flow was
28.5 px per 0.5 s.

Caveats: "matched" measures agreement with the detector, not accuracy against ground truth,
since sweeps have no labels. An unmatched track may be a tracking error or a missed
detection in the next frame; these were not separated. Only one scene was tested, and it was
selected for having many cones, so this is a demonstration, not a benchmark. Images with
detections in orange, tracked boxes in green and the shift as a red arrow are in
`results/optical_flow/`. In 10 images I looked at the green boxes sat on cones.

Not done: the extra-credit item (homography).

## 5. Reproduce

Run from the repo root in a Python 3.12 venv (`uv pip install -r requirements.txt`; the
`torch` line may need adjusting for your CUDA build).

    python src/prepare_coco_stop.py --max-train 0
    python src/prepare_nuimages.py
    python src/merge_data.py
    yolo detect train model=yolov8s.pt data=configs/data.yaml epochs=30 imgsz=640 batch=16 device=0 project=runs name=baseline_s
    yolo detect train model=yolov8n.pt data=configs/data.yaml epochs=30 imgsz=640 batch=16 device=0 project=runs name=baseline_n
    yolo export model=<s weights>.pt format=onnx imgsz=640 opset=17
    python src/quantize_onnx.py --src <s weights>.onnx --dst <int8 output>.onnx
    python src/list_sweeps.py
    python src/track_flow.py
    python src/prune.py --src <s weights>.pt --dst <pruned output>.pt --amount 0.3
    python src/annotate.py --weights <weights> --source <images> --out <dir>
    python src/benchmark.py --model <weights> --label <name> --device 0 --map
    python src/make_table.py

`prepare_nuimages.py` expects the nuImages metadata in `nuimages-v1.0-all-metadata/` and the
samples in `nuimages-v1.0-all-samples/` (override with `--meta-root` and `--img-root`).

Datasets, weights and training runs are not committed. nuImages needs a free registration
at nuscenes.org and has its own license terms.