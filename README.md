# Cone / Barrier / Stop-Sign Detection with Distance Estimation

YOLOv8 detector finetuned on NUImages and COCO dataset, ran on CPU AND GPU for benchmarking and comparision.

![Annotated detections (left: YOLOv8s FP32, right: YOLOv8s INT8)](results/examples/nu_n013-2018-08-02-15-07-28+0800__CAM_BACK_RIGHT__1533194062178054.jpg)

## Results at a glance

- **Detection:** YOLOv8s reaches mAP50 0.792 / mAP50-95 0.540 on 3 classes.
- **Distance:** `d = f_px * H_real / h_px`, using each camera's real intrinsics.
- **Edge:** YOLOv8n is 2.05x faster on CPU (47.9 vs 23.4 FPS) for 0.041 lower mAP50. INT8
  and pruning did not speed up this CPU/GPU.
- **Extras:** disparity-depth derivation, and Lucas-Kanade cone tracking on sweep frames.

## 1. Data
- BD100K does not contain cone/barrier classes. 
- Signs are lumped into "traffic sign". Sources (merged to `0 cone`, `1 barrier`, `2 stop_sign`):
### To overcome these issues I used:
- **nuImages**: `trafficcone` and `barrier`, official train/val split, randomly capped to
  8,000 train and 1,500 val images. Provides per-camera intrinsics.
- **COCO 2017**: `stop sign` images.

Train: 9,584 images (24,624 cone, 25,211 barrier, 1,794 stop-sign boxes).
Val: 1,719 images (4,706 cone, 5,111 barrier, 264 stop-sign boxes).

Limitations:
- **Label noise:** nuImages does not label stop signs and COCO does not label cones or
  barriers, so each source teaches the model that the other's classes are background.
- **Imbalance:** stop signs are 3.5% of training boxes (1,794 of 51,629).

## 2. Detection

YOLOv8 (COCO-pretrained), fine-tuned 30 epochs:

| Model | Params | GFLOPs | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8s | 11.1M | 28.4 | 0.792 | 0.540 |
| YOLOv8n | 3.1M | 8.6 | 0.750 | 0.503 |

YOLOv8s per class (mAP50): cone 0.800, barrier 0.732, stop sign 0.843.

## 3. Distance estimation

    d = f_px * H_real / h_px

`f_px` is `fy` from the nuImages calibration, `H_real` an assumed real height (cone 0.70 m,
stop sign 0.75 m, barrier 1.0 m), `h_px` the box height in pixels.

Worked example (CAM_BACK frame, fy = 868.17 px): a barrier with a 52 px box gives
868.17 * 1.0 / 52 = 16.7 m, matching the printed label. Error grows for small boxes: one pixel
of box height is worth about 1.8 m at a 22 px box (39 m away) but about 0.3 m at 52 px (17 m).

Focal length differs by camera (about 1270 px front, 868 px for the CAM_BACK frames checked),
so intrinsics are read per image. COCO images have none and use an assumed 65 degree FOV.
For a cone or barrier cut off at the top of the image, a ground-plane fallback
`d = f_px * h_cam / (y_bottom - c_y)` with an assumed `h_cam` = 1.5 m is used.

There are no ground-truth distances in nuImages, so distances were verified only by
recomputing labels by hand and checking that nearer objects get smaller values.

## 4. Edge optimization

Batch 1, 200 val frames, end to end (resize + inference + NMS). CPU: Ryzen 7 6800H (no
AVX-512/VNNI). GPU: RTX 3070 Ti Laptop. `s` = YOLOv8s, `n` = YOLOv8n.

| Run | Device | ms/img | FPS | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| s_fp32_gpu | GPU | 7.06 | 141.6 | 0.791 | 0.541 |
| s_fp16_gpu | GPU | 7.49 | 133.5 | 0.792 | 0.540 |
| n_fp32_gpu | GPU | 7.17 | 139.5 | 0.750 | 0.504 |
| s_pruned30_gpu | GPU | 7.47 | 133.8 | 0.790 | 0.541 |
| s_fp32_cpu | CPU | 42.80 | 23.4 | 0.791 | 0.542 |
| n_fp32_cpu | CPU | 20.90 | 47.9 | 0.750 | 0.505 |
| s_pruned30_cpu | CPU | 44.75 | 22.3 | 0.790 | 0.541 |
| s_onnx_fp32_cpu | CPU | 61.62 | 16.2 | 0.793 | 0.543 |
| s_onnx_int8_cpu_v2 | CPU | 59.69 | 16.8 | 0.782 | 0.528 |

- **Lighter backbone helps on CPU:** `n` is 2.05x faster than `s` for 0.041 lower mAP50.
- **GPU:** FP16 and `n` gave no speedup at batch 1 (about 134 to 142 FPS).
- **ONNX Runtime was slower than PyTorch on this CPU** (16.2 vs 23.4 FPS).
- **INT8** (ONNX Runtime static quantization, 200 train images for calibration): mAP50 0.793
  to 0.782, only 1.04x faster than ONNX FP32. 
  Annotated distances differed by about 0.3 m between INT8 and FP32 on sample frames.
- **Quantization pitfall:** my first INT8 model scored mAP 0.000 (not in the table). The
output tensor holds both box coordinates (0 to 640) and class scores (0 to 1). One shared
scale was used for both, so every score got rounded to zero. Keeping the last 24 nodes of
the head in FP32 fixed it.
- **Pruning** (global unstructured L1, 30% of conv weights, no fine-tuning): accuracy stayed
the same, but speed didn't improve (133.8 vs 141.6 FPS GPU, 22.3 vs 23.4 CPU). The pruned
weights are just set to zero, and the model still multiplies by them. A real speedup
would need structured pruning or sparse kernels.

## 5. Extra credit

- **Disparity-depth relation.** For rectified cameras with focal length f (px) and baseline B,
a point projects to `x_left = f*X/Z` and `x_right = f*(X-B)/Z`, so disparity
`d = x_left - x_right = f*B/Z` and `Z = f*B/d`. Example: f = 1000 px, B = 0.12 m, d = 24 px
gives Z = 1000 * 0.12 / 24 = 5.0 m. Depth error is `Z^2 / (f*B)` per pixel of disparity
(25 / 120 = 0.21 m at Z = 5 m), growing with Z squared. Derivation only: nuImages has no
calibrated stereo pairs as far as I know.

- **Optical flow tracking.** I used OpenCV's Lucas-Kanade optical flow (31 px window, 4 pyramid levels, forward-
backward check) on unlabeled nuImages sweep frames taken 0.5 s apart. For each cone that
YOLOv8s detects, I pick corner points inside its box and follow them into the next frame.
The box then moves by the median of those points' movement. Across 10 consecutive frame
pairs from one scene, 46 cones were detected and 31 could be tracked. Of those 31, 24 (77%)
lined up with a detection in the next frame (IoU of at least 0.3; median IoU 0.73, median
movement 28.5 px). This only shows that tracking agrees with the detector, not that it
matches the true positions, and it was tested on just one scene.

![Cone tracking: orange = detections in next frame, green = tracked box](results/optical_flow/n008-2018-09-18-14-18-33-0400__CAM_FRONT__pair00.jpg)
![Cone tracking, second pair](results/optical_flow/n008-2018-09-18-14-18-33-0400__CAM_FRONT__pair06.jpg)

Not done: homography.

## 6. More examples (left: YOLOv8s FP32, right: INT8)

![Front camera](results/examples/compare_2.jpg)
![Front-right camera](results/examples/compare_3.jpg)

## 7. Reproduce

Python 3.12 venv, repo root: `uv pip install -r requirements.txt` (pins CUDA 13 libraries for
torch on Linux with an NVIDIA GPU; elsewhere install torch for your platform first).

    python src/prepare_coco_stop.py --max-train 0
    python src/prepare_nuimages.py      # nuImages metadata/samples folders, see --help
    python src/merge_data.py
    yolo detect train model=yolov8s.pt data=configs/data.yaml epochs=30 imgsz=640 batch=16 device=0 project=runs name=baseline_s
    yolo export model=<s weights>.pt format=onnx imgsz=640 opset=17
    python src/quantize_onnx.py --src <s>.onnx --dst <int8>.onnx
    python src/prune.py --src <s weights>.pt --dst <pruned>.pt --amount 0.3
    python src/annotate.py --weights <weights> --source <images> --out <dir>
    python src/benchmark.py --model <weights> --label <name> --device 0 --map
    python src/list_sweeps.py && python src/track_flow.py

Datasets, weights and runs are not committed. nuImages needs a free registration at
nuscenes.org and has its own license terms.

## 8. Contact Section
- Name: Dhruv Nair
- Phone Number: 9958823091
- Email ID: dhruvnair3091@gmail.com