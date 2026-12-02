# PX System Detection Model Acceleration - Result Summary

Summary of YOLO11 / RT-DETR inference acceleration experiments as of the Pattern-C (IR camera, night-time operation) completion milestone.

## 1. Overview

- **Models covered**: YOLO11n (fine-tuned on LLVIP infrared images), RT-DETRv2-R18vd (same)
- **Scope**: This document covers **inference latency comparisons only**. Accuracy (mAP) has already been confirmed to meet the Pattern-C requirements separately and is out of scope here.
- **Measurement conditions**: ONNX Runtime (GPU/CPU), PyTorch (GPU, torch.compile). Raw benchmark data is available under each model's `doc/*.csv`.

---

## 2. Techniques Tried & Results

### 2.1 YOLO11n

| Technique | Backend | Mean(ms) | p50(ms) | p95(ms) | Speedup | Notes |
|---|---|---|---|---|---|---|
| Baseline | ORT_FP32 (GPU) | 6.62 | 5.87 | 10.51 | 1.00× | Reference |
| ORT_Optimized | ORT_FP32 (GPU) | 6.70 | 5.89 | 8.92 | 0.99× | Graph optimization alone gives no meaningful gain |
| **FP16** | ORT_FP16 (GPU) | **6.00** | 5.43 | 7.80 | **1.10×** | Fastest of the techniques tried; accuracy impact reported as minor (see guide) |
| INT8 PTQ | ORT_INT8 (**CPU only**) | 979.04 | 843.99 | 1659.33 | 0.007× | Not comparable to GPU FP32 (CPU execution). Relevant as a reference for CPU-only environments such as the Pi5 |
| torch.compile | PyTorch (GPU) | 6.65 | 6.40 | 8.08 | 1.00× | Essentially no effect at this model size |

**Finding**: FP16 ONNX is currently the only technique with a consistent, meaningful gain on GPU (1.10×). torch.compile and ORT graph optimization fall within noise for a model this small. INT8 was measured CPU-only and serves a different purpose (Pi5/CPU deployment), not a like-for-like GPU comparison.

### 2.2 RT-DETRv2-R18vd

| Technique | Backend | Mean(ms) | p50(ms) | p95(ms) | Speedup | Notes |
|---|---|---|---|---|---|---|
| Baseline | ORT_FP32 (GPU) | 21.05 | 20.93 | 22.68 | 1.00× | Reference |
| ORT_Optimized | ORT_FP32 (GPU) | 20.50 | 20.33 | 21.61 | 1.03× | Minor improvement |
| FP16 | ORT_FP16 | — | — | — | N/A | **Not supported.** Postprocessor Cast nodes raise a dtype constraint error during export |
| INT8 PTQ | ORT_INT8 (**CPU only**) | 4697.34 | 4252.47 | 6078.36 | 0.004× | CPU-only measurement. Technical caveat: risk of accuracy degradation in attention layers |
| torch.compile | PyTorch (GPU) | 20.18 | 20.17 | 21.32 | 1.04× | Minor improvement |
| torch.compile + cuDNN SDPA | PyTorch (GPU) | 20.24 | 20.15 | 21.42 | 1.04× | Forcing cuDNN SDPA gives essentially no change over baseline |

**Finding**: RT-DETR's transformer-based postprocessor blocks FP16 ONNX export, and none of ONNX optimization, torch.compile, or cuDNN SDPA moved the needle beyond **~1.0-1.04×** on GPU. No meaningful GPU speedup has been achieved yet with the techniques tried; TensorRT (post-Jetson-migration) is the primary candidate for a real improvement.

---

## 3. Techniques to Try Next

Techniques listed in the reference guide (`doc/px_optimization_guide.pdf`) that have not yet been measured above, organized by the PX roadmap's phase structure.

### 3.1 YOLO11n

| Phase | Technique | Pi5 (CPU) | Jetson (GPU) | Why not yet tried / expected benefit |
|---|---|---|---|---|
| Phase 2 | OpenVINO | ◎ | △ | Not yet evaluated for Pi5 (ARM CPU); expected to directly improve CPU inference |
| Phase 2 | CPU NMS → GPU NMS | — | ○ | Postprocessing NMS currently runs on CPU via `cv2.dnn.NMSBoxes`; migration to `torchvision.ops.nms` on GPU not yet tested |
| Phase 3 | TensorRT FP16 | × | ◎ | Planned after Jetson migration; expected to give the largest speedup |
| Phase 3 | CUDA Graphs | × | ◎ | Applicable given fixed batch-size-1 inference, but not yet tested |
| Phase 4 | TensorRT INT8 | × | ◎ | Requires calibration data preparation post-migration |
| Phase 4 | Knowledge Distillation (RT-DETRv2 → YOLO11n) | △ | △ | Distilling RT-DETRv2 as teacher into YOLO11n as student not yet attempted; a long-term accuracy improvement path |
| Phase 4 | Pruning | △ | △ | To be considered as a final optimization step post-Jetson migration |
| Optional | INT4 quantization | — | △ | Not yet tested; to be evaluated together with accuracy impact after TensorRT migration |
| Optional | Triton kernels | — | △ | Potential future use for specific ops (e.g. IR camera preprocessing); low priority |

### 3.2 RT-DETRv2-R18vd

| Phase | Technique | Why not yet tried / expected benefit |
|---|---|---|
| Follow-up | Flash Attention (standalone) | The cuDNN SDPA test explicitly disabled Flash Attention (`enable_flash=False`), so its standalone effect has not been measured |
| Phase 2 | OpenVINO | Not yet attempted; requires dynamic axes configuration, but the existing ONNX export already supports dynamic_axes, so setup cost should be low |
| Phase 3 | TensorRT FP16 | Post-Jetson migration; the primary candidate since it sidesteps the ONNX FP16 export failure (expected 2-4×) |
| Phase 4 | TensorRT INT8 | Post-Jetson migration; needs verification of accuracy impact on attention layers |
| Phase 4 | Knowledge Distillation (teacher: RT-DETRv2) | Not yet attempted (paired with the YOLO11n entry above) |
| Phase 4 | Pruning | Not yet attempted; effect on the transformer architecture needs verification |
| Optional | INT4 quantization | Not yet tested |
| Optional | Triton kernels | Specialized attention kernels; low priority |

---

## 4. Summary

- On GPU, YOLO11n reaches 1.10× with FP16 ONNX, while RT-DETRv2 currently sits at ~1.0-1.04× regardless of technique.
- Phase 1 (FP16/ONNX/ORT optimization) is complete for both models. Phase 2 (OpenVINO, moving CPU-side postprocessing to GPU) is the next candidate.
- Any substantial speedup is expected to depend on Phase 3+ (TensorRT, post-Jetson-migration); optimization headroom in the current GPU/CPU environment is limited.
