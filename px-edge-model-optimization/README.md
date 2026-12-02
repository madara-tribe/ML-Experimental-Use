# PX System - Detection Model Acceleration & Optimization

Experiment repository for accelerating and optimizing **YOLO11** and **RT-DETR** for use as the detection models in PX System.

This repository archives the inference-acceleration experiments, benchmark results, and reference documentation. It exists to preserve reusable configs, experiment code, benchmark results, and technique-level findings as a long-term asset, rather than as a live production codebase.

---

## Experiment Summary

Both detection models were fine-tuned on the **LLVIP** infrared pedestrian dataset for low-light / night-time detection, then benchmarked across several inference-acceleration techniques (ONNX export, FP16, INT8 PTQ, `torch.compile`, and — for RT-DETR — forced cuDNN SDPA attention) to measure GPU inference latency.

![YOLO11 vs RT-DETR latency comparison](./report/figures/latency_comparison.png)

- **YOLO11n**: FP16 ONNX gave the only meaningful GPU speedup (1.10×) among the techniques tried; ORT graph optimization and `torch.compile` were within noise for a model this small.
- **RT-DETRv2-R18vd**: FP16 ONNX export is currently unsupported (postprocessor dtype constraints); ORT optimization and `torch.compile` (with/without forced cuDNN SDPA) only reached ~1.0-1.04×.

---

## Detailed Results

For the full technique-by-technique breakdown (including CPU-only INT8 figures, per-technique notes, and the list of techniques planned for future evaluation), see:

- [`report/result_summary_en.md`](./report/result_summary_en.md) (English)
- [`report/result_summary_jp.md`](./report/result_summary_jp.md) (Japanese)

Reference material on the acceleration techniques themselves (evaluation matrix, applicability, how-to) is in [`doc/px_optimization_guide.pdf`](./doc/px_optimization_guide.pdf).
