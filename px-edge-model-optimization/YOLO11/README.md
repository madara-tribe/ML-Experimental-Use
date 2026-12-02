# YOLO11 PX System

## Structure
```
yolo11/
├── training/          Training scripts & config
├── convert/           ONNX export scripts
│   └── export_onnx.py
├── inference/         Benchmark scripts
│   └── benchmark.py
├── doc/               Results, graphs, documents
│   ├── visualize_benchmark.py
│   ├── yolo11_benchmark.csv
│   └── *.png
└── notebook/          Jupyter notebooks
    └── YOLO11_benchmark.ipynb
```

## Quick Start

```bash
# 1. Export
python convert/export_onnx.py --pt weights/best.pt --out weights/

# 2. Benchmark
python inference/benchmark.py \
    --fp32 weights/best.onnx --fp16 weights/best_fp16.onnx \
    --int8 weights/best_int8.onnx --pt weights/best.pt \
    --img data/test.jpg --out doc/yolo11_benchmark.csv

# 3. Plot
python doc/visualize_benchmark.py --csv doc/yolo11_benchmark.csv --out doc/
```
