# RT-DETR PX System

## Structure
```
rtdetr/
├── training/          Training scripts & config
├── convert/           ONNX export scripts
│   └── export_onnx.py
├── inference/         Benchmark scripts
│   └── benchmark.py
├── doc/               Results, graphs, documents
│   ├── visualize_benchmark.py
│   ├── rtdetr_benchmark.csv
│   └── *.png
└── notebook/          Jupyter notebooks
    └── RTDETR_benchmark.ipynb
```

## Quick Start (run from rtdetrv2_pytorch root)

```bash
# 1. Export
python convert/export_onnx.py \
    --config configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml \
    --resume output/rtdetrv2_r18vd_llvip/best.pth \
    --out    output/rtdetrv2_r18vd_llvip/

# 2. Benchmark
python inference/benchmark.py \
    --fp32   output/rtdetrv2_r18vd_llvip/model_fp32.onnx \
    --int8   output/rtdetrv2_r18vd_llvip/model_int8.onnx \
    --config configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml \
    --ckpt   output/rtdetrv2_r18vd_llvip/best.pth \
    --img    /path/to/test.jpg \
    --out    doc/rtdetr_benchmark.csv

# 3. Plot
python doc/visualize_benchmark.py \
    --csv doc/rtdetr_benchmark.csv --out doc/
```

## Known Limitations
| Technique | Status | Reason |
|-----------|--------|--------|
| FP16 ONNX | N/A | Postprocessor Cast nodes cause type errors |
| INT8 ORT  | CPU only | ORT INT8 has no GPU support |
| TensorRT FP16/INT8 | Phase 3 | Requires Jetson migration |
