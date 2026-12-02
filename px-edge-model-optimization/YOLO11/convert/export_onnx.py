"""
convert/export_onnx.py
Export a trained YOLO11 .pt model to FP32 / FP16 / INT8 ONNX formats.

Usage:
    python convert/export_onnx.py \
        --pt   runs/llvip/yolo11n_llvip_ir/weights/best.pt \
        --out  runs/llvip/yolo11n_llvip_ir/weights \
        --imgsz 640

Outputs:
    <out>/best.onnx          (FP32)
    <out>/best_fp16.onnx     (FP16)
    <out>/best_int8.onnx     (INT8 dynamic quantization)
"""

import argparse
import os
import shutil
from pathlib import Path


# ── FP32 export ──────────────────────────────────────────────────────
def export_fp32(pt_path: str, out_path: str, imgsz: int = 640) -> str:
    """Export YOLO11 .pt → FP32 ONNX."""
    if os.path.exists(out_path):
        print(f'[SKIP] FP32 already exists: {out_path}')
        return out_path

    from ultralytics import YOLO
    YOLO(pt_path).export(
        format='onnx',
        imgsz=imgsz,
        opset=12,
        simplify=True,
        dynamic=False,
    )
    default = pt_path.replace('.pt', '.onnx')
    if default != out_path:
        shutil.move(default, out_path)
    print(f'[Done] FP32 ONNX: {out_path}')
    return out_path


# ── FP16 export ──────────────────────────────────────────────────────
def export_fp16(pt_path: str, out_path: str, imgsz: int = 640) -> str:
    """
    Export YOLO11 .pt → FP16 ONNX (half=True).

    Note: Ultralytics keeps model I/O as float32.
    Input at inference must still be float32.
    Internal ops run in FP16 on GPU.
    """
    if os.path.exists(out_path):
        print(f'[SKIP] FP16 already exists: {out_path}')
        return out_path

    from ultralytics import YOLO
    YOLO(pt_path).export(
        format='onnx',
        imgsz=imgsz,
        half=True,
        opset=12,
        simplify=True,
        dynamic=False,
    )
    default = pt_path.replace('.pt', '.onnx')
    if default != out_path:
        shutil.move(default, out_path)
    print(f'[Done] FP16 ONNX: {out_path}')
    return out_path


# ── INT8 export (dynamic quantization) ───────────────────────────────
def export_int8(fp32_path: str, out_path: str) -> str:
    """
    ORT Dynamic Quantization: weights → INT8.
    Activations are quantized at runtime.
    CPU-only inference. Input must be float32.

    Note: On T4/Colab, INT8 ORT runs on CPU → ~150x slower than GPU FP32.
    For GPU INT8, use TensorRT (Jetson migration path).
    """
    if os.path.exists(out_path):
        print(f'[SKIP] INT8 already exists: {out_path}')
        return out_path

    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(
        model_input=fp32_path,
        model_output=out_path,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    print(f'[Done] INT8 ONNX: {out_path}')
    return out_path


# ── Main ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Export YOLO11 to ONNX variants')
    parser.add_argument('--pt',     required=True, help='Path to best.pt')
    parser.add_argument('--out',    required=True, help='Output directory')
    parser.add_argument('--imgsz',  type=int, default=640, help='Image size')
    parser.add_argument('--fp32',   action='store_true', default=True)
    parser.add_argument('--fp16',   action='store_true', default=True)
    parser.add_argument('--int8',   action='store_true', default=True)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem     = Path(args.pt).stem                        # e.g. 'best'
    fp32_out = str(out_dir / f'{stem}.onnx')
    fp16_out = str(out_dir / f'{stem}_fp16.onnx')
    int8_out = str(out_dir / f'{stem}_int8.onnx')

    print(f'\n[Export] {args.pt} → {args.out}/')

    if args.fp32:
        export_fp32(args.pt, fp32_out, args.imgsz)

    if args.fp16:
        export_fp16(args.pt, fp16_out, args.imgsz)

    if args.int8:
        if not os.path.exists(fp32_out):
            print('[ERROR] FP32 ONNX required for INT8 conversion. Run --fp32 first.')
        else:
            export_int8(fp32_out, int8_out)

    print('\n[Done] All exports complete.')
    for p in [fp32_out, fp16_out, int8_out]:
        if os.path.exists(p):
            size_mb = os.path.getsize(p) / 1e6
            print(f'  {Path(p).name:<25} {size_mb:.1f} MB')


if __name__ == '__main__':
    main()
