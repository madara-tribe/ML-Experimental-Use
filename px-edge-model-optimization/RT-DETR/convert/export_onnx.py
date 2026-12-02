"""
convert/export_onnx.py  (RT-DETR)
Export a trained RT-DETR .pth checkpoint to FP32 / INT8 ONNX.

Usage:
    cd rtdetrv2_pytorch
    python convert/export_onnx.py \
        --config configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml \
        --resume output/rtdetrv2_r18vd_llvip/best.pth \
        --out    output/rtdetrv2_r18vd_llvip \
        --imgsz  640

Outputs:
    <out>/model_fp32.onnx     FP32 (model + postprocessor fused)
    <out>/model_int8.onnx     INT8 dynamic quantization (CPU-only)

Note on FP16:
    onnxconverter_common raises type errors on the postprocessor's
    Cast nodes (topological sort / float16 constraint).
    onnxruntime.transformers converter also fails for the same reason.
    FP16 acceleration for RT-DETR is best achieved via TensorRT
    on Jetson (Phase 3 roadmap).
"""

import argparse
import os
import sys
from pathlib import Path

# ── FP32 export ──────────────────────────────────────────────────────
def export_fp32(cfg_path: str, ckpt_path: str,
                out_path: str, imgsz: int = 640) -> str:
    """
    Export RT-DETR → FP32 ONNX.
    Uses tools/export_onnx.py logic inline.
    Model + postprocessor are fused into a single ONNX graph.
    Outputs: labels (1,300), boxes (1,300,4), scores (1,300).
    """
    if os.path.exists(out_path):
        print(f'[SKIP] FP32 already exists: {out_path}')
        return out_path

    import torch
    import torch.nn as nn
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.core import YAMLConfig, yaml_utils

    cfg = YAMLConfig(cfg_path)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt['ema']['module'] if 'ema' in ckpt else ckpt['model']
    cfg.model.load_state_dict(state)

    class FusedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model         = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            return self.postprocessor(outputs, orig_target_sizes)

    model = FusedModel()

    dummy_img  = torch.rand(1, 3, imgsz, imgsz)
    dummy_size = torch.tensor([[imgsz, imgsz]])
    _          = model(dummy_img, dummy_size)   # dry run

    torch.onnx.export(
        model,
        (dummy_img, dummy_size),
        out_path,
        input_names  = ['images', 'orig_target_sizes'],
        output_names = ['labels', 'boxes', 'scores'],
        dynamic_axes = {'images': {0: 'N'}, 'orig_target_sizes': {0: 'N'}},
        opset_version     = 16,
        do_constant_folding = True,
        verbose           = False,
    )

    # simplify
    try:
        import onnx
        import onnxsim
        m = onnx.load(out_path)
        m_sim, ok = onnxsim.simplify(
            out_path,
            input_shapes   = {'images': list(dummy_img.shape),
                              'orig_target_sizes': list(dummy_size.shape)},
            dynamic_input_shape = True,
        )
        if ok:
            onnx.save(m_sim, out_path)
    except Exception as e:
        print(f'[WARN] simplify failed: {e} (skipping)')

    import onnx
    onnx.checker.check_model(onnx.load(out_path))
    print(f'[Done] FP32 ONNX: {out_path}')
    return out_path


# ── INT8 export (dynamic quantization) ───────────────────────────────
def export_int8(fp32_path: str, out_path: str) -> str:
    """
    ORT Dynamic Quantization: weights → INT8.
    - CPU-only inference (ORT INT8 GPU not supported)
    - Attention layers may show minor accuracy degradation
    - For GPU INT8: use TensorRT on Jetson (Phase 3)
    """
    if os.path.exists(out_path):
        print(f'[SKIP] INT8 already exists: {out_path}')
        return out_path

    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(
        model_input  = fp32_path,
        model_output = out_path,
        weight_type  = QuantType.QInt8,
        per_channel  = False,
    )
    print(f'[Done] INT8 ONNX: {out_path}')
    return out_path


# ── Main ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Export RT-DETR to ONNX variants')
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-r', '--resume', required=True)
    parser.add_argument('--out',    required=True, help='Output directory')
    parser.add_argument('--imgsz',  type=int, default=640)
    parser.add_argument('--fp32',   action='store_true', default=True)
    parser.add_argument('--int8',   action='store_true', default=True)
    args = parser.parse_args()

    out_dir  = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_out = str(out_dir / 'model_fp32.onnx')
    int8_out = str(out_dir / 'model_int8.onnx')

    print(f'\n[Export] {args.resume} → {args.out}/')
    print(f'  Note: FP16 ONNX is not supported due to postprocessor type constraints.')
    print(f'        Use TensorRT FP16 on Jetson for FP16 acceleration.\n')

    if args.fp32:
        export_fp32(args.config, args.resume, fp32_out, args.imgsz)

    if args.int8:
        if not os.path.exists(fp32_out):
            print('[ERROR] FP32 ONNX required. Run --fp32 first.')
        else:
            export_int8(fp32_out, int8_out)

    print('\n[Done] Exports complete.')
    for p in [fp32_out, int8_out]:
        if os.path.exists(p):
            print(f'  {Path(p).name:<22} {os.path.getsize(p)/1e6:.1f} MB')


if __name__ == '__main__':
    main()
