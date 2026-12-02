"""
inference/benchmark.py
Measure ONNX inference latency for YOLO11 across optimization techniques
and output results to CSV.

Usage:
    python inference/benchmark.py \
        --fp32   weights/best.onnx \
        --fp16   weights/best_fp16.onnx \
        --int8   weights/best_int8.onnx \
        --pt     weights/best.pt \
        --img    path/to/test_image.jpg \
        --out    doc/yolo11_benchmark.csv \
        --warmup 10 \
        --runs   100
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import onnxruntime as ort


# ── Preprocessing ─────────────────────────────────────────────────────
def preprocess(img_path: str, imgsz: int = 640):
    """Letterbox resize → BGR→RGB → CHW → float32/255."""
    img = cv2.imread(img_path)
    assert img is not None, f'Cannot read image: {img_path}'
    h0, w0  = img.shape[:2]
    scale   = imgsz / max(h0, w0)
    nh, nw  = int(h0 * scale), int(w0 * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas  = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    pad_h, pad_w = (imgsz - nh) / 2, (imgsz - nw) / 2
    blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.
    meta = dict(h0=h0, w0=w0, scale=scale, pad_h=pad_h, pad_w=pad_w)
    return blob[np.newaxis], meta      # (1,3,H,W)


# ── Postprocessing ────────────────────────────────────────────────────
def postprocess(outputs, meta, conf_thr=0.25, iou_thr=0.45):
    """Decode YOLO11 ONNX output → list of {box, score} dicts."""
    pred = outputs[0]
    if pred.ndim == 3 and pred.shape[1] < pred.shape[2]:
        pred = pred[0].T
    else:
        pred = pred[0]
    cx, cy, w, h, sc = pred[:,0], pred[:,1], pred[:,2], pred[:,3], pred[:,4]
    mask = sc > conf_thr
    cx, cy, w, h, sc = cx[mask], cy[mask], w[mask], h[mask], sc[mask]
    s, ph, pw = meta['scale'], meta['pad_h'], meta['pad_w']
    x1 = (cx - w/2 - pw) / s;  y1 = (cy - h/2 - ph) / s
    x2 = (cx + w/2 - pw) / s;  y2 = (cy + h/2 - ph) / s
    boxes = np.stack([x1, y1, x2-x1, y2-y1], 1).tolist()
    idx   = cv2.dnn.NMSBoxes(boxes, sc.tolist(), conf_thr, iou_thr)
    idx   = idx.flatten() if len(idx) else []
    return [{'box': [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
             'score': float(sc[i])} for i in idx]


# ── ORT session factory ───────────────────────────────────────────────
def make_session(onnx_path: str, use_cuda: bool = True,
                 optimize: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if optimize:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    available = ort.get_available_providers()
    providers  = (['CUDAExecutionProvider', 'CPUExecutionProvider']
                  if use_cuda and 'CUDAExecutionProvider' in available
                  else ['CPUExecutionProvider'])
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
    print(f'  [{Path(onnx_path).name}] providers: {sess.get_providers()}')
    return sess


# ── Timer ─────────────────────────────────────────────────────────────
def measure(run_fn: Callable, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        run_fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_fn()
        times.append((time.perf_counter() - t0) * 1000)
    a = np.array(times)
    return dict(mean_ms=float(a.mean()), std_ms=float(a.std()),
                min_ms=float(a.min()),   max_ms=float(a.max()),
                p50_ms=float(np.percentile(a, 50)),
                p95_ms=float(np.percentile(a, 95)))


# ── CSV writer ────────────────────────────────────────────────────────
FIELDS = ['model','technique','backend','mean_ms','std_ms',
          'min_ms','max_ms','p50_ms','p95_ms','speedup_x','note','timestamp']

def _row(technique, backend, stats, baseline_mean, note=''):
    speedup = round(baseline_mean / stats['mean_ms'], 3) if baseline_mean else 1.0
    return {
        'model':      'YOLO11',
        'technique':  technique,
        'backend':    backend,
        'mean_ms':    round(stats['mean_ms'], 2),
        'std_ms':     round(stats['std_ms'],  2),
        'min_ms':     round(stats['min_ms'],  2),
        'max_ms':     round(stats['max_ms'],  2),
        'p50_ms':     round(stats['p50_ms'],  2),
        'p95_ms':     round(stats['p95_ms'],  2),
        'speedup_x':  speedup,
        'note':       note,
        'timestamp':  datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

def save_csv(results: list, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, '') for k in FIELDS})
    print(f'\n[CSV saved] {path}  ({len(results)} rows)')

def print_summary(results: list):
    print()
    print(f'{"Technique":<22} {"Backend":<15} {"Mean[ms]":>9} '
          f'{"p50[ms]":>8} {"p95[ms]":>8} {"Speedup":>8}')
    print('─' * 76)
    for r in results:
        print(f'{r["technique"]:<22} {r["backend"]:<15} '
              f'{r["mean_ms"]:>9.2f} {r["p50_ms"]:>8.2f} '
              f'{r["p95_ms"]:>8.2f} {r["speedup_x"]:>7.3f}x')


# ── Main benchmark runner ─────────────────────────────────────────────
def run_benchmark(args):
    blob, meta = preprocess(args.img, args.imgsz)

    results  = []
    baseline = None

    # Step 0: Baseline (FP32, default ORT)
    if args.fp32:
        sess = make_session(args.fp32, use_cuda=True, optimize=False)
        inp  = sess.get_inputs()[0].name
        out  = [o.name for o in sess.get_outputs()]
        s    = measure(lambda: sess.run(out, {inp: blob}), args.warmup, args.runs)
        baseline = s['mean_ms']
        results.append(_row('Baseline', 'ORT_FP32', s, baseline))
        print(f'[Baseline      ] mean={s["mean_ms"]:7.2f} ms  p50={s["p50_ms"]:7.2f} ms')

        # Step 1: ORT Graph Optimization
        sess_opt = make_session(args.fp32, use_cuda=True, optimize=True)
        inp_opt  = sess_opt.get_inputs()[0].name
        out_opt  = [o.name for o in sess_opt.get_outputs()]
        s = measure(lambda: sess_opt.run(out_opt, {inp_opt: blob}), args.warmup, args.runs)
        results.append(_row('ORT_Optimized', 'ORT_FP32', s, baseline))
        print(f'[ORT_Optimized ] mean={s["mean_ms"]:7.2f} ms  p50={s["p50_ms"]:7.2f} ms')

    # Step 2: FP16
    # Note: Ultralytics FP16 ONNX keeps I/O as float32; pass float32 blob.
    if args.fp16:
        sess = make_session(args.fp16, use_cuda=True, optimize=True)
        inp  = sess.get_inputs()[0].name
        out  = [o.name for o in sess.get_outputs()]
        s    = measure(lambda: sess.run(out, {inp: blob}), args.warmup, args.runs)
        results.append(_row('FP16', 'ORT_FP16', s, baseline))
        print(f'[FP16          ] mean={s["mean_ms"]:7.2f} ms  p50={s["p50_ms"]:7.2f} ms')

    # Step 3: INT8 (CPU only)
    if args.int8:
        sess = make_session(args.int8, use_cuda=False, optimize=True)
        inp  = sess.get_inputs()[0].name
        out  = [o.name for o in sess.get_outputs()]
        s    = measure(lambda: sess.run(out, {inp: blob}), args.warmup, args.runs)
        results.append(_row('INT8_PTQ', 'ORT_INT8_CPU', s, baseline, note='CPU only'))
        print(f'[INT8_PTQ      ] mean={s["mean_ms"]:7.2f} ms  [CPU]')

    # Step 4: torch.compile
    if args.pt:
        import torch
        from ultralytics import YOLO
        tensor = torch.from_numpy(blob).cuda()
        model  = torch.compile(YOLO(args.pt).model.eval().cuda(), mode='default')
        with torch.no_grad():
            s = measure(lambda: model(tensor), args.warmup, args.runs)
        results.append(_row('torch.compile', 'PyTorch_GPU', s, baseline,
                            note='mode=default'))
        print(f'[torch.compile ] mean={s["mean_ms"]:7.2f} ms  p50={s["p50_ms"]:7.2f} ms')

    print_summary(results)
    save_csv(results, args.out)

    # Sanity check detections with FP32 model
    if args.fp32:
        sess = ort.InferenceSession(args.fp32,
                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        out_data = sess.run(None, {sess.get_inputs()[0].name: blob})
        dets = postprocess(out_data, meta)
        print(f'\nSanity check detections (FP32): {len(dets)}')
        for d in dets[:3]:
            print(f'  score={d["score"]:.3f}  box={[round(v,1) for v in d["box"]]}')


def main():
    parser = argparse.ArgumentParser(description='YOLO11 ONNX Inference Benchmark')
    parser.add_argument('--fp32',   default=None, help='Path to FP32 ONNX')
    parser.add_argument('--fp16',   default=None, help='Path to FP16 ONNX')
    parser.add_argument('--int8',   default=None, help='Path to INT8 ONNX')
    parser.add_argument('--pt',     default=None, help='Path to .pt (for torch.compile)')
    parser.add_argument('--img',    required=True, help='Test image path')
    parser.add_argument('--out',    default='doc/yolo11_benchmark.csv')
    parser.add_argument('--imgsz',  type=int, default=640)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--runs',   type=int, default=100)
    args = parser.parse_args()

    print('\n=== YOLO11 Inference Benchmark ===')
    print(f'  image  : {args.img}')
    print(f'  warmup : {args.warmup}  runs: {args.runs}')
    print(f'  output : {args.out}\n')

    run_benchmark(args)


if __name__ == '__main__':
    main()
