"""
visualize_benchmark.py
Usage:
    python visualize_benchmark.py --csv yolo11_benchmark.csv --out doc/
"""

import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

# ── Color palette ────────────────────────────────────────────────────
PALETTE = {
    'ORT_FP32'    : '#4C72B0',   # blue
    'ORT_FP16'    : '#55A868',   # green
    'ORT_INT8_CPU': '#C44E52',   # red  (CPU)
    'PyTorch_GPU' : '#8172B2',   # purple
}
CPU_BACKENDS = {'ORT_INT8_CPU'}

def load_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # separate GPU and CPU rows for annotation
    df['is_cpu'] = df['backend'].isin(CPU_BACKENDS)
    return df

def _bar_color(backend):
    return PALETTE.get(backend, '#999999')

def plot_mean_latency(df: pd.DataFrame, out_dir: Path, model_name: str):
    """Bar chart: Mean latency per technique (GPU & CPU split view)."""
    gpu_df = df[~df['is_cpu']].copy()
    cpu_df = df[df['is_cpu']].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5),
                              gridspec_kw={'width_ratios': [3, 1]})
    fig.suptitle(f'{model_name} — Inference Latency Comparison', fontsize=14, fontweight='bold')

    # ── Left: GPU techniques ─────────────────────────────────────────
    ax = axes[0]
    labels = gpu_df['technique'].tolist()
    means  = gpu_df['mean_ms'].tolist()
    p50s   = gpu_df['p50_ms'].tolist()
    p95s   = gpu_df['p95_ms'].tolist()
    colors = [_bar_color(b) for b in gpu_df['backend']]
    baseln = df[df['technique'] == 'Baseline']['mean_ms'].values[0]

    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, alpha=0.85, width=0.5, zorder=3)

    # error bar: p50 to p95 range
    for xi, (m, p5, p9) in enumerate(zip(means, p50s, p95s)):
        ax.plot([xi, xi], [p5, p9], color='black', lw=1.5, zorder=4)
        ax.plot([xi - 0.12, xi + 0.12], [p5, p5], color='black', lw=1.5, zorder=4)
        ax.plot([xi - 0.12, xi + 0.12], [p9, p9], color='black', lw=1.5, zorder=4)

    # baseline reference line
    ax.axhline(baseln, color='gray', linestyle='--', lw=1.2, label=f'Baseline {baseln:.1f} ms')

    # value labels
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, m + 0.15,
                f'{m:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # speedup annotation
    speedup_vals = gpu_df['speedup_x'].tolist()
    for xi, sp in enumerate(speedup_vals):
        color = '#1a7a1a' if sp > 1.01 else ('#bb0000' if sp < 0.97 else '#555555')
        ax.text(xi, -0.8, f'{sp:.3f}x', ha='center', va='top',
                fontsize=8, color=color, fontweight='bold',
                transform=ax.get_xaxis_transform())

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Latency (ms)', fontsize=10)
    ax.set_title('GPU Techniques', fontsize=11)
    ax.set_ylim(0, max(means) * 1.25)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.legend(fontsize=8)

    # ── Right: CPU techniques ────────────────────────────────────────
    ax2 = axes[1]
    if cpu_df.empty:
        ax2.text(0.5, 0.5, 'No CPU results', ha='center', va='center',
                 transform=ax2.transAxes, fontsize=10, color='gray')
        ax2.set_visible(True)
    else:
        clabels = cpu_df['technique'].tolist()
        cmeans  = cpu_df['mean_ms'].tolist()
        ccolors = [_bar_color(b) for b in cpu_df['backend']]
        cbars = ax2.bar(range(len(clabels)), cmeans, color=ccolors, alpha=0.85, width=0.4, zorder=3)
        for bar, m in zip(cbars, cmeans):
            ax2.text(bar.get_x() + bar.get_width()/2, m + 5,
                     f'{m:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax2.set_xticks(range(len(clabels)))
        ax2.set_xticklabels(clabels, rotation=15, ha='right', fontsize=9)
        ax2.set_ylabel('Latency (ms)', fontsize=10)
        ax2.set_title('CPU Techniques', fontsize=11)
        ax2.set_ylim(0, max(cmeans) * 1.2)
        ax2.grid(axis='y', alpha=0.3, zorder=0)
        ax2.text(0.5, 0.02, '⚠ CPU: not comparable to GPU',
                 ha='center', va='bottom', transform=ax2.transAxes,
                 fontsize=7, color='#C44E52')

    plt.tight_layout()
    path = out_dir / f'{model_name}_latency.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[Saved] {path}')

def plot_speedup(df: pd.DataFrame, out_dir: Path, model_name: str):
    """Horizontal bar chart: speedup vs baseline (GPU only)."""
    gpu_df = df[~df['is_cpu']].copy()

    fig, ax = plt.subplots(figsize=(9, 4))
    techs  = gpu_df['technique'].tolist()
    speeds = gpu_df['speedup_x'].tolist()
    colors = ['#1a7a1a' if s > 1.01 else ('#C44E52' if s < 0.97 else '#999999')
              for s in speeds]

    y = np.arange(len(techs))
    bars = ax.barh(y, speeds, color=colors, alpha=0.85, height=0.5, zorder=3)
    ax.axvline(1.0, color='black', linestyle='--', lw=1.5, label='Baseline (1.0x)')

    for bar, s in zip(bars, speeds):
        ax.text(s + 0.005, bar.get_y() + bar.get_height()/2,
                f'{s:.3f}x', va='center', fontsize=9, fontweight='bold')

    ax.set_yticks(y)
    ax.set_yticklabels(techs, fontsize=10)
    ax.set_xlabel('Speedup vs Baseline', fontsize=10)
    ax.set_title(f'{model_name} — Speedup vs Baseline (GPU only)', fontsize=12, fontweight='bold')
    ax.set_xlim(0, max(speeds) * 1.2)
    ax.grid(axis='x', alpha=0.3, zorder=0)
    ax.legend(fontsize=9)

    # legend for color meaning
    green_p = mpatches.Patch(color='#1a7a1a', alpha=0.85, label='Faster (>1.01x)')
    red_p   = mpatches.Patch(color='#C44E52', alpha=0.85, label='Slower (<0.97x)')
    gray_p  = mpatches.Patch(color='#999999', alpha=0.85, label='Neutral')
    ax.legend(handles=[green_p, red_p, gray_p], fontsize=8, loc='lower right')

    plt.tight_layout()
    path = out_dir / f'{model_name}_speedup.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[Saved] {path}')

def plot_latency_distribution(df: pd.DataFrame, out_dir: Path, model_name: str):
    """Box-style plot using min/p50/mean/p95/max (GPU only)."""
    gpu_df = df[~df['is_cpu']].copy()
    techs  = gpu_df['technique'].tolist()
    n = len(techs)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(n)
    colors = [_bar_color(b) for b in gpu_df['backend']]

    for xi, row in enumerate(gpu_df.itertuples()):
        c = _bar_color(row.backend)
        # min→p95 range
        ax.fill_between([xi - 0.3, xi + 0.3], row.min_ms, row.p95_ms,
                         alpha=0.15, color=c)
        # p50 line
        ax.plot([xi - 0.3, xi + 0.3], [row.p50_ms, row.p50_ms],
                color=c, lw=2.5, label='p50' if xi == 0 else '')
        # mean dot
        ax.scatter(xi, row.mean_ms, color=c, s=60, zorder=5,
                   label='mean' if xi == 0 else '')
        # p95 line
        ax.plot([xi - 0.25, xi + 0.25], [row.p95_ms, row.p95_ms],
                color=c, lw=1.2, linestyle='--',
                label='p95' if xi == 0 else '')
        ax.text(xi, row.p95_ms + 0.15, f'p95={row.p95_ms:.1f}',
                ha='center', fontsize=7, color='gray')
        ax.text(xi, row.mean_ms + 0.15, f'μ={row.mean_ms:.2f}',
                ha='center', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(techs, rotation=15, ha='right', fontsize=9)
    ax.set_ylabel('Latency (ms)', fontsize=10)
    ax.set_title(f'{model_name} — Latency Distribution (GPU only)\n'
                 f'(shaded=min→p95, line=p50, dot=mean)', fontsize=11, fontweight='bold')
    ax.set_ylim(0, gpu_df['p95_ms'].max() * 1.3)
    ax.grid(axis='y', alpha=0.3)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0],[0], color='gray', lw=2.5, label='p50 (median)'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='gray',
               markersize=8, label='mean'),
        Line2D([0],[0], color='gray', lw=1.2, linestyle='--', label='p95'),
        mpatches.Patch(color='gray', alpha=0.15, label='min → p95 range'),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='upper right')

    plt.tight_layout()
    path = out_dir / f'{model_name}_distribution.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[Saved] {path}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to benchmark CSV')
    parser.add_argument('--out', default='doc', help='Output directory for PNGs')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_csv(args.csv)
    model_name = df['model'].iloc[0] if 'model' in df.columns else 'Model'

    print(f'\n=== Benchmark Summary: {model_name} ===')
    print(df[['technique','backend','mean_ms','p50_ms','p95_ms','speedup_x']].to_string(index=False))
    print()

    plot_mean_latency(df, out_dir, model_name)
    plot_speedup(df, out_dir, model_name)
    plot_latency_distribution(df, out_dir, model_name)
    print(f'\nAll charts saved to: {out_dir}/')

if __name__ == '__main__':
    main()
