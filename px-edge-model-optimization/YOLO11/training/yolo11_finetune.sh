#!/usr/bin/env bash
# =============================================================
# YOLO11n × LLVIP fine-tune
# 実行場所: YOLO11/ ディレクトリ直下
# =============================================================

# -------------------------------------------------------------
# Step 1: Install
# -------------------------------------------------------------
pip install ultralytics

# -------------------------------------------------------------
# Step 2: Pretrained weight download
# -------------------------------------------------------------
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

# -------------------------------------------------------------
# Step 3: Dataset directory
# -------------------------------------------------------------
mkdir -p LLVIP_yolo/images/train
mkdir -p LLVIP_yolo/images/val
mkdir -p LLVIP_yolo/labels/train
mkdir -p LLVIP_yolo/labels/val

# Copy infrared images
cp DATASET/LLVIP/infrared/train/*.jpg LLVIP_yolo/images/train/
cp DATASET/LLVIP/infrared/test/*.jpg  LLVIP_yolo/images/val/

# -------------------------------------------------------------
# Step 4: Convert Pascal VOC XML → YOLO txt
# -------------------------------------------------------------
python3 convert_llvip_to_yolo.py

# -------------------------------------------------------------
# Step 5: Create dataset YAML  →  llvip_ir.yaml
# -------------------------------------------------------------
# path: /absolute/path/to/LLVIP_yolo
# train: images/train
# val:   images/val
# nc: 1
# names: ["person"]

# -------------------------------------------------------------
# Step 6: Fine-tune
# -------------------------------------------------------------
yolo detect train \
    model=yolo11n.pt \
    data=llvip_ir.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    lr0=0.001 \
    amp=True \
    name=yolo11n_llvip_ir \
    project=runs/llvip

# -------------------------------------------------------------
# Output
# -------------------------------------------------------------
# runs/llvip/yolo11n_llvip_ir/
# ├── weights/
# │   ├── best.pt   ← 使用するモデル
# │   └── last.pt
# └── results.csv
