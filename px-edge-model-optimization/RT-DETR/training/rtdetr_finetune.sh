#!/usr/bin/env bash
# =============================================================
# RT-DETRv2-S (R18vd) × LLVIP fine-tune
# 実行場所: RT-DETR/ の1つ上のディレクトリ
# =============================================================

# -------------------------------------------------------------
# Step 1: Clone & install
# -------------------------------------------------------------
git clone https://github.com/lyuwenyu/RT-DETR.git
cd RT-DETR/rtdetrv2_pytorch

pip install -r requirements.txt

# -------------------------------------------------------------
# Step 2: Pretrained weight download  [Bug2修正: v2のファイル名]
# -------------------------------------------------------------
mkdir -p weights
wget https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
     -O weights/rtdetrv2_r18vd_coco.pth

# -------------------------------------------------------------
# Step 3: Convert LLVIP XML → COCO JSON
# -------------------------------------------------------------
python3 convert_llvip_to_coco.py

# -------------------------------------------------------------
# Step 4: Dataset directory  [Bug1修正: valは infrared/test の190xxx]
# -------------------------------------------------------------
mkdir -p dataset/llvip/images/train
mkdir -p dataset/llvip/images/val

# ※ ln -s *.jpg は失敗するケースがあるため cp を使用
cp /path/to/DATASET/LLVIP/infrared/train/*.jpg dataset/llvip/images/train/
cp /path/to/DATASET/LLVIP/infrared/test/*.jpg  dataset/llvip/images/val/   # 190xxx.jpg

# 期待するディレクトリ構成:
# rtdetrv2_pytorch/
# └── dataset/llvip/
#     ├── images/
#     │   ├── train/   # 010xxx.jpg  (infrared/train)
#     │   └── val/     # 190xxx.jpg  (infrared/test)  ← Bug1修正済み
#     └── annotations/
#         ├── instances_train.json
#         └── instances_val.json

# -------------------------------------------------------------
# Step 5: Create config
# -------------------------------------------------------------
cp configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml \
   configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml

# configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml を以下の通り編集:
#
# __include__: [
#   '../dataset/coco_detection.yml',
#   '../runtime.yml',
#   './include/rtdetrv2_r18vd.yml',
#   './include/optimizer.yml',
# ]
#
# num_classes: 1
# epoches: 50
# tuning: weights/rtdetrv2_r18vd_coco.pth    ← Bug2修正: v2ファイル名
# remap_mscoco_category: False                ← category_id=0をlabel 0として使用
#
# train_dataloader:
#   dataset:
#     img_folder: dataset/llvip/images/train/
#     ann_file:   dataset/llvip/annotations/instances_train.json
#   shuffle: True
#   total_batch_size: 8    ← batch_sizeとtotal_batch_sizeはどちらか一方のみ
#   num_workers: 4
#
# val_dataloader:
#   dataset:
#     img_folder: dataset/llvip/images/val/
#     ann_file:   dataset/llvip/annotations/instances_val.json
#   shuffle: False
#   total_batch_size: 8    ← batch_sizeとtotal_batch_sizeはどちらか一方のみ
#   num_workers: 4
#
# optimizer:
#   lr: 0.0001
#
# use_amp: True

# -------------------------------------------------------------
# Step 6: Train
# -------------------------------------------------------------
mkdir -p logs

CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    -c configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml \
    --use-amp \
    --seed=42 \
    2>&1 | tee logs/llvip_train.log

# -------------------------------------------------------------
# Step 7: Evaluate
# -------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    -c configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml \
    -r output/rtdetrv2_r18vd_llvip/best.pth \
    --test-only

# -------------------------------------------------------------
# Step 8: Export ONNX
# -------------------------------------------------------------
python tools/export_onnx.py \
    -c configs/rtdetrv2/rtdetrv2_r18vd_llvip.yml \
    -r output/rtdetrv2_r18vd_llvip/best.pth \
    --check

# -------------------------------------------------------------
# Output
# -------------------------------------------------------------
# output/rtdetrv2_r18vd_llvip/
# ├── best.pth   ← 使用するモデル
# ├── last.pth
# └── log.txt
