# convert_llvip_to_coco.py
# RT-DETR/rtdetrv2_pytorch/ に置いて実行

import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path

LLVIP_ROOT = Path("/content/drive/MyDrive/PX/LLVIP")   # ← 環境に合わせて変更

SPLITS = {
    "train": {
        "img_dir": LLVIP_ROOT / "infrared/train",
        "out_json": Path("dataset/llvip/annotations/instances_train.json"),
    },
    "val": {
        "img_dir": LLVIP_ROOT / "infrared/test",
        "out_json": Path("dataset/llvip/annotations/instances_val.json"),
    },
}

CATEGORIES = [{"id": 0, "name": "person", "supercategory": "person"}]
ANN_DIR = LLVIP_ROOT / "Annotations"
print(ANN_DIR, LLVIP_ROOT)

def xml_to_coco(split_name, img_dir, out_json):
    images, annotations = [], []
    ann_id = 1

    img_files = sorted(img_dir.glob("*.jpg"))
    print(f"[{split_name}] {len(img_files)} images found")

    for img_id, img_path in enumerate(img_files, start=1):
        stem = img_path.stem          # e.g. "250001"
        xml_path = ANN_DIR / f"{stem}.xml"
        # 画像エントリ（XMLがなくても登録）
        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": 1280,
            "height": 1024,
        })

        if not xml_path.exists():
            continue

        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        W = int(size.find("width").text)
        H = int(size.find("height").text)

        for obj in root.findall("object"):
            n_tag = obj.find("name")
            if n_tag is None or n_tag.text.strip().lower() != "person":
                continue

            bb = obj.find("bndbox")
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            bw = xmax - xmin
            bh = ymax - ymin

            # skip invalid bbox (width or height <= 0)
            if bw <= 0 or bh <= 0:
                continue

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 0,
                "bbox": [xmin, ymin, bw, bh],   # COCO: [x,y,w,h]
                "area": bw * bh,
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "info": {"description": "LLVIP infrared - person only"},
        "categories": CATEGORIES,
        "images": images,
        "annotations": annotations,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(coco, f)

    print(f"  → {len(images)} images, {len(annotations)} annotations → {out_json}")


if __name__ == "__main__":
    for split, cfg in SPLITS.items():
        xml_to_coco(split, cfg["img_dir"], cfg["out_json"])
