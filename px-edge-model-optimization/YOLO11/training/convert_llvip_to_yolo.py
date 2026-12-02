# convert_llvip_to_yolo.py
import os
import xml.etree.ElementTree as ET
from pathlib import Path

def convert_bbox(size, box):
    """Pascal VOC (xmin,ymin,xmax,ymax) → YOLO (cx,cy,w,h) normalized"""
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (x * dw, y * dh, w * dw, h * dh)

CLASS_MAP = {"person": 0}

def convert_annotation(xml_path, out_dir, image_ids):
    stem = xml_path.stem  # e.g. "260536"
    if stem not in image_ids:
        return  # 対応画像がない場合はスキップ

    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    out_path = out_dir / f"{stem}.txt"
    lines = []
    for obj in root.findall("object"):
        # ⚠️ LLVIPは <n> タグ（<name>ではない）
        cls_name = obj.find("name").text.strip().lower()
        if cls_name not in CLASS_MAP:
            continue
        cls_id = CLASS_MAP[cls_name]
        bb = obj.find("bndbox")
        box = (
            float(bb.find("xmin").text),
            float(bb.find("ymin").text),
            float(bb.find("xmax").text),
            float(bb.find("ymax").text),
        )
        cx, cy, bw, bh = convert_bbox((w, h), box)
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    if lines:
        out_path.write_text("\n".join(lines))

def get_stems(img_dir):
    return {Path(f).stem for f in os.listdir(img_dir) if f.endswith(".jpg")}

if __name__ == "__main__":
    ann_dir  = Path("LLVIP/Annotations")
    train_img = Path("LLVIP_yolo/images/train")
    val_img   = Path("LLVIP_yolo/images/val")
    train_lbl = Path("LLVIP_yolo/labels/train")
    val_lbl   = Path("LLVIP_yolo/labels/val")

    train_ids = get_stems(train_img)
    val_ids   = get_stems(val_img)

    for xml_path in ann_dir.glob("*.xml"):
        stem = xml_path.stem
        if stem in train_ids:
            convert_annotation(xml_path, train_lbl, train_ids)
        elif stem in val_ids:
            convert_annotation(xml_path, val_lbl, val_ids)

    print(f"train labels: {len(list(train_lbl.glob('*.txt')))}")
    print(f"val   labels: {len(list(val_lbl.glob('*.txt')))}")
