import json
for fname in ['dataset/llvip/annotations/instances_train.json',
              'dataset/llvip/annotations/instances_val.json']:
    d = json.load(open(fname))
    print(fname)
    print(f"  images      : {len(d['images'])}")      # 期待: 12025 / 3463
    print(f"  annotations : {len(d['annotations'])}") # 期待: 34130 / 8302
    print(f"  category_id : {d['categories'][0]['id']}") # 期待: 1
    print(f"  先頭4文字    : {open(fname).read(4)}")   # 期待: {{"in
