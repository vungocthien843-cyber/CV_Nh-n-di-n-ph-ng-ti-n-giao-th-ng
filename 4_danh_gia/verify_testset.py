"""
Kiểm tra demo dự đoán giống lúc chấm: chạy predict() của infer.py trên toàn bộ tập test gốc (156 ảnh),
tính mAP bằng torchmetrics. Kết quả phải khớp Bảng 3.3 của báo cáo
(YOLOv8m-VN: mAP50-95 ~0.609, YOLO11m-VN: ~0.597).

Chạy:  python 4_danh_gia/verify_testset.py [V8M|Y11M]
"""
import sys
from pathlib import Path

import torch
from torchmetrics.detection import MeanAveragePrecision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "5_demo"))
import infer as I  # noqa: E402

key = sys.argv[1] if len(sys.argv) > 1 else "V8M"
spec = I.MODELS[key]
model = I.load_model(spec)
ts = I.TestSet()
m = MeanAveragePrecision(iou_type="bbox")
for i in range(len(ts)):
    img, gt_boxes, gt_cls = ts.load(i)
    p = I.predict(model, img, spec, conf=0.001, iou=0.7)
    m.update([{"boxes": torch.as_tensor(p["boxes"]), "scores": torch.as_tensor(p["scores"]),
               "labels": torch.as_tensor(p["labels"])}],
             [{"boxes": torch.as_tensor(gt_boxes), "labels": torch.as_tensor(gt_cls).long()}])
r = m.compute()
print(f"{spec.name} | test gốc: mAP50={float(r['map_50']):.4f} mAP50-95={float(r['map']):.4f}")
