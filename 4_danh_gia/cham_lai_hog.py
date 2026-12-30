"""
Chấm lại mô hình HOG + SVM đã huấn luyện (3_hog_svm/results_hog_svm_v3/hog_svm_model.npz) trên tập test 156 ảnh,
không cần huấn luyện lại. Kết quả phải khớp Bảng 3.3 của báo cáo (mAP50 ~0.310, mAP50-95 ~0.136).

Chạy:  python 4_danh_gia/cham_lai_hog.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "3_hog_svm"))
import hog_svm_vn as H  # noqa: E402

if __name__ == "__main__":
    comps, cfg = H.load_model(str(ROOT / "3_hog_svm" / "results_hog_svm_v3" / "hog_svm_model.npz"))
    cfg.data_root = str(ROOT / "Data" / "Vietnamese vehicle.v3-2023-02-01-5-31pm.yolov8")
    cfg.device = "auto"
    m, _, _ = H.run_eval(H.list_split(cfg.data_root, "test"), comps, cfg)
    print(f"HOG + SVM | test gốc: mAP50={m['map50']:.4f} mAP50-95={m['map']:.4f} mAP75={m['map75']:.4f}")
    for name, v in m["per_class"].items():
        print(f"  {name:<11} AP50-95 {v['ap']:.3f}   AP50 {v['ap50']:.3f}")
