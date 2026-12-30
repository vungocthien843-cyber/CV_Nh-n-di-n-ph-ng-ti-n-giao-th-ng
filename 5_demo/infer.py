"""
infer.py - logic suy luận cho demo (không phụ thuộc Streamlit).

    load_model      : nạp checkpoint (định dạng ultralytics) -> YOLO
    predict         : ảnh RGB bất kỳ kích thước -> kéo giãn về 640x640 (GIỐNG LÚC TRAIN) -> dự đoán -> khung theo ảnh gốc
    draw_detections : vẽ khung dự đoán / nhãn thật lên ảnh
    image_metrics   : độ đo của 1 ảnh (TP/FP/FN, Precision, Recall, mAP50, mAP50-95)
    TestSet         : bộ test gốc 156 ảnh (giữ nguyên, không biến đổi)
    process_video   : video -> tracking (ByteTrack) -> video kết quả H.264 + đếm xe theo lớp
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou
from ultralytics import YOLO

import train_ddp as T

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "Data" / "Vietnamese vehicle.v3-2023-02-01-5-31pm.yolov8"
IMGSZ = 640
CLASS_NAMES = T.CLASS_NAMES                      # car, motorcycle, truck, bus

# Màu cố định cho từng lớp (RGB) - dùng chung cho khung vẽ, bảng và biểu đồ
CLASS_COLORS = {"car": (46, 111, 186), "motorcycle": (224, 138, 30), "truck": (46, 158, 107), "bus": (194, 65, 59)}
GT_COLOR = (150, 150, 150)


@dataclass(frozen=True)
class ModelSpec:
    name: str                       # tên hiển thị
    short: str                      # tên ngắn cho chú giải biểu đồ
    detail: str                     # mô tả một dòng (cách huấn luyện)
    path: str
    test_map50: float               # kết quả chính thức trên tập test (Chương 3)
    test_map: float                 # mAP50-95 trên tập test


MODELS = {
    "V8M": ModelSpec("YOLOv8m-VN", "YOLOv8m-VN",
                     "YOLOv8m tinh chỉnh trên dữ liệu VN · 35% ảnh train mô phỏng đêm",
                     str(ROOT / "yolov8m_night35_result/runs/20261113_0930_yolov8m_night35/best_model/model.pt"),
                     0.902, 0.609),
    "Y11M": ModelSpec("YOLO11m-VN", "YOLO11m-VN",
                      "YOLO11m tinh chỉnh trên dữ liệu VN · 35% ảnh train mô phỏng đêm",
                      str(ROOT / "yolo11m_night35_result/runs/20261120_0735_yolo11m_night35/best_model/model.pt"),
                      0.898, 0.597),
}


def load_model(spec: ModelSpec) -> YOLO:
    if not Path(spec.path).exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số: {spec.path}")
    model = YOLO(spec.path, task="detect")
    model.model.names = dict(enumerate(CLASS_NAMES))
    return model


# ---------- dự đoán ----------
def _to_result(boxes: torch.Tensor, scores, labels, ids, sx: float, sy: float) -> dict:
    boxes = boxes.cpu().numpy().astype(np.float32) * np.array([sx, sy, sx, sy], dtype=np.float32)
    labels = labels.cpu().numpy().astype(int)
    return {"boxes": boxes, "scores": scores.cpu().numpy().astype(np.float32), "labels": labels,
            "ids": None if ids is None else ids.cpu().numpy().astype(int)}


def predict(model: YOLO, img_rgb: np.ndarray, spec: ModelSpec, conf: float, iou: float, track: bool = False) -> dict:
    """Kéo giãn về 640x640 như VehicleDetectionDataset, dự đoán, rồi đổi khung về kích thước ảnh gốc."""
    h, w = img_rgb.shape[:2]
    im = cv2.resize(img_rgb, (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR)[..., ::-1]  # ultralytics nhận BGR
    kw = dict(conf=conf, iou=iou, imgsz=IMGSZ, max_det=100, verbose=False)
    r = (model.track(im, persist=True, tracker="bytetrack.yaml", **kw) if track else model.predict(im, **kw))[0]
    return _to_result(r.boxes.xyxy, r.boxes.conf, r.boxes.cls, r.boxes.id, w / IMGSZ, h / IMGSZ)


def filter_conf(res: dict, conf: float) -> dict:
    keep = res["scores"] >= conf
    return {k: (v[keep] if v is not None else None) for k, v in res.items()}


def count_by_class(labels: np.ndarray) -> dict:
    return {c: int((labels == i).sum()) for i, c in enumerate(CLASS_NAMES)}


# ---------- vẽ ----------
def to_aspect(img_rgb: np.ndarray, aspect: float) -> tuple[np.ndarray, float]:
    """Giãn ngang ảnh để có tỉ lệ rộng/cao = aspect (chỉ để hiển thị). Trả về (ảnh mới, hệ số nhân tọa độ x)."""
    h, w = img_rgb.shape[:2]
    new_w = int(round(h * aspect))
    return cv2.resize(img_rgb, (new_w, h), interpolation=cv2.INTER_CUBIC), new_w / w



def _dashed_rect(img, p1, p2, color, thickness=2, dash=8):
    (x1, y1), (x2, y2) = p1, p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def draw_detections(img_rgb: np.ndarray, boxes, labels, scores=None, ids=None, ground_truth: bool = False,
                    show_label: bool = True) -> np.ndarray:
    """Khung dự đoán: nét liền theo màu lớp + nhãn "car 0.87". Nhãn thật: nét đứt theo màu lớp + tên lớp."""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    scale = max(max(w, h) / 640, 0.6)  # theo cạnh dài: ảnh lớn bị thu nhỏ khi hiển thị nên nét / chữ phải to theo
    th, fs = max(int(round(2 * scale)), 1), 0.45 * scale
    tt = max(int(round(scale * 0.8)), 1)  # độ dày chữ
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        name = CLASS_NAMES[int(lab)]
        color = CLASS_COLORS[name]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        if ground_truth:
            _dashed_rect(out, (x1, y1), (x2, y2), color, th)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, th, cv2.LINE_AA)
        if not show_label:
            continue
        text = name
        if ids is not None:
            text = f"#{ids[i]} {text}"
        if scores is not None:
            text += f" {scores[i]:.2f}"
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, tt)
        ty = y1 - 4 if y1 - tht - base - 4 > 0 else y1 + tht + base + 4
        cv2.rectangle(out, (x1, ty - tht - base), (x1 + tw + 2 * tt + 4, ty + base - 2), color, -1)
        cv2.putText(out, text, (x1 + tt + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), tt, cv2.LINE_AA)
    return out


# ---------- độ đo cho 1 ảnh ----------
def match_counts(pred: dict, gt_boxes: np.ndarray, gt_labels: np.ndarray, iou_thr: float = 0.5) -> dict:
    """Ghép tham lam theo điểm giảm dần, cùng lớp, IoU >= iou_thr -> TP / FP / FN (tổng và theo lớp)."""
    order = np.argsort(-pred["scores"])
    matched = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(CLASS_NAMES), int)
    fp = np.zeros(len(CLASS_NAMES), int)
    ious = (box_iou(torch.as_tensor(pred["boxes"]), torch.as_tensor(gt_boxes)).numpy()
            if len(pred["boxes"]) and len(gt_boxes) else np.zeros((len(pred["boxes"]), len(gt_boxes))))
    for i in order:
        c = int(pred["labels"][i])
        cand = np.where((gt_labels == c) & ~matched)[0]
        if len(cand) and ious[i, cand].max() >= iou_thr:
            matched[cand[ious[i, cand].argmax()]] = True
            tp[c] += 1
        else:
            fp[c] += 1
    fn = np.array([int(((gt_labels == c) & ~matched).sum()) for c in range(len(CLASS_NAMES))])
    return {"tp": tp, "fp": fp, "fn": fn}


def image_metrics(pred_all: dict, gt_boxes: np.ndarray, gt_labels: np.ndarray, conf: float) -> dict:
    """
    pred_all: dự đoán ở conf 0.001 (như lúc chấm mAP). Precision/Recall/TP/FP/FN tính ở ngưỡng `conf` đang chọn.
    mAP50 / mAP50-95 tính bằng torchmetrics giống DetectionEvaluator (chỉ trên ảnh này).
    """
    m = MeanAveragePrecision(iou_type="bbox")
    m.update([{"boxes": torch.as_tensor(pred_all["boxes"]), "scores": torch.as_tensor(pred_all["scores"]),
               "labels": torch.as_tensor(pred_all["labels"])}],
             [{"boxes": torch.as_tensor(gt_boxes).reshape(-1, 4), "labels": torch.as_tensor(gt_labels).long()}])
    r = m.compute()
    clean = lambda v: max(float(v), 0.0)  # -1 = không xác định (vd. ảnh không có xe) -> 0
    c = match_counts(filter_conf(pred_all, conf), gt_boxes, gt_labels)
    tp, fp, fn = int(c["tp"].sum()), int(c["fp"].sum()), int(c["fn"].sum())
    per_class = pd.DataFrame({
        "Lớp": CLASS_NAMES,
        "Nhãn thật": [int((gt_labels == i).sum()) for i in range(len(CLASS_NAMES))],
        "Dự đoán": c["tp"] + c["fp"],
        "Đúng (TP)": c["tp"], "Sai (FP)": c["fp"], "Bỏ sót (FN)": c["fn"],
    })
    return {"map50": clean(r["map_50"]), "map": clean(r["map"]), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "per_class": per_class}


# ---------- bộ test ----------
class TestSet:
    """Bộ test gốc 156 ảnh của bộ dữ liệu, giữ nguyên như khi chấm điểm ở Chương 3."""

    def __init__(self, root: Path = DATA_ROOT):
        self.root = Path(root)
        self.images = sorted(p for p in (self.root / "test" / "images").iterdir() if p.suffix.lower() in T.IMG_EXT)

    def __len__(self):
        return len(self.images)

    def name(self, i: int) -> str:
        return self.images[i].name

    def load(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (ảnh RGB, khung thật xyxy pixel, lớp thật)."""
        path = self.images[i]
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        cls, boxes = T.load_labels(self.root / "test" / "labels" / f"{path.stem}.txt", len(CLASS_NAMES))
        xyxy = T.xywhn_to_xyxy(boxes, w, h)
        return img, xyxy.astype(np.float32), cls.astype(int)


def to_night(img_rgb: np.ndarray, seed: int = 0) -> np.ndarray:
    """Ảnh tải lên -> phiên bản đêm (không có nhãn nên không vẽ đèn xe, chỉ tối + đèn đường + nhiễu)."""
    random.seed(seed)
    np.random.seed(seed)
    return T.random_night(img_rgb, np.zeros((0, 4), np.float32), np.zeros(0))


# ---------- video ----------
def process_video(model: YOLO, spec: ModelSpec, in_path: str, out_path: str, conf: float, iou: float,
                  stride: int = 1, max_width: int = 1280, on_frame=None) -> dict:
    """
    Đọc video -> mỗi `stride` khung xử lý 1 khung (tracking ByteTrack) -> ghi video H.264 (phát được trên trình duyệt).
    Đếm xe = số track ID khác nhau theo lớp. on_frame(i, total, ảnh RGB đã vẽ, số xe trong khung) để cập nhật giao diện.
    """
    cap = cv2.VideoCapture(in_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    model.predictor = None  # xóa trạng thái tracker của video trước
    writer = imageio.get_writer(out_path, fps=fps_in / stride, codec="libx264", quality=7,
                                pixelformat="yuv420p", macro_block_size=2)
    track_cls: dict[int, list] = {}
    rows, idx, t0, n_done = [], 0, time.perf_counter(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride:
                idx += 1
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] > max_width:
                s = max_width / rgb.shape[1]
                rgb = cv2.resize(rgb, (max_width, int(round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)
            res = predict(model, rgb, spec, conf, iou, track=True)
            if res["ids"] is not None:
                for tid, lab in zip(res["ids"], res["labels"]):
                    track_cls.setdefault(int(tid), []).append(int(lab))
            counts = count_by_class(res["labels"])
            rows.append({"Thời điểm (s)": idx / fps_in, **counts})
            vis = draw_detections(rgb, res["boxes"], res["labels"], res["scores"], res["ids"])
            writer.append_data(vis)
            n_done += 1
            if on_frame:
                on_frame(idx, total, vis, counts)
            idx += 1
    finally:
        cap.release()
        writer.close()
    elapsed = time.perf_counter() - t0
    # mỗi track gán lớp xuất hiện nhiều nhất (tránh 1 xe bị đếm 2 lần khi lớp dao động giữa các khung);
    # bỏ track chỉ xuất hiện 1 khung (thường là phát hiện nhầm thoáng qua)
    final = [max(set(v), key=v.count) for v in track_cls.values() if len(v) >= min(2, n_done)]
    unique = {c: sum(1 for f in final if f == i) for i, c in enumerate(CLASS_NAMES)}
    return {"unique": unique, "timeline": pd.DataFrame(rows), "frames": n_done, "elapsed": elapsed,
            "fps": n_done / elapsed if elapsed else 0.0, "duration": idx / fps_in}
