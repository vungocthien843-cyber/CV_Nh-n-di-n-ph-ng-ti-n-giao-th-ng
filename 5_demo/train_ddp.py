# ==========================================================================================
# 1. IMPORTS
# ==========================================================================================
import argparse
import copy
import csv
import datetime
import json
import math
import os
import random
import sys
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import cv2
import matplotlib

matplotlib.use("Agg")  # vẽ ra file, không cần màn hình (script chạy nền qua torchrun)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from loguru import logger
from torch import nn
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchmetrics import MeanMetric
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

# Chỉ mượn từ ultralytics 3 thứ khó tự viết: kiến trúc YOLOv8, hàm loss, NMS (+ EMA, tải trọng số)
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.downloads import attempt_download_asset
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.torch_utils import ModelEMA



# ==========================================================================================
# 2. RUN UTILS: tên run, thư mục đầu ra, logging, khởi tạo DDP
# ==========================================================================================
def generate_run_name(cfg) -> str:
    """Tên run = thời gian (giờ VN) + tên trong config, vd 20261029_1430_yolov8s_vn."""
    now = datetime.datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
    return f"{now.strftime('%Y%m%d_%H%M')}_{cfg.logging.run_name}"


@dataclass(frozen=True)
class RunPaths:
    """Mọi đường dẫn đầu ra của 1 lần chạy."""

    run_dir: Path          # thư mục gốc của run
    log_dir: Path          # log từng rank, CSV
    best_model_dir: Path
    best_model_path: Path  # model tốt nhất theo val_map, YOLO("...model.pt") đọc được
    last_model_path: Path  # model ở epoch mới nhất

    @classmethod
    def from_cfg(cls, cfg, run_name: str) -> "RunPaths":
        run_dir = Path(cfg.logging.artifact_path) / run_name
        best = run_dir / "best_model"
        return cls(run_dir, run_dir / "logs", best, best / "model.pt", run_dir / "last_model.pt")

    def mkdirs(self) -> None:
        for d in (self.run_dir, self.log_dir, self.best_model_dir):
            d.mkdir(parents=True, exist_ok=True)


def setup_ddp_loguru(env, paths: RunPaths) -> None:
    """Rank 0: INFO ra màn hình + DEBUG ra file. Rank khác: chỉ DEBUG ra file riêng (để soát lệch giữa GPU)."""
    logger.remove()
    fmt = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} - {message}"
    if env.is_main_process:
        logger.add(sys.stdout, level="INFO", colorize=True, format="{time:HH:mm:ss} | {level: <7} | {message}")
    logger.add(paths.log_dir / f"run_rank_{env.global_rank}.log", format=fmt, level="DEBUG", rotation="10 MB")


def ddp_setup() -> None:
    """Chạy bằng torchrun (có LOCAL_RANK) -> mở nhóm tiến trình NCCL. Chạy `python` thường -> 1 tiến trình, bỏ qua."""
    if "LOCAL_RANK" not in os.environ:
        return
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



# ==========================================================================================
# 3. RUNTIME ENV: tiến trình này là ai, chạy trên thiết bị nào
# ==========================================================================================
@dataclass(frozen=True)
class RuntimeEnv:
    """
    torchrun đặt sẵn biến môi trường cho mỗi tiến trình:
        LOCAL_RANK : số thứ tự GPU trên máy này (0, 1)  -> chọn cuda:LOCAL_RANK
        RANK       : số thứ tự toàn cục (1 máy thì = LOCAL_RANK)
        WORLD_SIZE : tổng số tiến trình = tổng số GPU
    Chỉ rank 0 (is_main_process) được ghi file, in log, lưu model.
    """

    use_amp: bool = True
    is_distributed: bool = field(init=False)
    local_rank: int = field(init=False)
    global_rank: int = field(init=False)
    world_size: int = field(init=False)
    device: torch.device = field(init=False)
    is_main_process: bool = field(init=False)
    amp_enabled: bool = field(init=False)

    def __post_init__(self):
        is_dist = dist.is_available() and dist.is_initialized()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        global_rank = dist.get_rank() if is_dist else 0
        cuda = torch.cuda.is_available()
        object.__setattr__(self, "is_distributed", is_dist)
        object.__setattr__(self, "local_rank", local_rank)
        object.__setattr__(self, "global_rank", global_rank)
        object.__setattr__(self, "world_size", dist.get_world_size() if is_dist else 1)
        object.__setattr__(self, "device", torch.device(f"cuda:{local_rank}" if cuda else "cpu"))
        object.__setattr__(self, "is_main_process", global_rank == 0)
        object.__setattr__(self, "amp_enabled", self.use_amp and cuda)  # AMP (float16) chỉ có lợi trên GPU

    def to_device(self, obj):
        """Chuyển tensor / dict / list tensor sang device. Thứ khác (vd đường dẫn ảnh) giữ nguyên."""
        if isinstance(obj, torch.Tensor):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, dict):
            return {k: self.to_device(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.to_device(v) for v in obj)
        return obj



# ==========================================================================================
# 4. CONFIGS: MỌI siêu tham số nằm ở đây, trainer không tự đặt số nào
# ==========================================================================================
@dataclass
class DataConfig:
    # thư mục chứa train/ valid/ test/ (mỗi cái có images/ + labels/). Tên có dấu cách vẫn dùng được trong Python
    root: str = "/kaggle/input/datasets/vungocthien/data-vietnamvehicle/Vietnamese vehicle.v3-2023-02-01-5-31pm.yolov8"
    train_split: str = "train"
    val_split: str = "valid"       # chọn model tốt nhất mỗi epoch
    test_split: str = "test"       # chỉ dùng 1 lần ở cuối để báo cáo
    imgsz: int = 640               # ảnh resize về imgsz x imgsz (ảnh Roboflow đã sẵn 640x640)
    num_workers: int = 4           # số tiến trình đọc ảnh song song cho MỖI GPU
    # ---- augment, CHỈ áp dụng cho train ----
    hsv_h: float = 0.015           # đổi tông màu ±1.5%
    hsv_s: float = 0.7             # đổi độ bão hòa ±70%
    hsv_v: float = 0.4             # đổi độ sáng ±40%  -> chống phụ thuộc thời tiết / giờ chụp
    flip_lr: float = 0.5           # xác suất lật ngang
    scale: float = 0.5             # phóng to/thu nhỏ ngẫu nhiên trong [1-0.5, 1+0.5] -> xe to/nhỏ khác nhau
    translate: float = 0.1         # dịch ảnh tối đa ±10% mỗi chiều
    night_prob: float = 0.0        # tỉ lệ ảnh train bị biến thành ảnh ĐÊM (0 = tắt, 0.3 = 30% ảnh)
    night_darkness: tuple = (0.18, 0.3)  # ảnh đêm còn 18-30% độ sáng gốc (nhỏ hơn -> tối hơn)


@dataclass
class ModelConfig:
    arch: str = "yolov8s.yaml"     # kiến trúc (s = small, ~11 triệu tham số). n/s/m/l/x: nhỏ -> lớn
    pretrained: str = "yolov8s.pt" # trọng số pretrain COCO, cùng cỡ với arch
    freeze_backbone: bool = False  # True: đóng băng backbone, chỉ train neck + head (data rất ít thì bật)
    backbone_layers: int = 10      # YOLOv8: layer 0-9 là backbone, 10-21 là neck + head
    box: float = 7.5               # trọng số loss vị trí khung (CIoU)
    cls: float = 0.5               # trọng số loss phân loại (BCE)
    dfl: float = 1.5               # trọng số loss phân phối biên khung (DFL)


@dataclass
class TrainingConfig:
    num_train_epochs: int = 100
    batch_size_per_gpu: int = 16          # tổng batch = 16 x số GPU
    backbone_lr: float = 1e-4             # backbone đã học tốt từ COCO -> lr nhỏ để không phá
    head_lr: float = 1e-3                 # neck + head phải học 4 lớp mới -> lr lớn hơn
    weight_decay: float = 5e-4            # phạt trọng số lớn, chống overfit (không áp cho bias/BatchNorm)
    betas: tuple = (0.937, 0.999)         # AdamW: beta1 = "momentum" giống ultralytics
    warmup_epochs: float = 3.0            # lr tăng tuyến tính từ ~0 lên lr đích trong 3 epoch đầu
    final_lr_ratio: float = 0.01          # cuối train lr = lr đích x 0.01 (giảm theo cosine)
    max_grad_norm: float = 10.0           # cắt gradient quá lớn -> train ổn định
    gradient_accumulation_steps: int = 1  # >1: cộng dồn gradient nhiều batch rồi mới cập nhật
    ema_decay: float = 0.9999             # EMA: trung bình trượt trọng số, dùng để đánh giá + lưu
    use_amp: bool = True                  # float16 trên GPU: nhanh hơn, tốn ít VRAM hơn
    use_class_weights: bool = False       # True: loss phân loại nhân trọng số nghịch tần suất (lớp hiếm như bus)
    seed: int = 0
    max_steps_per_epoch: int | None = None  # chạy thử: giới hạn số batch mỗi epoch. None = chạy hết


@dataclass
class EvalConfig:
    conf: float = 0.001        # ngưỡng tin cậy khi tính mAP (rất thấp: mAP cần cả đường cong P-R)
    iou: float = 0.7           # NMS: 2 khung cùng lớp chồng nhau IoU > 0.7 -> bỏ khung điểm thấp hơn
    max_det: int = 100         # tối đa 100 khung / ảnh (torchmetrics tính mAP trên 100 khung)
    cm_conf: float = 0.25      # confusion matrix: chỉ xét khung conf >= 0.25 (giống khi dùng thật)
    cm_iou: float = 0.5        # confusion matrix: IoU >= 0.5 mới tính là khớp
    compare_baseline: bool = True  # test xong thì chấm luôn model gốc yolov8s.pt trên cùng tập test
    # id lớp COCO của model gốc -> id của ta (2=car 3=motorcycle 7=truck 5=bus)
    baseline_class_map: dict = field(default_factory=lambda: {2: 0, 3: 1, 7: 2, 5: 3})


@dataclass
class CallbackConfig:
    monitor: str = "val_map"               # chỉ số chọn model tốt nhất: mAP50-95 trên val
    early_stopping_patience: int = 20      # 20 epoch liền không tăng -> dừng
    early_stopping_warmup_epochs: int = 10 # 10 epoch đầu không xét dừng sớm (lr còn đang warmup)


@dataclass
class LoggingConfig:
    artifact_path: str = "/kaggle/working/runs"  # nơi ghi kết quả (Kaggle chỉ ghi được /kaggle/working)
    run_name: str = "yolov8s_vn"


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    callback: CallbackConfig = field(default_factory=CallbackConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


@dataclass
class TrainerState:
    """Trạng thái train, callback chỉ ĐỌC."""

    epoch: int = 0
    global_step: int = 0               # số lần optimizer.step()
    best_metric: float = -math.inf
    best_epoch: int = -1
    log_history: list = field(default_factory=list)


@dataclass
class TrainerControl:
    """Kênh DUY NHẤT để callback ra lệnh cho trainer."""

    should_save: bool = False          # lưu best model ở epoch này
    should_training_stop: bool = False # dừng sớm



# ==========================================================================================
# 5. DATA: nhãn, kiểm tra dữ liệu, Dataset, augment, collate
# ==========================================================================================
# File data.yaml của Roboflow chỉ ghi tên lớp '0','1','2','3'. Ý nghĩa xác định bằng cách cắt ảnh theo từng id:
#   id 0 = car (ô tô con), 1 = motorcycle (xe máy), 2 = truck (xe tải), 3 = bus (xe buýt / xe khách)
# Nguồn: Roboflow "Vietnamese vehicle" v3 (ảnh giao thông Việt Nam, đã resize 640x640).
LABEL_MAPPING = {0: "car", 1: "motorcycle", 2: "truck", 3: "bus"}
CLASS_NAMES = [LABEL_MAPPING[i] for i in sorted(LABEL_MAPPING)]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def heuristic_clean(line: str, num_classes: int):
    """1 dòng nhãn YOLO 'cls xc yc w h' (chuẩn hóa 0-1) -> (cls, [xc, yc, w, h]) hoặc None nếu hỏng."""
    p = line.split()
    if len(p) != 5:
        return None
    try:
        c, box = int(float(p[0])), [float(v) for v in p[1:]]
    except ValueError:
        return None
    if not 0 <= c < num_classes or not all(0.0 <= v <= 1.0 for v in box) or box[2] <= 0 or box[3] <= 0:
        return None
    return c, box


def load_labels(label_path: Path, num_classes: int):
    """File nhãn -> (cls [n], boxes [n,4] xywh chuẩn hóa). Dòng hỏng bị bỏ (đã báo ở DataProcessor)."""
    rows = []
    if label_path.exists():
        rows = [r for r in (heuristic_clean(l, num_classes) for l in label_path.read_text().splitlines()) if r]
    cls = np.array([r[0] for r in rows], dtype=np.float32)
    boxes = np.array([r[1] for r in rows], dtype=np.float32).reshape(-1, 4)
    return cls, boxes


class DataProcessor:
    """CHỈ rank 0 chạy: kiểm tra từng split, đếm khung theo lớp, ghi data_summary.csv."""

    def __init__(self, cfg_data: DataConfig, out_dir: Path):
        self.cfg = cfg_data
        self.out_dir = out_dir

    def process(self) -> dict:
        root = Path(self.cfg.root)
        if not root.is_dir():
            raise FileNotFoundError(f"Không thấy {root}. Chạy `!ls /kaggle/input` rồi sửa DataConfig.root / --data-root")
        summary, rows = {}, []
        for split in (self.cfg.train_split, self.cfg.val_split, self.cfg.test_split):
            img_dir, lab_dir = root / split / "images", root / split / "labels"
            if not img_dir.is_dir():
                raise FileNotFoundError(f"Thiếu {img_dir}")
            images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
            counts, n_bad, n_missing = np.zeros(len(CLASS_NAMES), dtype=int), 0, 0
            for im in images:
                lab = lab_dir / f"{im.stem}.txt"
                if not lab.exists():
                    n_missing += 1
                    continue
                lines = [l for l in lab.read_text().splitlines() if l.strip()]
                parsed = [heuristic_clean(l, len(CLASS_NAMES)) for l in lines]
                bad = sum(r is None for r in parsed)
                n_bad += bad
                for r in parsed:
                    if r:
                        counts[r[0]] += 1
                rows.append({"split": split, "image": im.name, "n_boxes": len(lines) - bad, "bad_lines": bad})
                if bad:
                    logger.debug(f"[{split}] {lab.name}: {bad} dòng nhãn hỏng")
            summary[split] = {"images": len(images), "missing_labels": n_missing, "bad_lines": n_bad,
                              **{n: int(c) for n, c in zip(CLASS_NAMES, counts)}}

        header = f"{'split':<7}{'ảnh':>6}{'thiếu nhãn':>11}{'dòng hỏng':>10}" + "".join(f"{n:>12}" for n in CLASS_NAMES)
        logger.info(header)
        for split, s in summary.items():
            logger.info(f"{split:<7}{s['images']:>6}{s['missing_labels']:>11}{s['bad_lines']:>10}"
                        + "".join(f"{s[n]:>12}" for n in CLASS_NAMES))
        with open(self.out_dir / "data_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["split", "image", "n_boxes", "bad_lines"])
            w.writeheader()
            w.writerows(rows)
        return summary


# ---------- augment (làm trên ảnh numpy RGB uint8 + khung xyxy theo pixel) ----------
def xywhn_to_xyxy(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * w
    out[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * h
    out[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2) * w
    out[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2) * h
    return out


def xyxy_to_xywhn(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2 / w
    out[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2 / h
    out[:, 2] = (boxes[:, 2] - boxes[:, 0]) / w
    out[:, 3] = (boxes[:, 3] - boxes[:, 1]) / h
    return out


def random_affine(img, boxes, cls, scale: float, translate: float):
    """Phóng to/thu nhỏ quanh tâm ảnh rồi dịch. Khung biến đổi theo; khung bị cắt quá nửa thì bỏ."""
    h, w = img.shape[:2]
    s = random.uniform(1 - scale, 1 + scale)
    tx, ty = random.uniform(-translate, translate) * w, random.uniform(-translate, translate) * h
    M = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], dtype=np.float32)
    img = cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))  # vùng trống tô xám như ultralytics
    if len(boxes):
        new = boxes * s
        new[:, [0, 2]] += M[0, 2]
        new[:, [1, 3]] += M[1, 2]
        area_before = (new[:, 2] - new[:, 0]) * (new[:, 3] - new[:, 1])
        new[:, [0, 2]] = new[:, [0, 2]].clip(0, w)
        new[:, [1, 3]] = new[:, [1, 3]].clip(0, h)
        bw, bh = new[:, 2] - new[:, 0], new[:, 3] - new[:, 1]
        keep = (bw > 2) & (bh > 2) & (bw * bh > 0.5 * area_before)  # còn >= 50% diện tích sau khi bị cắt
        boxes, cls = new[keep], cls[keep]
    return img, boxes, cls


def random_hsv(img, h_gain: float, s_gain: float, v_gain: float):
    """Đổi màu / độ bão hòa / độ sáng ngẫu nhiên bằng bảng tra (nhanh)."""
    r = np.random.uniform(-1, 1, 3) * [h_gain, s_gain, v_gain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
    x = np.arange(256, dtype=r.dtype)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# ---------- augment ban đêm: day-for-night + đèn đường + đèn xe vẽ theo khung nhãn ----------
def add_glow(light: np.ndarray, x: float, y: float, sigma: float, color, strength: float) -> None:
    """Cộng 1 đốm sáng Gauss (tâm x,y, bán kính ~sigma) màu `color` vào bản đồ ánh sáng `light` (H,W,3)."""
    h, w = light.shape[:2]
    r = int(3 * sigma)
    x0, x1, y0, y1 = max(int(x) - r, 0), min(int(x) + r + 1, w), max(int(y) - r, 0), min(int(y) + r + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)) * strength
    light[y0:y1, x0:x1] += g[..., None] * np.array(color, dtype=np.float32)


def random_night(img: np.ndarray, boxes_xyxy: np.ndarray, cls: np.ndarray, darkness=(0.18, 0.3)) -> np.ndarray:
    """
    Ảnh ban ngày RGB uint8 -> ban đêm. KHÔNG đổi khung nhãn.
      1) Day-for-night: giảm sáng mạnh + gamma, ngả xanh lạnh, giữ lại một phần màu
      2) Tối dần lên phía trên (trời, cây, nhà xa không có đèn) + tối 4 góc
      3) Đèn đường: đốm cam ấm phía trên + vũng sáng trên mặt đường
      4) Đèn xe (dùng khung nhãn): đèn pha trắng hoặc đèn hậu đỏ ở phần dưới mỗi xe + xe được chiếu sáng nhẹ
      5) Nhiễu cảm biến
    """
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0

    # 1) day-for-night
    k = random.uniform(*darkness)
    x = np.power(x, random.uniform(1.2, 1.5)) * k
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * random.uniform(0.6, 0.85)              # bớt màu nhẹ, KHÔNG thành đen trắng
    x *= np.array([0.75, 0.88, 1.15], dtype=np.float32)            # ngả xanh lạnh (R giảm, B tăng)

    # 2) tối dần lên trên + vignette
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    x *= 0.45 + 0.55 * yy ** 0.6
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :, None]
    x *= 1 - 0.35 * (xx**2 + (yy * 2 - 1) ** 2) / 2

    light = np.zeros_like(x)
    # 3) đèn đường: đốm cam dọc 2 bên lề, phần trên ảnh, chiếu xuống mặt đường
    for _ in range(random.randint(2, 4)):
        side = random.choice([(0.0, 0.2), (0.8, 1.0)])
        lx, ly = random.uniform(*side) * w, random.uniform(0, 0.3) * h
        add_glow(light, lx, ly, random.uniform(0.01, 0.025) * w, (1.0, 0.65, 0.3), 1.3)
        add_glow(light, lx, ly + random.uniform(0.15, 0.3) * h, random.uniform(0.08, 0.15) * w, (1.0, 0.7, 0.4), 0.12)

    # 4) đèn xe theo khung nhãn
    for (x1, y1, x2, y2), c in zip(boxes_xyxy, cls):
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            continue
        add_glow(light, (x1 + x2) / 2, (y1 + y2) / 2, 0.6 * max(bw, bh), (0.9, 0.85, 0.75), 0.06)  # xe hắt sáng nhẹ
        if random.random() < 0.15:
            continue  # vài xe tắt đèn / đèn bị che
        head = random.random() < 0.5
        color, s = ((1.0, 0.97, 0.85), 1.6) if head else ((1.0, 0.12, 0.08), 1.1)
        ly = y2 - 0.18 * bh if head else y1 + 0.75 * bh
        sigma = max(0.07 * bw, 1.5)
        if int(c) == 1:  # xe máy: 1 đèn ở giữa
            add_glow(light, (x1 + x2) / 2, ly, sigma * 1.3, color, s)
        else:            # ô tô / tải / buýt: 2 đèn
            for fx in (0.2, 0.8):
                add_glow(light, x1 + fx * bw, ly, sigma, color, s)
        if head:  # vệt sáng đèn pha hắt xuống mặt đường trước xe
            add_glow(light, (x1 + x2) / 2, min(y2 + 0.25 * bh, h - 1), 0.5 * bw, (1.0, 0.95, 0.8), 0.15)

    # đèn chiếu sáng cả vật xung quanh (nhân) + chính nó phát sáng (cộng, kiểu "screen")
    x = x * (1 + 2.5 * light) + light * 0.6
    x = 1 - (1 - np.clip(x, 0, None)).clip(0, 1) * np.exp(-0.15 * light)  # lóa nhẹ quanh đèn

    # 5) nhiễu cảm biến (cộng đều cả ảnh, vùng tối trông nhiễu hơn vì tín hiệu yếu) + mờ nhẹ
    x += np.random.normal(0, random.uniform(0.01, 0.025), x.shape).astype(np.float32)
    out = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    if random.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


class VehicleDetectionDataset(Dataset):
    """
    1 phần tử = 1 ảnh:
        {"image": Tensor[3,H,W] float 0-1, "bboxes": Tensor[n,4] xywh chuẩn hóa, "cls": Tensor[n], "path": str}
    Thứ tự biến đổi CỐ ĐỊNH cho train và eval: đọc ảnh -> Resize -> (augment, chỉ train) -> ToDtype -> Normalize(/255)
    """

    def __init__(self, root: str, split: str, cfg_data: DataConfig, is_train: bool):
        self.cfg, self.is_train = cfg_data, is_train
        img_dir, lab_dir = Path(root) / split / "images", Path(root) / split / "labels"
        self.images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        # nhãn rất nhẹ -> đọc hết 1 lần vào RAM
        self.labels = [load_labels(lab_dir / f"{p.stem}.txt", len(CLASS_NAMES)) for p in self.images]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        path = self.images[idx]
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.cfg.imgsz, self.cfg.imgsz), interpolation=cv2.INTER_LINEAR)  # Resize
        cls, boxes = self.labels[idx][0].copy(), self.labels[idx][1].copy()

        if self.is_train:  # augment
            s = self.cfg.imgsz
            xyxy = xywhn_to_xyxy(boxes, s, s)
            img, xyxy, cls = random_affine(img, xyxy, cls, self.cfg.scale, self.cfg.translate)
            img = random_hsv(img, self.cfg.hsv_h, self.cfg.hsv_s, self.cfg.hsv_v)
            if random.random() < self.cfg.night_prob:  # làm SAU affine: cần khung pixel đã biến đổi để vẽ đèn xe
                img = random_night(img, xyxy, cls, self.cfg.night_darkness)
            boxes = xyxy_to_xywhn(xyxy, s, s)
            if random.random() < self.cfg.flip_lr:
                img = np.ascontiguousarray(img[:, ::-1])
                boxes[:, 0] = 1 - boxes[:, 0]

        image = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # ToImage: HWC -> CHW
        image = image.float() / 255.0                                            # ToDtype + Normalize về 0-1
        return {"image": image, "bboxes": torch.from_numpy(boxes).float(),
                "cls": torch.from_numpy(cls).float(), "path": str(path)}


def detection_collate(samples: list) -> dict:
    """
    Mỗi ảnh có số khung KHÁC nhau -> không stack được -> nối hết khung lại, kèm batch_idx cho biết khung thuộc ảnh nào.
    Đúng định dạng v8DetectionLoss cần: {"img", "batch_idx", "cls", "bboxes"}.
    """
    return {
        "img": torch.stack([s["image"] for s in samples]),
        "batch_idx": torch.cat([torch.full((len(s["cls"]),), i, dtype=torch.float32) for i, s in enumerate(samples)]),
        "cls": torch.cat([s["cls"] for s in samples]),
        "bboxes": torch.cat([s["bboxes"] for s in samples]),
        "paths": [s["path"] for s in samples],
    }


def get_class_weights(dataset: VehicleDetectionDataset, num_classes: int) -> torch.Tensor:
    """Trọng số nghịch tần suất (trung bình = 1). Lớp càng hiếm trọng số càng lớn -> đo mức mất cân bằng."""
    counts = torch.zeros(num_classes)
    for cls, _ in dataset.labels:
        c = torch.from_numpy(cls).long()
        counts += torch.bincount(c[c >= 0], minlength=num_classes).float()  # bỏ nhãn -1 (không hợp lệ)
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights / weights.mean()



# ==========================================================================================
# 6. MODEL: kiến trúc YOLOv8 + trọng số pretrain COCO
# ==========================================================================================
def build_model(cfg_model: ModelConfig, class_names: list, pretrained_path: str | None) -> DetectionModel:
    """
    1) Dựng kiến trúc từ yaml với nc = số lớp CỦA TA (4).
    2) Chép trọng số pretrain: tensor nào trùng tên + trùng kích thước thì chép.
       Phần đầu ra phân loại của COCO có 80 lớp != 4 lớp -> không chép, học lại từ đầu.
    """
    model = DetectionModel(cfg_model.arch, nc=len(class_names), verbose=False)
    if pretrained_path:
        src = torch.load(pretrained_path, map_location="cpu", weights_only=False)["model"].float().state_dict()
        dst = model.state_dict()
        matched = {k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape}
        model.load_state_dict(matched, strict=False)
        note = "" if len(matched) == len(dst) else " (phần còn lại: lớp phân loại khác số lớp, khởi tạo mới)"
        logger.info(f"Pretrained {pretrained_path}: chép {len(matched)}/{len(dst)} tensor{note}")

    model.names = dict(enumerate(class_names))
    # v8DetectionLoss đọc trọng số 3 thành phần loss từ model.args
    model.args = SimpleNamespace(box=cfg_model.box, cls=cfg_model.cls, dfl=cfg_model.dfl)

    for i, layer in enumerate(model.model):
        for name, p in layer.named_parameters():
            frozen = ".dfl" in f".{name}" or (cfg_model.freeze_backbone and i < cfg_model.backbone_layers)
            p.requires_grad = not frozen  # lớp DFL là phép tính cố định, ultralytics cũng luôn đóng băng

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model {cfg_model.arch}: {total / 1e6:.2f}M tham số, train được {trainable / 1e6:.2f}M "
                f"(freeze_backbone={cfg_model.freeze_backbone})")
    return model



# ==========================================================================================
# 7. LOSS: bọc v8DetectionLoss theo hợp đồng (loss, loss_dict)
# ==========================================================================================
class DetectionLoss(nn.Module):
    """
    Loss YOLOv8 = box * CIoU (vị trí khung) + cls * BCE (đúng lớp) + dfl * DFL (biên khung sắc nét).
    Khung dự đoán được gán cho khung thật bằng Task-Aligned Assigner (bên trong v8DetectionLoss).
    Ảnh không có khung nào vẫn hợp lệ (dạy model "chỗ này không có xe").
    """

    def __init__(self, model: DetectionModel):
        super().__init__()
        self.criterion = v8DetectionLoss(model)  # đọc stride, số lớp, model.args từ model

    def forward(self, preds, batch: dict):
        loss, items = self.criterion(preds, batch)  # loss: [box, cls, dfl] x batch_size; items: [box, cls, dfl] / ảnh
        if isinstance(items, dict):                  # ultralytics 8.4 trả dict {"box_loss", "cls_loss", "dfl_loss"}
            items = torch.stack(list(items.values()))
        items = items.detach().float()
        loss_dict = {"total_loss": items.sum().item(), "box": items[0].item(), "cls": items[1].item(),
                     "dfl": items[2].item(), "valid_count": int(batch["cls"].numel())}
        return loss.sum(), loss_dict



# ==========================================================================================
# 8. CALLBACKS: chỉ chạy trên rank 0, giao tiếp với trainer QUA TrainerControl
# ==========================================================================================
class Callback:
    def on_train_begin(self, cfg, state, control, logs=None, **kwargs):
        pass

    def on_epoch_end(self, cfg, state, control, logs=None, **kwargs):
        pass

    def on_train_end(self, cfg, state, control, logs=None, **kwargs):
        pass


class CallbackList:
    def __init__(self, callbacks: list, env: RuntimeEnv):
        self.callbacks, self.env = callbacks, env

    def _call(self, event: str, cfg, state, control, logs=None, **kwargs):
        if not self.env.is_main_process:
            return
        for cb in self.callbacks:
            getattr(cb, event)(cfg, state, control, logs, **kwargs)

    def on_train_begin(self, *args, **kwargs):
        self._call("on_train_begin", *args, **kwargs)

    def on_epoch_end(self, *args, **kwargs):
        self._call("on_epoch_end", *args, **kwargs)

    def on_train_end(self, *args, **kwargs):
        self._call("on_train_end", *args, **kwargs)


class ModelCheckpoint(Callback):
    """monitor tăng -> bật control.should_save. Trainer mới là nơi lưu file."""

    def on_epoch_end(self, cfg, state, control, logs=None, **kwargs):
        value = logs[cfg.callback.monitor]
        if value > state.best_metric:
            state.best_metric, state.best_epoch = value, state.epoch
            control.should_save = True


class EarlyStopping(Callback):
    """monitor không tăng sau `patience` epoch (không tính `warmup_epochs` đầu) -> dừng."""

    def __init__(self, cfg: AppConfig):
        self.patience = cfg.callback.early_stopping_patience
        self.warmup = cfg.callback.early_stopping_warmup_epochs
        self.best, self.wait = -math.inf, 0
        if self.warmup >= cfg.training.num_train_epochs:
            logger.warning(f"early_stopping_warmup_epochs={self.warmup} >= num_train_epochs="
                           f"{cfg.training.num_train_epochs}: EarlyStopping sẽ không bao giờ kích hoạt")

    def on_epoch_end(self, cfg, state, control, logs=None, **kwargs):
        value = logs[cfg.callback.monitor]
        if value > self.best:
            self.best, self.wait = value, 0
            return
        if state.epoch <= self.warmup:
            return
        self.wait += 1
        if self.wait >= self.patience:
            control.should_training_stop = True
            logger.info(f"EarlyStopping: {cfg.callback.monitor} không tăng {self.patience} epoch -> dừng ở epoch {state.epoch}")


class CSVLogger(Callback):
    """Ghi logs/training_logs.csv, cột cố định lấy từ epoch đầu tiên."""

    def __init__(self, paths: RunPaths):
        self.path = paths.log_dir / "training_logs.csv"
        self.columns = None

    def on_epoch_end(self, cfg, state, control, logs=None, **kwargs):
        if self.columns is None:
            self.columns = ["epoch", *logs.keys()]
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.columns)
        row = {"epoch": state.epoch, **logs}
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([f"{row[c]:.6g}" if isinstance(row[c], float) else row[c] for c in self.columns])



# ==========================================================================================
# 9. TRAINER: BaseTrainer (vòng lặp chung) + YoloDetectionTrainer (phần riêng của bài toán)
# ==========================================================================================
class BaseTrainer(ABC):
    def __init__(self, cfg: AppConfig, env: RuntimeEnv, model, loss_fn, evaluator,
                 train_loader, val_loader, paths: RunPaths, callbacks: CallbackList):
        self.cfg, self.env, self.paths = cfg, env, paths
        self.raw_model = model  # model gốc (không bọc DDP): dùng cho optimizer, EMA, lưu file
        self.model = DDP(model, device_ids=[env.local_rank]) if env.is_distributed else model
        self.loss_fn, self.evaluator, self.callbacks = loss_fn, evaluator, callbacks
        self.train_loader, self.val_loader = train_loader, val_loader
        self.state, self.control = TrainerState(), TrainerControl()

        self.optimizer = self.configure_optimizers()
        self.scheduler = self.configure_scheduler()
        self.scaler = torch.amp.GradScaler(env.device.type, enabled=env.amp_enabled)
        self.ema = ModelEMA(model, decay=cfg.training.ema_decay)

    # ---------- phần riêng của từng bài toán ----------
    @abstractmethod
    def configure_optimizers(self) -> torch.optim.Optimizer: ...

    @abstractmethod
    def training_step(self, batch: dict): ...

    @abstractmethod
    def evaluation_step(self, model, batch: dict): ...

    # ---------- phần chung ----------
    def _batches_per_epoch(self) -> int:
        n, cap = len(self.train_loader), self.cfg.training.max_steps_per_epoch
        return min(n, cap) if cap else n

    def configure_scheduler(self):
        """Theo từng lần optimizer.step(): warmup tuyến tính -> cosine giảm xuống final_lr_ratio."""
        t = self.cfg.training
        steps_per_epoch = math.ceil(self._batches_per_epoch() / t.gradient_accumulation_steps)
        total = max(1, t.num_train_epochs * steps_per_epoch)
        warmup = max(1, int(t.warmup_epochs * steps_per_epoch))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return max(step / warmup, 1e-3)
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return t.final_lr_ratio + (1 - t.final_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _optimizer_step(self) -> None:
        """AMP đúng thứ tự: (scale -> backward đã làm) -> unscale_ -> clip -> step -> update."""
        self.scaler.unscale_(self.optimizer)  # trả gradient về thang thật trước khi cắt
        torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.training.max_grad_norm)
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)  # gradient có inf/NaN (float16 tràn số) -> scaler TỰ BỎ QUA bước này
        self.scaler.update()              # ...và giảm scale -> lần sau không tràn nữa
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.get_scale() < scale_before:
            return                        # bước bị bỏ qua: không cập nhật EMA / lr / đếm bước
        self.ema.update(self.raw_model)
        self.scheduler.step()
        self.state.global_step += 1

    def train_one_epoch(self) -> dict:
        self.model.train()
        meters = {k: MeanMetric().to(self.env.device) for k in ("total_loss", "box", "cls", "dfl")}
        accum = self.cfg.training.gradient_accumulation_steps
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(self.train_loader):
            if step >= self._batches_per_epoch():
                break
            batch = self.env.to_device(batch)
            with torch.autocast(device_type=self.env.device.type, enabled=self.env.amp_enabled):
                loss, loss_dict = self.training_step(batch)
            self.scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                self._optimizer_step()
            for k, m in meters.items():
                m.update(loss_dict[k])
        return {k: m.compute().item() for k, m in meters.items()}  # MeanMetric tự lấy trung bình qua các GPU

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        """Đánh giá bằng model EMA. Mỗi GPU chấm 1 phần tập val, torchmetrics tự gộp kết quả."""
        model = self.ema.ema
        model.eval()
        self.evaluator.reset()
        for step, batch in enumerate(loader):
            if self.cfg.training.max_steps_per_epoch and step >= self.cfg.training.max_steps_per_epoch:
                break
            batch = self.env.to_device(batch)
            with torch.autocast(device_type=self.env.device.type, enabled=self.env.amp_enabled):
                preds, loss_dict = self.evaluation_step(model, batch)
            self.evaluator.update(preds, loss_dict, batch)
        return self.evaluator.compute()

    def save_checkpoint(self, path: Path) -> None:
        """Lưu model EMA theo định dạng ultralytics -> YOLO(path) dùng được ngay cho demo / predict."""
        ckpt = {
            "model": copy.deepcopy(self.ema.ema).half(),
            "epoch": self.state.epoch,
            "best_metric": self.state.best_metric,
            "train_args": {"imgsz": self.cfg.data.imgsz, "task": "detect"},
            "date": datetime.datetime.now().isoformat(),
        }
        torch.save(ckpt, path)

    @staticmethod
    def _flatten_dict(d: dict, prefix: str = "") -> dict:
        """{"val": {"map": .., "per_class": {"bus": {"ap": ..}}}} -> {"val_map": .., "val_per_class_bus_ap": ..}"""
        out = {}
        for k, v in d.items():
            key = f"{prefix}_{'e2e' if k == 'end_to_end' else k}" if prefix else k
            if isinstance(v, dict):
                out.update(BaseTrainer._flatten_dict(v, key))
            else:
                out[key] = v
        return out

    def _broadcast_stop(self) -> bool:
        """Rank 0 quyết định dừng -> báo cho mọi GPU, nếu không các GPU khác sẽ chờ mãi."""
        flag = torch.tensor([int(self.control.should_training_stop)], device=self.env.device)
        if self.env.is_distributed:
            dist.broadcast(flag, src=0)
        return bool(flag.item())

    def fit(self) -> TrainerState:
        t = self.cfg.training
        self.callbacks.on_train_begin(self.cfg, self.state, self.control)
        for epoch in range(1, t.num_train_epochs + 1):
            self.state.epoch = epoch
            if isinstance(self.train_loader.sampler, DistributedSampler):
                self.train_loader.sampler.set_epoch(epoch)  # mỗi epoch xáo trộn khác nhau trên mọi GPU

            train_logs = self.train_one_epoch()
            val_logs = self.evaluate(self.val_loader)
            logs = self._flatten_dict({"train": train_logs, "val": val_logs})
            logs.update({f"lr_{g['name'].split('_')[0]}": g["lr"] for g in self.optimizer.param_groups
                         if g["name"].endswith("_decay") and "no_decay" not in g["name"]})  # lr_backbone, lr_head

            if self.env.is_main_process:
                logger.info(f"Epoch {epoch}/{t.num_train_epochs} - train_loss {logs['train_total_loss']:.4f} - "
                            f"val_loss {logs['val_total_loss']:.4f} - val_map50 {logs['val_map50']:.4f} - "
                            f"val_map {logs['val_map']:.4f}")
                self.state.log_history.append({"epoch": epoch, **logs})
                self.callbacks.on_epoch_end(self.cfg, self.state, self.control, logs)
                if self.control.should_save:
                    self.save_checkpoint(self.paths.best_model_path)
                    logger.info(f"  -> best mới ({self.cfg.callback.monitor}={self.state.best_metric:.4f}), "
                                f"đã lưu {self.paths.best_model_path}")
                    self.control.should_save = False
                self.save_checkpoint(self.paths.last_model_path)
            if self._broadcast_stop():
                break
        self.callbacks.on_train_end(self.cfg, self.state, self.control)
        return self.state


class YoloDetectionTrainer(BaseTrainer):
    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        AdamW với 4 nhóm tham số = {backbone, head} x {decay, no_decay}:
            backbone (layer 0-9)      : lr = backbone_lr (nhỏ, giữ kiến thức COCO)
            neck + head (layer 10-21) : lr = head_lr (lớn, học 4 lớp mới)
            no_decay = bias + BatchNorm (tham số 1 chiều): không phạt weight_decay
        """
        t, m = self.cfg.training, self.cfg.model
        backbone_ids = {id(p) for p in self.raw_model.model[: m.backbone_layers].parameters()}
        groups = {}
        for p in self.raw_model.parameters():
            if not p.requires_grad:
                continue
            part = "backbone" if id(p) in backbone_ids else "head"
            kind = "no_decay" if p.ndim <= 1 else "decay"
            groups.setdefault((part, kind), []).append(p)
        lr = {"backbone": t.backbone_lr, "head": t.head_lr}
        param_groups = [{"params": ps, "lr": lr[part], "weight_decay": t.weight_decay if kind == "decay" else 0.0,
                         "name": f"{part}_{kind}"} for (part, kind), ps in groups.items()]
        for g in param_groups:
            logger.debug(f"param group {g['name']}: {len(g['params'])} tensor, lr={g['lr']}, wd={g['weight_decay']}")
        return torch.optim.AdamW(param_groups, betas=t.betas)

    def training_step(self, batch: dict):
        preds = self.model(batch["img"])  # train mode: 3 bản đồ đặc trưng (stride 8, 16, 32)
        return self.loss_fn(preds, batch)

    def evaluation_step(self, model, batch: dict):
        preds = model(batch["img"])       # eval mode: (khung đã giải mã, bản đồ đặc trưng)
        _, loss_dict = self.loss_fn(preds, batch)
        return preds, loss_dict



# ==========================================================================================
# 10. EVALUATOR: NMS -> mAP (torchmetrics) + loss trung bình + confusion matrix
# ==========================================================================================
class DetectionEvaluator:
    """
    reset() -> update(preds, loss_dict, batch) cho từng batch -> compute()
    compute() = {"total_loss", "box", "cls", "dfl", "map", "map50", "map75", "per_class": {lớp: {"ap", "ap50"}}}
        map  = mAP50-95: trung bình AP ở 10 ngưỡng IoU 0.50, 0.55, ..., 0.95 (khung phải KHÍT)
        map50 = AP ở IoU 0.5 (khung chỉ cần trùng một nửa)
    sync=True : nhiều GPU tự gộp kết quả (dùng cho val trong lúc train)
    sync=False: chỉ 1 tiến trình chấm (dùng cho test cuối, tránh ảnh bị nhân đôi bởi DistributedSampler)
    class_map : model gốc COCO -> {id COCO: id của ta}, các lớp khác bị bỏ
    """

    LOSS_KEYS = ("total_loss", "box", "cls", "dfl")

    def __init__(self, class_names: list, cfg_eval: EvalConfig, device, sync: bool = True,
                 class_map: dict | None = None, with_confusion: bool = False):
        self.names, self.cfg, self.device = class_names, cfg_eval, device
        self.nc = len(class_names)
        self.class_map = class_map
        self.with_confusion = with_confusion
        kw = {"box_format": "xyxy", "iou_type": "bbox", "class_metrics": True, "sync_on_compute": sync}
        self.map_metric = MeanAveragePrecision(**kw).to(device)
        self.map50_metric = MeanAveragePrecision(iou_thresholds=[0.5], **kw).to(device)  # để lấy AP50 từng lớp
        self.loss_meters = {k: MeanMetric(sync_on_compute=sync).to(device) for k in self.LOSS_KEYS}
        if class_map:
            self.lookup = torch.full((max(class_map) + 1,), -1, dtype=torch.long, device=device)
            for src, dst in class_map.items():
                self.lookup[src] = dst
        self.reset()

    def reset(self) -> None:
        self.map_metric.reset()
        self.map50_metric.reset()
        for m in self.loss_meters.values():
            m.reset()
        self.confusion = np.zeros((self.nc + 1, self.nc + 1), dtype=int)

    def update(self, preds, loss_dict: dict | None, batch: dict) -> None:
        dets = non_max_suppression(preds, self.cfg.conf, self.cfg.iou, max_det=self.cfg.max_det,
                                   classes=list(self.class_map) if self.class_map else None)
        size = batch["img"].shape[-1]
        pred_list, target_list = [], []
        for i, det in enumerate(dets):  # det: [n, 6] = x1 y1 x2 y2 conf cls (pixel của ảnh đầu vào)
            det = det.float()
            labels = det[:, 5].long()
            if self.class_map:
                labels = self.lookup[labels]
            m = batch["batch_idx"] == i
            gt_boxes = batch["bboxes"][m] * size
            gt_xyxy = torch.cat([gt_boxes[:, :2] - gt_boxes[:, 2:] / 2, gt_boxes[:, :2] + gt_boxes[:, 2:] / 2], 1)
            gt_cls = batch["cls"][m].long()
            pred_list.append({"boxes": det[:, :4], "scores": det[:, 4], "labels": labels})
            target_list.append({"boxes": gt_xyxy, "labels": gt_cls})
            if self.with_confusion:
                self._update_confusion(det[:, :4], det[:, 4], labels, gt_xyxy, gt_cls)
        self.map_metric.update(pred_list, target_list)
        self.map50_metric.update(pred_list, target_list)
        if loss_dict is not None:
            for k, m in self.loss_meters.items():
                m.update(loss_dict[k], weight=max(loss_dict["valid_count"], 1))

    def _update_confusion(self, boxes, scores, labels, gt_xyxy, gt_cls) -> None:
        """Hàng = lớp THẬT (hàng cuối = nền: báo nhầm), cột = lớp ĐOÁN (cột cuối = bỏ sót)."""
        keep = scores >= self.cfg.cm_conf
        boxes, labels = boxes[keep], labels[keep]
        matched_p, matched_g = set(), set()
        if len(boxes) and len(gt_xyxy):
            iou = box_iou(gt_xyxy, boxes)
            pairs = (iou >= self.cfg.cm_iou).nonzero().tolist()
            for g, p in sorted(pairs, key=lambda gp: -iou[gp[0], gp[1]].item()):  # ghép cặp IoU cao trước
                if g not in matched_g and p not in matched_p:
                    matched_g.add(g)
                    matched_p.add(p)
                    self.confusion[gt_cls[g], labels[p]] += 1
        for g in range(len(gt_xyxy)):
            if g not in matched_g:
                self.confusion[gt_cls[g], self.nc] += 1
        for p in range(len(boxes)):
            if p not in matched_p:
                self.confusion[self.nc, labels[p]] += 1

    @staticmethod
    def _per_class(result: dict) -> dict:
        classes = result["classes"].view(-1).tolist()
        return dict(zip(classes, result["map_per_class"].view(-1).tolist()))

    def compute(self) -> dict:
        r, r50 = self.map_metric.compute(), self.map50_metric.compute()
        ap, ap50 = self._per_class(r), self._per_class(r50)

        def clean(x):  # NaN (chưa có dữ liệu / lớp vắng mặt) -> 0.0
            x = float(x)
            return 0.0 if math.isnan(x) or x < 0 else x

        # model gốc không tính loss (loss_dict=None) -> loss = 0.0, không gọi compute() trên metric rỗng
        out = {k: clean(m.compute()) if m.update_count else 0.0 for k, m in self.loss_meters.items()}
        out.update({"map": clean(r["map"]), "map50": clean(r["map_50"]), "map75": clean(r["map_75"])})
        out["per_class"] = {n: {"ap": clean(ap.get(i, 0.0)), "ap50": clean(ap50.get(i, 0.0))}
                            for i, n in enumerate(self.names)}
        return out


@torch.no_grad()
def evaluate_model(model, loader, evaluator: DetectionEvaluator, env: RuntimeEnv, loss_fn=None) -> dict:
    """Chấm 1 model trên 1 loader (dùng cho test cuối và model gốc). loss_fn=None: bỏ qua loss."""
    model.eval()
    evaluator.reset()
    for batch in loader:
        batch = env.to_device(batch)
        with torch.autocast(device_type=env.device.type, enabled=env.amp_enabled):
            preds = model(batch["img"])
            loss_dict = loss_fn(preds, batch)[1] if loss_fn is not None else None
        evaluator.update(preds, loss_dict, batch)
    return evaluator.compute()



# ==========================================================================================
# 11. LOADERS: Dataset -> DataLoader (DistributedSampler khi chạy nhiều GPU)
# ==========================================================================================
def get_loader(dataset, batch_size: int, env: RuntimeEnv, is_train: bool, num_workers: int,
               distributed: bool = True) -> DataLoader:
    """
    DistributedSampler chia tập dữ liệu thành world_size phần, mỗi GPU 1 phần không trùng nhau.
    Lưu ý: nếu số ảnh không chia hết cho số GPU, sampler ĐỆM thêm ảnh lặp -> số liệu val lệch rất nhẹ.
    Số liệu test cuối được chấm bằng 1 tiến trình (distributed=False) nên không bị ảnh hưởng.
    """
    sampler = None
    if env.is_distributed and distributed:
        sampler = DistributedSampler(dataset, shuffle=is_train, drop_last=is_train)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=is_train and sampler is None,
                      num_workers=num_workers, pin_memory=env.device.type == "cuda", drop_last=is_train,
                      collate_fn=detection_collate, persistent_workers=num_workers > 0)


def data_ingestion(cfg: AppConfig, env: RuntimeEnv):
    d, bs, nw = cfg.data, cfg.training.batch_size_per_gpu, cfg.data.num_workers
    datasets = {
        "train": VehicleDetectionDataset(d.root, d.train_split, d, is_train=True),
        "val": VehicleDetectionDataset(d.root, d.val_split, d, is_train=False),
        "test": VehicleDetectionDataset(d.root, d.test_split, d, is_train=False),
    }
    loaders = {
        "train": get_loader(datasets["train"], bs, env, is_train=True, num_workers=nw),
        "val": get_loader(datasets["val"], bs, env, is_train=False, num_workers=nw),
        "test": get_loader(datasets["test"], bs, env, is_train=False, num_workers=nw, distributed=False),
    }
    return datasets, loaders



# ==========================================================================================
# 12. PLOTTING: biểu đồ cho báo cáo (CHỈ rank 0 gọi)
# ==========================================================================================
def setup_plot_style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "savefig.dpi": 300,
                         "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})


def plot_training_curves(history: list, paths: RunPaths) -> Path:
    """Trái: loss train (nét liền xanh) và val (nét đứt đỏ). Phải: mAP50 và mAP50-95 trên val."""
    setup_plot_style()
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [h["train_total_loss"] for h in history], "-", color="tab:blue", label="train")
    ax1.plot(epochs, [h["val_total_loss"] for h in history], "--", color="tab:red", label="val")
    ax1.set(title="Loss (box + cls + dfl)", xlabel="Epoch", ylabel="Loss")
    ax2.plot(epochs, [h["val_map50"] for h in history], "--", color="tab:red", label="val mAP50")
    ax2.plot(epochs, [h["val_map"] for h in history], "--", color="tab:orange", label="val mAP50-95")
    ax2.set(title="mAP trên tập val", xlabel="Epoch", ylabel="mAP")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend()
    out = paths.run_dir / "training_curves.pdf"
    fig.savefig(out)                       # PDF cho báo cáo
    fig.savefig(out.with_suffix(".png"))   # PNG để xem nhanh trong notebook
    plt.close(fig)
    return out


def plot_confusion_matrix(cm: np.ndarray, class_names: list, out: Path, title: str) -> Path:
    """Màu = tỉ lệ trong HÀNG (xe thật lớp đó bị đoán thành gì), số trong ô = số khung."""
    setup_plot_style()
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names) + 1), [*class_names, "missed"], rotation=45, ha="right")
    ax.set_yticks(range(len(class_names) + 1), [*class_names, "background"])
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    return out



# ==========================================================================================
# 13. MAIN: ghép mọi khối theo thứ tự
# ==========================================================================================
def banner(title: str) -> None:
    logger.info("+" * 20 + f" {title} " + "+" * 20)


# (cờ dòng lệnh, kiểu, nhóm config, tên trường): ghi đè config cho 1 lần chạy mà không sửa Khối 4
CLI_OVERRIDES = [
    ("--data-root", str, "data", "root"),
    ("--night-prob", float, "data", "night_prob"),
    ("--num-workers", int, "data", "num_workers"),
    ("--pretrained", str, "model", "pretrained"),
    ("--epochs", int, "training", "num_train_epochs"),
    ("--batch-size", int, "training", "batch_size_per_gpu"),
    ("--backbone-lr", float, "training", "backbone_lr"),
    ("--head-lr", float, "training", "head_lr"),
    ("--warmup-epochs", float, "training", "warmup_epochs"),
    ("--max-steps-per-epoch", int, "training", "max_steps_per_epoch"),
    ("--compare-baseline", int, "eval", "compare_baseline"),  # 0 = tắt so với model gốc COCO
    ("--run-name", str, "logging", "run_name"),
    ("--artifact-path", str, "logging", "artifact_path"),
]


def apply_cli_overrides(cfg: AppConfig) -> AppConfig:
    """Không truyền cờ nào -> giữ nguyên giá trị trong Khối 4."""
    ap = argparse.ArgumentParser()
    for flag, typ, section, name in CLI_OVERRIDES:
        ap.add_argument(flag, type=typ, help=f"{section}.{name}")
    args = vars(ap.parse_args())
    for flag, typ, section, name in CLI_OVERRIDES:
        value = args[flag.lstrip("-").replace("-", "_")]
        if value is not None:
            setattr(getattr(cfg, section), name, bool(value) if name == "compare_baseline" else value)
    return cfg


def log_metrics_table(title: str, res: dict) -> None:
    logger.info(f"{title}: mAP50={res['map50']:.4f}  mAP50-95={res['map']:.4f}  mAP75={res['map75']:.4f}")
    logger.info(f"  {'lớp':<12}{'AP50':>8}{'AP50-95':>9}")
    for name, v in res["per_class"].items():
        logger.info(f"  {name:<12}{v['ap50']:>8.4f}{v['ap']:>9.4f}")


def run_final_test(cfg: AppConfig, env: RuntimeEnv, paths: RunPaths, test_loader, loss_fn, pretrained_path) -> dict:
    """CHỈ rank 0: chấm best model trên tập test, rồi chấm model gốc trên CÙNG tập test để so sánh."""
    ft_model = torch.load(paths.best_model_path, map_location=env.device, weights_only=False)["model"].float()
    ft_eval = DetectionEvaluator(CLASS_NAMES, cfg.eval, env.device, sync=False, with_confusion=True)
    results = {"finetuned": evaluate_model(ft_model, test_loader, ft_eval, env, loss_fn)}
    log_metrics_table("FINE-TUNED (test)", results["finetuned"])
    plot_confusion_matrix(ft_eval.confusion, CLASS_NAMES, paths.run_dir / "confusion_matrix_test.pdf",
                          f"Fine-tuned | test | conf {cfg.eval.cm_conf}")
    results["finetuned_confusion"] = ft_eval.confusion.tolist()

    if cfg.eval.compare_baseline:
        base_model = torch.load(pretrained_path, map_location=env.device, weights_only=False)["model"].float()
        base_eval = DetectionEvaluator(CLASS_NAMES, cfg.eval, env.device, sync=False,
                                       class_map=cfg.eval.baseline_class_map, with_confusion=True)
        results["baseline"] = evaluate_model(base_model, test_loader, base_eval, env)
        results["baseline_confusion"] = base_eval.confusion.tolist()
        log_metrics_table(f"MODEL GỐC {cfg.model.pretrained} (test)", results["baseline"])
        plot_confusion_matrix(base_eval.confusion, CLASS_NAMES, paths.run_dir / "confusion_matrix_test_baseline.pdf",
                              f"Baseline {cfg.model.pretrained} | test | conf {cfg.eval.cm_conf}")
        ft, base = results["finetuned"], results["baseline"]
        logger.info(f"  {'lớp':<12}{'gốc':>8}{'fine-tune':>11}{'chênh':>9}   (AP50-95, + là fine-tune tốt hơn)")
        for name in CLASS_NAMES:
            b, f = base["per_class"][name]["ap"], ft["per_class"][name]["ap"]
            logger.info(f"  {name:<12}{b:>8.4f}{f:>11.4f}{f - b:>+9.4f}")
        logger.info(f"  {'TỔNG':<12}{base['map']:>8.4f}{ft['map']:>11.4f}{ft['map'] - base['map']:>+9.4f}")

    with open(paths.run_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


def main():
    ddp_setup()
    cfg = apply_cli_overrides(AppConfig())
    env = RuntimeEnv(use_amp=cfg.training.use_amp)
    seed_everything(cfg.training.seed + env.global_rank)  # mỗi GPU 1 seed khác -> augment khác nhau

    name = [generate_run_name(cfg) if env.is_main_process else None]
    if env.is_distributed:
        dist.broadcast_object_list(name, src=0)  # mọi rank ghi vào CÙNG 1 thư mục run
    paths = RunPaths.from_cfg(cfg, name[0])
    if env.is_main_process:
        paths.mkdirs()
    if env.is_distributed:
        dist.barrier()
    setup_ddp_loguru(env, paths)

    try:
        banner("CONFIG")
        logger.info(f"world_size={env.world_size} device={env.device} amp={env.amp_enabled} run_dir={paths.run_dir}")
        logger.debug(f"[Rank {env.global_rank}] local_rank={env.local_rank} device={env.device}")
        if env.is_main_process:
            with open(paths.run_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(asdict(cfg), f, indent=2, ensure_ascii=False, default=str)

        banner("PREPROCESSING DATA")
        if env.is_main_process:
            DataProcessor(cfg.data, paths.log_dir).process()
            attempt_download_asset(cfg.model.pretrained)  # tải yolov8s.pt 1 lần, rank khác chờ ở barrier
        if env.is_distributed:
            dist.barrier()
        pretrained_path = attempt_download_asset(cfg.model.pretrained)

        banner("DATA")
        datasets, loaders = data_ingestion(cfg, env)
        logger.info(" | ".join(f"{k}: {len(v)} ảnh, {len(loaders[k])} batch/GPU" for k, v in datasets.items()))
        weights = get_class_weights(datasets["train"], len(CLASS_NAMES))
        logger.info("Mất cân bằng lớp (trọng số nghịch tần suất, càng lớn càng hiếm): "
                    + ", ".join(f"{n}={w:.2f}" for n, w in zip(CLASS_NAMES, weights.tolist())))

        banner("MODEL")
        model = build_model(cfg.model, CLASS_NAMES, pretrained_path).to(env.device)
        if cfg.training.use_class_weights:
            model.class_weights = weights.to(env.device)  # v8DetectionLoss tự đọc model.class_weights
        loss_fn = DetectionLoss(model)
        evaluator = DetectionEvaluator(CLASS_NAMES, cfg.eval, env.device, sync=True)
        callbacks = CallbackList([ModelCheckpoint(), EarlyStopping(cfg), CSVLogger(paths)], env)
        trainer = YoloDetectionTrainer(cfg, env, model, loss_fn, evaluator, loaders["train"], loaders["val"],
                                       paths, callbacks)

        banner("TRAINING")
        state = trainer.fit()
        logger.info(f"Xong: best {cfg.callback.monitor}={state.best_metric:.4f} ở epoch {state.best_epoch}")
        if env.is_distributed:
            dist.barrier()

        if env.is_main_process:
            banner("TEST")
            run_final_test(cfg, env, paths, loaders["test"], loss_fn, pretrained_path)
            banner("PLOTTING")
            logger.info(f"Đã lưu {plot_training_curves(state.log_history, paths)}")
        if env.is_distributed:
            dist.barrier()
        logger.info(f"Kết quả trong {paths.run_dir}")
    except Exception as e:
        logger.error(f"[Rank {env.global_rank}] Training Error: {e}")
        raise
    finally:
        if env.is_distributed and dist.is_initialized():
            destroy_process_group()


if __name__ == "__main__":
    main()