"""
Phát hiện phương tiện bằng HOG + SVM tuyến tính (Dalal & Triggs, 2005)
trên bộ Vietnamese vehicle v3 (Roboflow) - mô hình học máy truyền thống để so sánh với YOLOv8.

BẢN GPU (v3): các phần nặng chạy trên GPU bằng PyTorch, có thể dùng 2 GPU (Kaggle T4 x2):
    - Đặc trưng HOG cài đặt lại bằng PyTorch, cho kết quả trùng với skimage.feature.hog
      (cùng cách tính gradient, chia bin cứng, chuẩn hoá L2-Hys; tương quan > 0,99999).
    - Chấm điểm cửa sổ trượt = tích chập (conv2d) lưới khối HOG với trọng số SVM.
    - Xử lý theo lô: mỗi lần đưa nhiều ảnh cùng kích thước lên GPU, từng tầng kim tự tháp.
    - Trích vector HOG cho hard negative mining / hồi quy khung bao, NMS: làm luôn trên GPU.
    - Đọc ảnh, dựng kim tự tháp (cv2.resize) chạy ở luồng CPU song song, chuẩn bị lô kế tiếp
      trong lúc GPU đang tính lô hiện tại.
    - SVM và hồi quy Ridge vẫn dùng scikit-learn (vài giây / lần, không phải nút thắt).
    Không có GPU: tự chạy trên CPU (cùng code, chậm hơn).

Quy trình
    1. Trích mẫu dương  : cắt xe theo khung nhãn gốc (thêm 12,5% ngữ cảnh mỗi bên) -> resize về cửa sổ cố định.
    2. Trích mẫu âm     : vùng nền ngẫu nhiên (IoU < 0,3 với mọi xe) + xe thuộc lớp khác.
    3. Đặc trưng HOG    : 9 hướng, ô 8x8, khối 2x2, chuẩn hoá L2-Hys.
    4. SVM tuyến tính   : mỗi "thành phần" (lớp + dạng khung) một SVM; ô tô và xe buýt có 2 thành phần
                          (khung đứng / khung ngang) vì góc nhìn khác nhau.
    5. Hard negative mining: chạy bộ phát hiện trên ảnh train, lấy vùng nền bị chấm điểm cao làm mẫu âm,
                          huấn luyện lại.
    6. Phát hiện        : HOG một lần cho mỗi tầng kim tự tháp, trượt cửa sổ bước 1 ô (8 px),
                          điểm = w.x + b, hồi quy khung bao, NMS theo từng lớp, tối đa 100 khung / ảnh.
    7. Đánh giá         : torchmetrics MeanAveragePrecision - giống hệt cách nhóm đánh giá YOLOv8.

Tinh chỉnh (từ bản v2, so với v1: mAP50-95 0,099 / mAP50 0,281 / AP xe buýt 0,015)
    a. Trọng số lớp trong SVM   : mẫu dương nặng hơn sqrt(số âm / số dương) lần -> bù lớp ít mẫu (xe buýt).
    b. Tăng mẫu lớp ít dữ liệu  : lớp có < 1000 mẫu dương được thêm các bản dịch / co giãn nhẹ.
    c. Hồi quy khung bao        : Ridge từ HOG của cửa sổ -> (dx, dy, dw, dh), như DPM / R-CNN.
    d. Kim tự tháp mịn hơn      : bước tỉ lệ 1,2 -> 1,15.
    e. Ngưỡng giữ cửa sổ        : -0,7 -> -1,0.

Phần phụ (classify_crops): phân loại 4 lớp trên ảnh xe đã cắt sẵn, HOG + {LinearSVM, SVM RBF, RF, KNN}.

Chạy:  python hog_svm_vn.py --data "<thư mục bộ dữ liệu>" --out results_hog_svm_v3
       --limit 60     : chạy thử nhanh trên 60 ảnh mỗi tập
       --no-bbox-reg  : không học hồi quy khung bao
       --v1           : thiết lập bản v1 (không tinh chỉnh)
       --device cpu   : ép chạy CPU;  --batch 16 : số ảnh / lô trên GPU (giảm nếu thiếu bộ nhớ GPU)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np
import torch
import torch.nn.functional as TF
from sklearn.svm import LinearSVC

CLASS_NAMES = ["car", "motorcycle", "truck", "bus"]
CLASS_VI = ["ô tô", "xe máy", "xe tải", "xe buýt"]


# ==========================================================================================
# 1. CẤU HÌNH
# ==========================================================================================
@dataclass
class Config:
    data_root: str = "data"
    out_dir: str = "results_hog_svm_v3"
    seed: int = 0
    limit: int = 0                       # >0: chỉ dùng N ảnh đầu mỗi tập (chạy thử nhanh)
    # phần cứng
    device: str = "auto"                 # "auto": mọi GPU nhìn thấy (không có thì CPU) | "cuda:0" | "cpu"
    gpu_batch: int = 16                  # số ảnh / lô khi phát hiện trên GPU
    feat_batch: int = 2048               # số ảnh cắt / lô khi tính HOG mẫu huấn luyện
    cpu_workers: int = 4                 # số luồng CPU đọc ảnh, cắt mẫu, dựng kim tự tháp
    n_jobs: int = -1                     # số tiến trình cho Random Forest / KNN (phần phân loại ảnh cắt)
    # HOG
    cell: int = 8
    block: int = 2
    orient: int = 9
    margin: float = 0.125                # ngữ cảnh quanh xe, tỉ lệ mỗi bên
    # cửa sổ: diện tích vùng xe (không tính ngữ cảnh) cho từng lớp, số thành phần (dạng khung) mỗi lớp
    inner_area: dict = field(default_factory=lambda: {0: 48 * 48, 1: 36 * 36, 2: 48 * 48, 3: 56 * 56})
    n_comp: dict = field(default_factory=lambda: {0: 2, 1: 1, 2: 1, 3: 2})
    # mẫu huấn luyện
    min_box: int = 8                     # bỏ khung nhãn nhỏ hơn 8 px
    neg_per_img: int = 6                 # số vùng nền ngẫu nhiên / ảnh / thành phần
    small_class: int = 1000              # lớp có ít hơn số mẫu dương này thì được tăng mẫu
    n_jitter_pos: int = 4                # số bản dịch / co giãn thêm cho mỗi khung của lớp ít mẫu
    # SVM
    C: float = 0.01
    pos_weight: str = "sqrt"             # "sqrt": w = sqrt(n_âm / n_dương); "none": không cân bằng (bản v1)
    hnm_rounds: int = 2                  # số vòng hard negative mining
    hnm_imgs: int = 600                  # số ảnh train dùng cho mỗi vòng
    hnm_per_img: int = 25                # tối đa số mẫu âm khó / ảnh / thành phần
    hnm_thr: float = -1.0                # vùng nền có điểm > ngưỡng này là "mẫu âm khó"
    # hồi quy khung bao
    bbox_reg: bool = True
    n_jitter_reg: int = 6                # số cửa sổ lệch quanh mỗi khung nhãn để học hồi quy
    # phát hiện
    scale_max: float = 2.0               # phóng ảnh tối đa (để bắt xe nhỏ)
    scale_min: float = 0.15              # thu ảnh tối thiểu (để bắt xe lớn)
    scale_step: float = 1.15             # tỉ lệ giữa hai tầng kim tự tháp (v1: 1.2)
    det_thr: float = -1.0                # chỉ giữ cửa sổ có điểm SVM > ngưỡng (v1: -0.7)
    pre_nms_topk: int = 2000             # số ứng viên tốt nhất / thành phần đưa vào hồi quy + NMS
    nms_iou: float = 0.45
    max_det: int = 100


def get_devices(cfg: Config) -> list[torch.device]:
    if cfg.device == "auto":
        n = torch.cuda.device_count()
        return [torch.device(f"cuda:{i}") for i in range(n)] if n else [torch.device("cpu")]
    return [torch.device(d) for d in cfg.device.split(",")]


# ==========================================================================================
# 2. ĐỌC DỮ LIỆU (định dạng YOLO: class cx cy w h, chuẩn hoá 0-1)
# ==========================================================================================
def list_split(root: str, split: str, limit: int = 0) -> list[tuple[str, str]]:
    imgs = sorted(glob.glob(os.path.join(root, split, "images", "*")))
    if limit:
        imgs = imgs[:limit]
    out = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        out.append((p, os.path.join(root, split, "labels", stem + ".txt")))
    return out


def read_labels(path: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """-> boxes [n,4] xyxy (pixel), cls [n]"""
    if not os.path.exists(path):
        return np.zeros((0, 4), np.float32), np.zeros(0, int)
    rows = [list(map(float, l.split())) for l in open(path) if l.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros(0, int)
    a = np.array(rows, np.float32)
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return boxes, a[:, 0].astype(int)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def load_rgb(path: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


# ==========================================================================================
# 3. HOG TRÊN GPU (PyTorch) - cùng công thức với skimage.feature.hog
#    (transform_sqrt=True, gradient sai phân trung tâm, kênh màu có gradient lớn nhất,
#     chia bin cứng theo hướng 0-180 độ, trung bình trong ô, chuẩn hoá khối L2-Hys)
# ==========================================================================================
def hog_torch(x: torch.Tensor, cfg: Config) -> torch.Tensor:
    """x: [B, 3, H, W] (giá trị 0-255) -> lưới khối HOG [B, block*block*orient, n_block_row, n_block_col]."""
    cell, blk, orient = cfg.cell, cfg.block, cfg.orient
    x = x.float().sqrt()
    gr = torch.zeros_like(x)
    gc = torch.zeros_like(x)
    gr[:, :, 1:-1, :] = x[:, :, 2:, :] - x[:, :, :-2, :]
    gc[:, :, :, 1:-1] = x[:, :, :, 2:] - x[:, :, :, :-2]
    idx = (gr * gr + gc * gc).argmax(1, keepdim=True)          # kênh màu có gradient mạnh nhất
    gr, gc = gr.gather(1, idx), gc.gather(1, idx)
    mag = torch.sqrt(gr * gr + gc * gc)
    ori = torch.remainder(torch.rad2deg(torch.atan2(gr, gc)), 180.0)
    b = torch.div(ori, 180.0 / orient, rounding_mode="floor").long().clamp_(0, orient - 1)
    B, _, H, W = x.shape
    nr, nc = H // cell, W // cell
    mag, b = mag[:, :, :nr * cell, :nc * cell], b[:, :, :nr * cell, :nc * cell]
    hist = torch.zeros(B, orient, nr * cell, nc * cell, device=x.device)
    hist.scatter_(1, b, mag)
    hist = TF.avg_pool2d(hist, cell)                            # [B, orient, nr, nc]
    nbr, nbc = nr - blk + 1, nc - blk + 1
    bl = torch.cat([hist[:, :, i:i + nbr, j:j + nbc] for i in range(blk) for j in range(blk)], 1)
    eps2 = 1e-10
    bl = bl / torch.sqrt((bl * bl).sum(1, keepdim=True) + eps2)
    bl = bl.clamp(max=0.2)
    bl = bl / torch.sqrt((bl * bl).sum(1, keepdim=True) + eps2)
    return bl


def to_tensor(arr: np.ndarray, dev: torch.device) -> torch.Tensor:
    """[B, H, W, 3] uint8 -> [B, 3, H, W] trên thiết bị."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if dev.type == "cuda":
        t = t.pin_memory().to(dev, non_blocking=True)
    return t.permute(0, 3, 1, 2)


@torch.inference_mode()
def hog_feats(patches: np.ndarray, cfg: Config, dev: torch.device) -> np.ndarray:
    """Ảnh cắt cùng kích thước [N, h, w, 3] -> vector HOG [N, D] (cùng thứ tự với skimage .ravel())."""
    if len(patches) == 0:
        return np.zeros((0, 0), np.float32)
    out = []
    for i in range(0, len(patches), cfg.feat_batch):
        f = hog_torch(to_tensor(patches[i:i + cfg.feat_batch], dev), cfg)
        out.append(f.permute(0, 2, 3, 1).reshape(f.shape[0], -1).cpu().numpy())
    return np.concatenate(out)


# ==========================================================================================
# 4. THÀNH PHẦN (lớp + dạng khung)
# ==========================================================================================
@dataclass
class Component:
    cls: int
    aspect: float          # w/h của vùng xe
    win_w: int             # kích thước cửa sổ (đã gồm ngữ cảnh), bội số của cell
    win_h: int
    w: np.ndarray | None = None       # trọng số SVM [n_block_row, n_block_col, block*block*orient]
    b: float = 0.0
    reg_w: np.ndarray | None = None   # hồi quy khung bao [4, D] -> (dx, dy, dw, dh)
    reg_b: np.ndarray | None = None   # [4]


def build_components(cfg: Config, train_items) -> list[Component]:
    """Chia tỉ lệ khung (log w/h) của từng lớp thành n_comp nhóm theo phân vị -> mỗi nhóm một cửa sổ."""
    ar = {c: [] for c in range(len(CLASS_NAMES))}
    for img_p, lab_p in train_items:
        boxes, cls = read_labels(lab_p, 640, 640)
        for bx, c in zip(boxes, cls):
            bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            if bw >= cfg.min_box and bh >= cfg.min_box:
                ar[c].append(math.log(bw / bh))
    comps = []
    for c, vals in ar.items():
        v = np.sort(np.array(vals))
        for g in np.array_split(v, cfg.n_comp[c]):
            a = float(math.exp(np.median(g)))
            iw, ih = math.sqrt(cfg.inner_area[c] * a), math.sqrt(cfg.inner_area[c] / a)
            ww = max(2 * cfg.cell, int(round(iw * (1 + 2 * cfg.margin) / cfg.cell)) * cfg.cell)
            wh = max(2 * cfg.cell, int(round(ih * (1 + 2 * cfg.margin) / cfg.cell)) * cfg.cell)
            comps.append(Component(c, a, ww, wh))
    return comps


def assign_comp(comps: list[Component], c: int, bw: float, bh: float) -> int:
    idx = [i for i, cp in enumerate(comps) if cp.cls == c]
    la = math.log(bw / bh)
    return min(idx, key=lambda i: abs(math.log(comps[i].aspect) - la))


PAD = 160  # đệm biên ảnh để cắt được vùng tràn ra ngoài


def crop_window(img_pad: np.ndarray, box: np.ndarray, comp: Component, cfg: Config) -> np.ndarray:
    """Cắt vùng xe + ngữ cảnh, resize về cửa sổ của thành phần."""
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * cfg.margin, (y2 - y1) * cfg.margin
    x1, y1, x2, y2 = x1 - mw + PAD, y1 - mh + PAD, x2 + mw + PAD, y2 + mh + PAD
    H, W = img_pad.shape[:2]
    x1, y1 = int(max(0, math.floor(x1))), int(max(0, math.floor(y1)))
    x2, y2 = int(min(W, math.ceil(x2))), int(min(H, math.ceil(y2)))
    patch = img_pad[y1:y2, x1:x2]
    return cv2.resize(patch, (comp.win_w, comp.win_h), interpolation=cv2.INTER_AREA
                      if patch.shape[1] > comp.win_w else cv2.INTER_LINEAR)


# ==========================================================================================
# 5. TRÍCH MẪU HUẤN LUYỆN (CPU cắt ảnh song song -> GPU tính HOG theo lô)
# ==========================================================================================
def jitter_box(rng, g: np.ndarray, aspect: float | None, shift: float, scale: float) -> np.ndarray:
    """Khung lệch quanh khung g: dịch tâm ~ N(0, shift) x kích thước, co giãn ~ exp(N(0, scale)).
    aspect=None: giữ tỉ lệ của g; aspect=a: ép tỉ lệ w/h = a (giống cửa sổ trượt của thành phần)."""
    gw, gh = g[2] - g[0], g[3] - g[1]
    gx, gy = g[0] + gw / 2, g[1] + gh / 2
    if aspect is None:
        pw, ph = gw, gh
    else:
        ph = math.sqrt(gw * gh / aspect)
        pw = ph * aspect
    k = math.exp(rng.normal(0, scale))
    pw, ph = pw * k, ph * k
    px, py = gx + rng.normal(0, shift) * gw, gy + rng.normal(0, shift) * gh
    return np.array([px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2], np.float32)


def reg_target(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Mục tiêu hồi quy (như R-CNN): độ lệch tâm chuẩn hoá theo kích thước + log tỉ lệ rộng, cao."""
    pw, ph = p[2] - p[0], p[3] - p[1]
    gw, gh = g[2] - g[0], g[3] - g[1]
    return np.array([(g[0] + gw / 2 - p[0] - pw / 2) / pw, (g[1] + gh / 2 - p[1] - ph / 2) / ph,
                     math.log(gw / pw), math.log(gh / ph)], np.float32)


def _patches_one_image(img_p, lab_p, comps, cfg, seed, small):
    """-> dict: pos[ci], neg[ci], reg[ci] = list ảnh cắt; regt[ci] = list mục tiêu hồi quy."""
    rng = np.random.default_rng(seed)
    img = load_rgb(img_p)
    H, W = img.shape[:2]
    img_pad = cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)
    boxes, cls = read_labels(lab_p, W, H)
    n = len(comps)
    out = {k: {i: [] for i in range(n)} for k in ("pos", "neg", "reg", "regt")}
    for bx, c in zip(boxes, cls):
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        if bw < cfg.min_box or bh < cfg.min_box:
            continue
        ci = assign_comp(comps, c, bw, bh)
        patch = crop_window(img_pad, bx, comps[ci], cfg)
        out["pos"][ci] += [patch, patch[:, ::-1].copy()]                    # gốc + lật ngang
        if c in small:                                                      # (b) tăng mẫu lớp ít dữ liệu
            got = 0
            for _ in range(4 * cfg.n_jitter_pos):
                if got >= cfg.n_jitter_pos:
                    break
                jb = jitter_box(rng, bx, None, 0.04, 0.06)
                if box_iou(jb[None], bx[None])[0, 0] < 0.7:
                    continue
                jp = crop_window(img_pad, jb, comps[ci], cfg)
                out["pos"][ci].append(jp[:, ::-1].copy() if rng.random() < 0.5 else jp)
                got += 1
        if cfg.bbox_reg:                                                    # (c) mẫu cho hồi quy khung bao
            got = 0
            for _ in range(4 * cfg.n_jitter_reg):
                if got >= cfg.n_jitter_reg:
                    break
                p = jitter_box(rng, bx, comps[ci].aspect, 0.10, 0.12)
                if box_iou(p[None], bx[None])[0, 0] < 0.5:
                    continue
                out["reg"][ci].append(crop_window(img_pad, p, comps[ci], cfg))
                out["regt"][ci].append(reg_target(p, bx))
                got += 1
        for cj, cp in enumerate(comps):                                     # xe lớp khác = mẫu âm
            if cp.cls != c:
                out["neg"][cj].append(crop_window(img_pad, bx, cp, cfg))
    for ci, cp in enumerate(comps):                                         # vùng nền ngẫu nhiên
        got, tries = 0, 0
        while got < cfg.neg_per_img and tries < 50:
            tries += 1
            ih = math.exp(rng.uniform(math.log(20), math.log(420)))
            iw = ih * cp.aspect
            if iw > W or ih > H:
                continue
            x1, y1 = rng.uniform(0, W - iw), rng.uniform(0, H - ih)
            nb = np.array([[x1, y1, x1 + iw, y1 + ih]], np.float32)
            if len(boxes) and box_iou(nb, boxes).max() > 0.3:
                continue
            out["neg"][ci].append(crop_window(img_pad, nb[0], cp, cfg))
            got += 1
    return out


def class_counts(items, cfg) -> dict:
    cnt = {c: 0 for c in range(len(CLASS_NAMES))}
    for _, lp in items:
        b, c = read_labels(lp, 640, 640)
        for bx, k in zip(b, c):
            if bx[2] - bx[0] >= cfg.min_box and bx[3] - bx[1] >= cfg.min_box:
                cnt[int(k)] += 1
    return cnt


def collect_samples(items, comps, cfg, small=frozenset()):
    """Cắt ảnh trên CPU (nhiều luồng) theo từng đợt 128 ảnh, tính HOG trên GPU -> đặc trưng."""
    dev = get_devices(cfg)[0]
    n = len(comps)
    acc = {k: {i: [] for i in range(n)} for k in ("pos", "neg", "reg", "regt")}
    with ThreadPoolExecutor(cfg.cpu_workers) as ex:
        for s in range(0, len(items), 128):
            chunk = items[s:s + 128]
            res = list(ex.map(lambda a: _patches_one_image(*a[1], comps, cfg, cfg.seed * 100000 + s + a[0], small),
                              enumerate(chunk)))
            for k in ("pos", "neg", "reg"):
                for i in range(n):
                    ps = [p for r in res for p in r[k][i]]
                    if ps:
                        acc[k][i].append(hog_feats(np.stack(ps), cfg, dev))
            for i in range(n):
                acc["regt"][i] += [t for r in res for t in r["regt"][i]]
    cat = lambda v: np.concatenate(v) if v else np.zeros((0, 0), np.float32)
    pos = {i: cat(acc["pos"][i]) for i in range(n)}
    neg = {i: cat(acc["neg"][i]) for i in range(n)}
    rx = {i: cat(acc["reg"][i]) for i in range(n)}
    ry = {i: np.array(acc["regt"][i], np.float32) for i in range(n)}
    return pos, neg, rx, ry


# ==========================================================================================
# 6. HUẤN LUYỆN SVM + HỒI QUY KHUNG BAO (scikit-learn, CPU)
# ==========================================================================================
def train_svm(pos: np.ndarray, neg: np.ndarray, cfg: Config) -> tuple[np.ndarray, float]:
    X = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), -np.ones(len(neg))])
    # (a) cân bằng: mẫu dương nặng hơn sqrt(n_âm / n_dương) lần
    cw = {1: math.sqrt(len(neg) / max(1, len(pos))), -1: 1.0} if cfg.pos_weight == "sqrt" else None
    svm = LinearSVC(C=cfg.C, max_iter=20000, random_state=cfg.seed, class_weight=cw)
    svm.fit(X, y)
    return svm.coef_[0].astype(np.float32), float(svm.intercept_[0])


def train_bbox_reg(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(c) Hồi quy Ridge: đặc trưng HOG của cửa sổ -> (dx, dy, dw, dh). Chọn alpha bằng kiểm định chéo."""
    from sklearn.linear_model import RidgeCV
    r = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0])
    r.fit(X, Y)
    return r.coef_.astype(np.float32), r.intercept_.astype(np.float32)


def set_weights(comp: Component, coef: np.ndarray, b: float, cfg: Config):
    nbr = comp.win_h // cfg.cell - cfg.block + 1
    nbc = comp.win_w // cfg.cell - cfg.block + 1
    comp.w = coef.reshape(nbr, nbc, -1)
    comp.b = b


# ==========================================================================================
# 7. PHÁT HIỆN TRÊN GPU: kim tự tháp ảnh + cửa sổ trượt bằng conv2d, theo lô ảnh
# ==========================================================================================
def pyramid_scales(cfg: Config) -> list[float]:
    s, out = cfg.scale_max, []
    while s >= cfg.scale_min:
        out.append(s)
        s /= cfg.scale_step
    return out


def build_pyramid(img: np.ndarray, cfg: Config) -> list[tuple[float, np.ndarray]]:
    """Các tầng (tỉ lệ, ảnh đã resize) - dùng cv2.resize như khi cắt mẫu huấn luyện."""
    H, W = img.shape[:2]
    out = []
    for s in pyramid_scales(cfg):
        h, w = int(round(H * s)), int(round(W * s))
        if min(h, w) < 2 * cfg.cell:
            continue
        out.append((s, cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)))
    return out


class DeviceModel:
    """Trọng số các thành phần đã chuyển lên một thiết bị."""

    def __init__(self, comps: list[Component], dev: torch.device):
        self.dev = dev
        self.k, self.b, self.rw, self.rb, self.shape = [], [], [], [], []
        for cp in comps:
            self.k.append(torch.from_numpy(cp.w).permute(2, 0, 1)[None].contiguous().to(dev))   # [1, D, nbr, nbc]
            self.b.append(float(cp.b))
            self.shape.append(cp.w.shape[:2])
            self.rw.append(torch.from_numpy(cp.reg_w).to(dev) if cp.reg_w is not None else None)
            self.rb.append(torch.from_numpy(cp.reg_b).to(dev) if cp.reg_b is not None else None)


def _windows_to_boxes(r, c, s, cp: Component, cfg: Config) -> torch.Tensor:
    """Vị trí cửa sổ (khối r, c ở tầng tỉ lệ s) -> khung xe trên ảnh gốc (bỏ phần ngữ cảnh)."""
    x0, y0 = c.float() * cfg.cell / s, r.float() * cfg.cell / s
    ww, wh = cp.win_w / s, cp.win_h / s
    k = 1.0 / (1 + 2 * cfg.margin)
    cx, cy = x0 + ww / 2, y0 + wh / 2
    iw, ih = ww * k, wh * k
    return torch.stack([cx - iw / 2, cy - ih / 2, cx + iw / 2, cy + ih / 2], 1)


def _apply_reg(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    pw, ph = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
    px, py = p[:, 0] + pw / 2, p[:, 1] + ph / 2
    dw, dh = t[:, 2].clamp(-1, 1), t[:, 3].clamp(-1, 1)          # chặn co giãn quá mức
    cx, cy = px + t[:, 0] * pw, py + t[:, 1] * ph
    w, h = pw * torch.exp(dw), ph * torch.exp(dh)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


@torch.inference_mode()
def detect_batch(pyrs: list[list[tuple[float, np.ndarray]]], comps, dm: DeviceModel, cfg: Config, thr: float,
                 topk: int, want_feats: bool, use_reg: bool) -> list[dict]:
    """Phát hiện thô cho một lô ảnh CÙNG kích thước.
    -> mỗi ảnh: {ci: (boxes [n,4] tensor, scores [n] tensor, feats [n,D] tensor | None)}  (chưa NMS)"""
    dev, B = dm.dev, len(pyrs)
    Fs, scales = [], []
    cand = {ci: [] for ci in range(len(comps))}            # list (b, level, r, c, score)
    for li in range(len(pyrs[0])):
        s = pyrs[0][li][0]
        F = hog_torch(to_tensor(np.stack([p[li][1] for p in pyrs]), dev), cfg)   # [B, D, R, C]
        Fs.append(F); scales.append(s)
        for ci in range(len(comps)):
            nbr, nbc = dm.shape[ci]
            if F.shape[2] < nbr or F.shape[3] < nbc:
                continue
            S = TF.conv2d(F, dm.k[ci])[:, 0] + dm.b[ci]       # [B, R', C'] điểm SVM mọi cửa sổ
            b, r, c = torch.nonzero(S > thr, as_tuple=True)
            if len(b):
                cand[ci].append((b, torch.full_like(b, li), r, c, S[b, r, c]))
    results = [dict() for _ in range(B)]
    for ci, cp in enumerate(comps):
        nbr, nbc = dm.shape[ci]
        if not cand[ci]:
            for i in range(B):
                results[i][ci] = (torch.zeros(0, 4, device=dev), torch.zeros(0, device=dev), None)
            continue
        bb, ll, rr, cc, ss = (torch.cat(x) for x in zip(*cand[ci]))
        sc_t = torch.tensor(scales, device=dev)
        for i in range(B):
            m = bb == i
            l, r, c, sc = ll[m], rr[m], cc[m], ss[m]
            if len(sc) > topk:
                k = torch.topk(sc, topk).indices
                l, r, c, sc = l[k], r[k], c[k], sc[k]
            boxes = _windows_to_boxes(r, c, sc_t[l], cp, cfg)
            feats = None
            need = want_feats or (use_reg and dm.rw[ci] is not None)
            if need and len(sc):
                feats = torch.empty(len(sc), dm.k[ci].numel(), device=dev)
                ar, ac = torch.arange(nbr, device=dev), torch.arange(nbc, device=dev)
                for lv in torch.unique(l).tolist():
                    mk = l == lv
                    R_ = r[mk][:, None, None] + ar[None, :, None]
                    C_ = c[mk][:, None, None] + ac[None, None, :]
                    # [n, nbr, nbc, D] -> cùng thứ tự với skimage .ravel()
                    feats[mk] = Fs[lv][i][:, R_, C_].permute(1, 2, 3, 0).reshape(int(mk.sum()), -1)
                if use_reg and dm.rw[ci] is not None:
                    boxes = _apply_reg(boxes, feats @ dm.rw[ci].T + dm.rb[ci])
            results[i][ci] = (boxes, sc, feats if want_feats else None)
    return results


def _postprocess(raw: dict, comps, cfg, H, W):
    """Gộp các thành phần cùng lớp, cắt theo biên ảnh, NMS theo lớp, giữ tối đa max_det khung."""
    from torchvision.ops import batched_nms
    B, S, L = [], [], []
    for ci, cp in enumerate(comps):
        b, s, _ = raw[ci]
        if len(b):
            B.append(b); S.append(s); L.append(torch.full_like(s, cp.cls, dtype=torch.long))
    if not B:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    B, S, L = torch.cat(B), torch.cat(S), torch.cat(L)
    B[:, [0, 2]] = B[:, [0, 2]].clamp(0, W)
    B[:, [1, 3]] = B[:, [1, 3]].clamp(0, H)
    ok = (B[:, 2] - B[:, 0] > 1) & (B[:, 3] - B[:, 1] > 1)
    B, S, L = B[ok], S[ok], L[ok]
    k = batched_nms(B, S, L, cfg.nms_iou)[:cfg.max_det]
    return B[k].cpu().numpy(), S[k].cpu().numpy(), L[k].cpu().numpy()


def _hard_negs(raw: dict, comps, cfg, gt_boxes, gt_cls):
    """Cửa sổ điểm cao nhưng IoU < 0,3 với mọi xe cùng lớp -> mẫu âm khó (tối đa hnm_per_img / thành phần)."""
    from torchvision.ops import box_iou as tbox_iou
    out = {}
    for ci, cp in enumerate(comps):
        b, s, f = raw[ci]
        if f is None or len(b) == 0:
            out[ci] = None
            continue
        same = torch.as_tensor(gt_boxes[gt_cls == cp.cls], device=b.device)
        ok = tbox_iou(b, same).max(1).values < 0.3 if len(same) else torch.ones(len(b), dtype=torch.bool,
                                                                                  device=b.device)
        idx = torch.nonzero(ok)[:, 0]
        idx = idx[torch.argsort(s[idx], descending=True)[:cfg.hnm_per_img]]
        out[ci] = f[idx].cpu().numpy() if len(idx) else None
    return out


def _load_for_detect(item, cfg):
    img = load_rgb(item[0])
    return img, build_pyramid(img, cfg)


def _device_worker(items_idx, items, comps, cfg, dev, mode, thr, topk, want_feats, use_reg):
    """Chạy trên một thiết bị: luồng CPU chuẩn bị lô kế tiếp trong lúc GPU tính lô hiện tại."""
    dm = DeviceModel(comps, dev)
    out = {}
    bs = cfg.gpu_batch if dev.type == "cuda" else 1
    batches = [items_idx[i:i + bs] for i in range(0, len(items_idx), bs)]
    with ThreadPoolExecutor(max(1, cfg.cpu_workers)) as ex:
        submit = lambda bt: [ex.submit(_load_for_detect, items[j], cfg) for j in bt]
        fut = submit(batches[0]) if batches else None
        for bi, bt in enumerate(batches):
            loaded = [f.result() for f in fut]
            fut = submit(batches[bi + 1]) if bi + 1 < len(batches) else None
            groups = {}                                            # gom ảnh cùng kích thước vào một lô GPU
            for j, (img, pyr) in zip(bt, loaded):
                groups.setdefault(img.shape, []).append((j, img, pyr))
            for shape, g in groups.items():
                t0 = time.perf_counter()
                raws = detect_batch([x[2] for x in g], comps, dm, cfg, thr, topk, want_feats, use_reg)
                for (j, img, _), raw in zip(g, raws):
                    if mode == "detect":
                        out[j] = _postprocess(raw, comps, cfg, img.shape[0], img.shape[1])
                    else:
                        gb, gc = read_labels(items[j][1], img.shape[1], img.shape[0])
                        out[j] = _hard_negs(raw, comps, cfg, gb, gc)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
    return out


def run_on_devices(items, comps, cfg, mode, thr, topk, want_feats=False, use_reg=False) -> list:
    """Chia ảnh cho các thiết bị (mỗi GPU một luồng), gộp kết quả theo đúng thứ tự ảnh."""
    devs = get_devices(cfg)
    idx = list(range(len(items)))
    parts = [idx[k::len(devs)] for k in range(len(devs))]
    with ThreadPoolExecutor(len(devs)) as ex:
        res = list(ex.map(lambda a: _device_worker(a[0], items, comps, cfg, a[1], mode, thr, topk, want_feats,
                                                   use_reg), zip(parts, devs)))
    merged = {}
    for r in res:
        merged.update(r)
    return [merged[i] for i in idx]


def detect(img: np.ndarray, comps, cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phát hiện cho một ảnh (dùng cho demo). -> boxes xyxy, scores (điểm SVM), cls."""
    dev = get_devices(cfg)[0]
    dm = DeviceModel(comps, dev)
    raw = detect_batch([build_pyramid(img, cfg)], comps, dm, cfg, cfg.det_thr, cfg.pre_nms_topk, False,
                       cfg.bbox_reg)[0]
    return _postprocess(raw, comps, cfg, img.shape[0], img.shape[1])


# ==========================================================================================
# 8. HARD NEGATIVE MINING
# ==========================================================================================
def hard_negative_mining(items, comps, cfg, rng):
    pick = rng.choice(len(items), size=min(cfg.hnm_imgs, len(items)), replace=False)
    sub = [items[k] for k in pick]
    res = run_on_devices(sub, comps, cfg, "hnm", cfg.hnm_thr, cfg.pre_nms_topk, want_feats=True, use_reg=False)
    hard = {i: [] for i in range(len(comps))}
    for r in res:
        for ci, f in r.items():
            if f is not None:
                hard[ci].append(f)
    return {i: (np.concatenate(v) if v else np.zeros((0, 0), np.float32)) for i, v in hard.items()}


# ==========================================================================================
# 9. ĐÁNH GIÁ mAP - giống notebook YOLOv8 của nhóm (torchmetrics MeanAveragePrecision)
# ==========================================================================================
def evaluate(preds: list[dict], targets: list[dict]) -> dict:
    from torchmetrics.detection import MeanAveragePrecision

    t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt)
    P = [{"boxes": t(p["boxes"]).reshape(-1, 4), "scores": t(p["scores"]), "labels": t(p["labels"], torch.long)}
         for p in preds]
    T = [{"boxes": t(g["boxes"]).reshape(-1, 4), "labels": t(g["labels"], torch.long)} for g in targets]
    m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    m50 = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True, iou_thresholds=[0.5])
    m.update(P, T); m50.update(P, T)
    r, r50 = m.compute(), m50.compute()
    per = lambda res: dict(zip(res["classes"].view(-1).tolist(), res["map_per_class"].view(-1).tolist()))
    ap, ap50 = per(r), per(r50)
    return {"map": float(r["map"]), "map50": float(r["map_50"]), "map75": float(r["map_75"]),
            "mar100": float(r["mar_100"]),
            "per_class": {CLASS_NAMES[c]: {"ap": ap.get(c, 0.0), "ap50": ap50.get(c, 0.0)}
                          for c in range(len(CLASS_NAMES))}}


def run_eval(items, comps, cfg):
    t0 = time.perf_counter()
    res = run_on_devices(items, comps, cfg, "detect", cfg.det_thr, cfg.pre_nms_topk, use_reg=cfg.bbox_reg)
    dt = time.perf_counter() - t0
    preds, targets = [], []
    for (ip, lp), (b, s, c) in zip(items, res):
        preds.append({"boxes": b, "scores": s, "labels": c})
        h, w = cv2.imread(ip).shape[:2]
        gb, gc = read_labels(lp, w, h)
        targets.append({"boxes": gb, "labels": gc})
    metrics = evaluate(preds, targets)
    metrics["sec_per_img"] = dt / max(1, len(items))      # thông lượng: tổng thời gian / số ảnh
    return metrics, preds, targets


# ==========================================================================================
# 10. TOÀN BỘ QUY TRÌNH HUẤN LUYỆN
# ==========================================================================================
def train_detector(cfg: Config, log=print) -> list[Component]:
    rng = np.random.default_rng(cfg.seed)
    torch.backends.cudnn.benchmark = True
    log("Thiết bị: " + ", ".join(str(d) + (f" ({torch.cuda.get_device_name(d)})" if d.type == "cuda" else "")
                                 for d in get_devices(cfg)))
    train = list_split(cfg.data_root, "train", cfg.limit)
    comps = build_components(cfg, train)
    for cp in comps:
        log(f"  thành phần {CLASS_NAMES[cp.cls]:<10} tỉ lệ w/h={cp.aspect:.2f} cửa sổ {cp.win_w}x{cp.win_h}")
    cnt = class_counts(train, cfg)
    small = frozenset(c for c, n in cnt.items() if n < cfg.small_class)
    log("Số khung nhãn train: " + ", ".join(f"{CLASS_NAMES[c]} {n}" for c, n in cnt.items()) +
        (f" -> tăng mẫu cho: {', '.join(CLASS_NAMES[c] for c in sorted(small))}" if small else ""))
    t0 = time.time()
    pos, neg, rx, ry = collect_samples(train, comps, cfg, small)
    log(f"Trích mẫu xong ({time.time() - t0:.0f}s): " +
        ", ".join(f"{CLASS_NAMES[cp.cls]}[{i}] +{len(pos[i])}/-{len(neg[i])}" for i, cp in enumerate(comps)))
    t0 = time.time()
    for i, cp in enumerate(comps):
        set_weights(cp, *train_svm(pos[i], neg[i], cfg), cfg)
    if cfg.bbox_reg:
        for i, cp in enumerate(comps):
            if len(rx[i]) >= 20:
                cp.reg_w, cp.reg_b = train_bbox_reg(rx[i], ry[i])
        log("Hồi quy khung bao: " + ", ".join(f"{CLASS_NAMES[cp.cls]}[{i}] {len(rx[i])} mẫu"
                                               for i, cp in enumerate(comps)))
    log(f"Huấn luyện SVM + hồi quy ({time.time() - t0:.0f}s)")
    for rnd in range(cfg.hnm_rounds):
        t0 = time.time()
        hard = hard_negative_mining(train, comps, cfg, rng)
        t_mine = time.time() - t0
        for i, cp in enumerate(comps):
            if len(hard[i]):
                neg[i] = np.concatenate([neg[i], hard[i]])
            set_weights(cp, *train_svm(pos[i], neg[i], cfg), cfg)
        log(f"Hard negative mining vòng {rnd + 1} (dò {t_mine:.0f}s + huấn luyện lại {time.time() - t0 - t_mine:.0f}s)"
            f": thêm " + ", ".join(f"{len(hard[i])}" for i in range(len(comps))) + " mẫu âm khó")
    return comps


def save_model(comps, cfg, path):
    np.savez_compressed(path, cfg=json.dumps(asdict(cfg)),
                        **{f"c{i}_w": cp.w for i, cp in enumerate(comps)},
                        **{f"c{i}_meta": np.array([cp.cls, cp.aspect, cp.win_w, cp.win_h, cp.b]) for i, cp in
                           enumerate(comps)},
                        **{f"c{i}_regw": cp.reg_w for i, cp in enumerate(comps) if cp.reg_w is not None},
                        **{f"c{i}_regb": cp.reg_b for i, cp in enumerate(comps) if cp.reg_w is not None})


def load_model(path):
    """Đọc mô hình (cả mô hình bản v1/v2 trên CPU vì HOG GPU cho cùng đặc trưng)."""
    z = np.load(path, allow_pickle=False)
    cfg_d = json.loads(str(z["cfg"]))
    cfg_d["inner_area"] = {int(k): v for k, v in cfg_d["inner_area"].items()}
    cfg_d["n_comp"] = {int(k): v for k, v in cfg_d["n_comp"].items()}
    known = Config.__dataclass_fields__
    cfg = Config(**{k: v for k, v in cfg_d.items() if k in known})
    comps, i = [], 0
    while f"c{i}_w" in z:
        c, a, ww, wh, b = z[f"c{i}_meta"]
        rw = z[f"c{i}_regw"] if f"c{i}_regw" in z else None
        rb = z[f"c{i}_regb"] if f"c{i}_regb" in z else None
        comps.append(Component(int(c), float(a), int(ww), int(wh), z[f"c{i}_w"], float(b), rw, rb))
        i += 1
    if not any(cp.reg_w is not None for cp in comps):
        cfg.bbox_reg = False
    return comps, cfg


# ==========================================================================================
# 11. PHẦN PHỤ: PHÂN LOẠI XE ĐÃ CẮT (HOG trên GPU + các bộ phân loại học máy)
# ==========================================================================================
def _crops_one(img_p, lab_p, size, cfg):
    img = load_rgb(img_p)
    boxes, cls = read_labels(lab_p, img.shape[1], img.shape[0])
    P, y = [], []
    for bx, c in zip(boxes, cls):
        x1, y1, x2, y2 = np.clip(bx, 0, [img.shape[1], img.shape[0]] * 2).astype(int)
        if x2 - x1 < cfg.min_box or y2 - y1 < cfg.min_box:
            continue
        P.append(cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA))
        y.append(c)
    return P, y


def crop_dataset(items, cfg, size=64):
    with ThreadPoolExecutor(cfg.cpu_workers) as ex:
        res = list(ex.map(lambda a: _crops_one(*a, size, cfg), items))
    P = [p for r in res for p in r[0]]
    y = [c for r in res for c in r[1]]
    return hog_feats(np.stack(P), cfg, get_devices(cfg)[0]), np.array(y)


def classify_crops(cfg: Config, log=print) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    Xtr, ytr = crop_dataset(list_split(cfg.data_root, "train", cfg.limit), cfg)
    Xte, yte = crop_dataset(list_split(cfg.data_root, "test", cfg.limit), cfg)
    log(f"Ảnh cắt: train {len(ytr)}, test {len(yte)}, số chiều HOG {Xtr.shape[1]}")
    models = {
        "HOG + SVM tuyến tính": LinearSVC(C=0.1, max_iter=20000, random_state=cfg.seed, class_weight="balanced"),
        "HOG + SVM (nhân RBF)": SVC(C=10, kernel="rbf", gamma="scale", random_state=cfg.seed,
                                    class_weight="balanced"),
        "HOG + Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=cfg.n_jobs, random_state=cfg.seed,
                                                      class_weight="balanced_subsample"),
        "HOG + KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=cfg.n_jobs),
    }
    out = {}
    for name, m in models.items():
        t0 = time.time(); m.fit(Xtr, ytr); t_fit = time.time() - t0
        t0 = time.time(); p = m.predict(Xte); t_pred = (time.time() - t0) / len(yte) * 1000
        rep = classification_report(yte, p, labels=list(range(4)), target_names=CLASS_NAMES,
                                    output_dict=True, zero_division=0)
        out[name] = {"accuracy": float(accuracy_score(yte, p)), "macro_f1": float(f1_score(yte, p, average="macro")),
                     "recall_per_class": {n: rep[n]["recall"] for n in CLASS_NAMES},
                     "confusion": confusion_matrix(yte, p, labels=list(range(4))).tolist(),
                     "fit_sec": t_fit, "ms_per_crop": t_pred}
        log(f"  {name:<24} accuracy {out[name]['accuracy']:.3f}  macro-F1 {out[name]['macro_f1']:.3f}"
            f"  (huấn luyện {t_fit:.1f}s)")
    return out


# ==========================================================================================
# 12. VẼ KẾT QUẢ
# ==========================================================================================
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]


def draw(img: np.ndarray, boxes, scores, labels, min_score: float = 0.0) -> np.ndarray:
    im = img.copy()
    for b, s, c in zip(boxes, scores, labels):
        if s < min_score:
            continue
        x1, y1, x2, y2 = map(int, b)
        col = COLORS[int(c)]
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
        txt = f"{CLASS_NAMES[int(c)]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(im, (x1, max(0, y1 - th - 4)), (x1 + tw + 4, max(th + 4, y1)), col, -1)
        cv2.putText(im, txt, (x1 + 2, max(th + 1, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return im


# ==========================================================================================
# 13. CHƯƠNG TRÌNH CHÍNH
# ==========================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thư mục chứa train/ valid/ test/")
    ap.add_argument("--out", default="results_hog_svm_v3")
    ap.add_argument("--device", default="auto", help='"auto" | "cuda:0" | "cuda:0,cuda:1" | "cpu"')
    ap.add_argument("--batch", type=int, default=16, help="số ảnh / lô trên GPU")
    ap.add_argument("--workers", type=int, default=4, help="số luồng CPU đọc ảnh / cắt mẫu")
    ap.add_argument("--skip-classify", action="store_true")
    ap.add_argument("--no-bbox-reg", action="store_true", help="không học hồi quy khung bao")
    ap.add_argument("--v1", action="store_true", help="chạy lại đúng thiết lập bản v1 (không tinh chỉnh)")
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N ảnh đầu mỗi tập (chạy thử)")
    a = ap.parse_args()
    cfg = Config(data_root=a.data, out_dir=a.out, device=a.device, gpu_batch=a.batch, cpu_workers=a.workers,
                 limit=a.limit, bbox_reg=not a.no_bbox_reg)
    if a.v1:
        cfg.bbox_reg, cfg.pos_weight, cfg.small_class = False, "none", 0
        cfg.scale_step, cfg.det_thr = 1.2, -0.7
    os.makedirs(cfg.out_dir, exist_ok=True)
    log_f = open(os.path.join(cfg.out_dir, "log.txt"), "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    log("=== 1. HUẤN LUYỆN BỘ PHÁT HIỆN HOG + SVM ===")
    t0 = time.time()
    comps = train_detector(cfg, log)
    log(f"Tổng thời gian huấn luyện: {(time.time() - t0) / 60:.1f} phút")
    save_model(comps, cfg, os.path.join(cfg.out_dir, "hog_svm_model.npz"))

    log("=== 2. ĐÁNH GIÁ TRÊN TẬP TEST ===")
    test = list_split(cfg.data_root, "test", cfg.limit)
    ablation = None
    if cfg.bbox_reg:   # ablation: cùng mô hình nhưng tắt hồi quy khung bao
        m0, _, _ = run_eval(test, comps, replace(cfg, bbox_reg=False))
        ablation = {"without_bbox_reg": m0}
        log(f"[không hồi quy khung] mAP50-95 {m0['map']:.3f} | mAP50 {m0['map50']:.3f} | mAP75 {m0['map75']:.3f}")
    metrics, preds, targets = run_eval(test, comps, cfg)
    log(f"mAP50-95 {metrics['map']:.3f} | mAP50 {metrics['map50']:.3f} | mAP75 {metrics['map75']:.3f} | "
        f"{metrics['sec_per_img']:.3f} s/ảnh")
    for n, v in metrics["per_class"].items():
        log(f"  {n:<11} AP50-95 {v['ap']:.3f}  AP50 {v['ap50']:.3f}")
    for k in range(min(4, len(test))):     # ảnh minh hoạ: chỉ vẽ khung có điểm SVM > 0
        i = k * (len(test) // 4)
        p = preds[i]
        cv2.imwrite(os.path.join(cfg.out_dir, f"det_example_{k}.jpg"),
                    cv2.cvtColor(draw(load_rgb(test[i][0]), p["boxes"], p["scores"], p["labels"], 0.0),
                                 cv2.COLOR_RGB2BGR))

    result = {"config": asdict(cfg),
              "components": [{"class": CLASS_NAMES[c.cls], "aspect": c.aspect, "window": [c.win_w, c.win_h]}
                             for c in comps],
              "detection_test": metrics, "ablation": ablation}
    if not a.skip_classify:
        log("=== 3. PHÂN LOẠI XE ĐÃ CẮT ===")
        result["crop_classification_test"] = classify_crops(cfg, log)
    json.dump(result, open(os.path.join(cfg.out_dir, "metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log("Đã lưu kết quả vào " + cfg.out_dir)


if __name__ == "__main__":
    main()
