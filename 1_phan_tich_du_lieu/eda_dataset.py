"""
eda_dataset.py - Thống kê bộ dữ liệu Vietnamese vehicle và vẽ hình cho báo cáo (Chương 2).

Chạy từ thư mục gốc dự án:
    python 1_phan_tich_du_lieu/eda_dataset.py
Kết quả: hình PNG trong 1_phan_tich_du_lieu/hinh/, số liệu trong 1_phan_tich_du_lieu/eda_stats.json
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "Vietnamese vehicle.v3-2023-02-01-5-31pm.yolov8"
OUT_IMG = Path(__file__).resolve().parent / "hinh"
OUT_IMG.mkdir(exist_ok=True)
OUT_JSON = Path(__file__).with_name("eda_stats.json")
sys.path.insert(0, str(ROOT / "2_huan_luyen_yolo"))  # night_augment.py

SPLITS = ["train", "valid", "test"]
NAMES = ["car", "motorcycle", "truck", "bus"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # cố định theo lớp
IMG = 640

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True,
    "grid.color": "#e5e5e5", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read_labels(split):
    rows, per_image, bad = [], {}, 0
    for f in sorted((DATA / split / "labels").glob("*.txt")):
        n = 0
        for line in f.read_text().split("\n"):
            p = line.split()
            if not p:
                continue
            if len(p) != 5:
                bad += 1
                continue
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                bad += 1
            rows.append((c, x, y, w, h))
            n += 1
        per_image[f.stem] = n
    return np.array(rows), per_image, bad


def dhash(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


stats, boxes, counts_img = {}, {}, {}
for s in SPLITS:
    arr, per_img, bad = read_labels(s)
    boxes[s], counts_img[s] = arr, per_img
    cls = Counter(arr[:, 0].astype(int).tolist())
    area = arr[:, 3] * arr[:, 4] * IMG * IMG
    stats[s] = {
        "images": len(per_img), "boxes": int(len(arr)), "bad_lines": bad,
        "empty_images": sum(v == 0 for v in per_img.values()),
        "per_class": {NAMES[k]: cls.get(k, 0) for k in range(4)},
        "boxes_per_image": {"mean": float(np.mean(list(per_img.values()))),
                             "median": float(np.median(list(per_img.values()))),
                             "max": int(max(per_img.values()))},
        "size_coco": {"small(<32^2)": int((area < 32**2).sum()),
                      "medium": int(((area >= 32**2) & (area < 96**2)).sum()),
                      "large(>=96^2)": int((area >= 96**2).sum())},
    }

# kích thước khung theo lớp (gộp 3 tập)
allb = np.concatenate([boxes[s] for s in SPLITS])
stats["box_size_by_class_px"] = {}
for k in range(4):
    b = allb[allb[:, 0] == k]
    side = np.sqrt(b[:, 3] * b[:, 4]) * IMG
    stats["box_size_by_class_px"][NAMES[k]] = {
        "median_sqrt_area": float(np.median(side)), "p10": float(np.percentile(side, 10)),
        "p90": float(np.percentile(side, 90)),
        "small_pct": float((side < 32).mean() * 100)}

# ảnh trùng: md5 (trùng tuyệt đối) và dHash (gần trùng) giữa các tập
md5, dh = {}, {}
for s in SPLITS:
    for p in sorted((DATA / s / "images").glob("*.jpg")):
        md5[(s, p.name)] = hashlib.md5(p.read_bytes()).hexdigest()
        dh[(s, p.name)] = dhash(p)
stem = lambda n: n.split("_jpg.rf.")[0]
src = defaultdict(set)
for (s, n) in md5:
    src[stem(n)].add(s)
cross_src = {k: v for k, v in src.items() if len(v) > 1}
md5_groups = defaultdict(list)
for k, v in md5.items():
    md5_groups[v].append(k)
exact_dup = [g for g in md5_groups.values() if len(g) > 1]
keys = list(dh)
H = np.stack([dh[k] for k in keys])
near_cross, near_within = 0, 0
pairs = []
for i in range(len(keys)):
    d = (H[i + 1:] != H[i]).sum(1)
    for j in np.where(d <= 3)[0]:
        a, b = keys[i], keys[i + 1 + j]
        if a[0] != b[0]:
            near_cross += 1
            pairs.append((a, b, int(d[j])))
        else:
            near_within += 1
stats["duplicates"] = {"exact_md5_groups": len(exact_dup), "same_source_name_across_splits": len(cross_src),
                       "near_dup_pairs_cross_split(dhash<=3)": near_cross,
                       "near_dup_pairs_within_split(dhash<=3)": near_within,
                       "examples_cross": [f"{a[0]}/{a[1]} ~ {b[0]}/{b[1]} (d={d})" for a, b, d in pairs[:10]]}
OUT_JSON.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(stats, indent=2, ensure_ascii=False))

# ---------- Hình 1: phân bố lớp theo tập ----------
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(SPLITS))
wbar = 0.2
for k in range(4):
    v = [stats[s]["per_class"][NAMES[k]] for s in SPLITS]
    bars = ax.bar(x + (k - 1.5) * wbar, v, wbar - 0.02, color=COLORS[k], label=NAMES[k])
    for xi, vi in zip(x + (k - 1.5) * wbar, v):
        ax.text(xi, vi + 30, str(vi), ha="center", va="bottom", fontsize=8, color="#333333")
ax.set_xticks(x, [f"{s}\n({stats[s]['images']} ảnh)" for s in SPLITS])
ax.set_ylabel("Số khung đối tượng")
ax.legend(frameon=False, ncol=4, loc="upper right")
fig.savefig(OUT_IMG / "eda_class_distribution.png")
plt.close(fig)

# ---------- Hình 2: số khung trên mỗi ảnh ----------
fig, ax = plt.subplots(figsize=(8, 3.8))
v = list(counts_img["train"].values())
ax.hist(v, bins=range(0, max(v) + 2), color=COLORS[0], edgecolor="white", linewidth=1)
ax.axvline(np.mean(v), color="#333333", ls="--", lw=1.5)
ax.text(np.mean(v) + 0.3, ax.get_ylim()[1] * 0.9, f"trung bình = {np.mean(v):.1f}", fontsize=10)
ax.set_xlabel("Số khung trên một ảnh (tập train)")
ax.set_ylabel("Số ảnh")
fig.savefig(OUT_IMG / "eda_boxes_per_image.png")
plt.close(fig)

# ---------- Hình 3: kích thước khung theo lớp ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
bins = np.linspace(0, 400, 41)
for k in range(4):
    b = allb[allb[:, 0] == k]
    side = np.sqrt(b[:, 3] * b[:, 4]) * IMG
    ax.hist(side, bins=bins, histtype="step", lw=2, color=COLORS[k], label=NAMES[k], density=True)
for t in (32, 96):
    ax.axvline(t, color="#888888", ls=":", lw=1.2)
ax.set_xlabel(r"Kích thước khung $\sqrt{w \cdot h}$ (pixel, ảnh 640×640)")
ax.set_ylabel("Mật độ")
ax.legend(frameon=False)
ax = axes[1]
for k in [2, 3, 0, 1]:
    b = boxes["train"][boxes["train"][:, 0] == k]
    ax.scatter(b[:, 3] * IMG, b[:, 4] * IMG, s=8, alpha=0.45, color=COLORS[k], label=NAMES[k], edgecolors="none")
ax.set_xlabel("Chiều rộng khung (pixel)")
ax.set_ylabel("Chiều cao khung (pixel)")
ax.legend(frameon=False, markerscale=2)
fig.tight_layout()
fig.savefig(OUT_IMG / "eda_box_sizes.png")
plt.close(fig)

# ---------- Hình 4: bản đồ nhiệt tâm khung ----------
fig, ax = plt.subplots(figsize=(4.6, 4.2))
b = boxes["train"]
h2, _, _ = np.histogram2d(b[:, 2], b[:, 1], bins=32, range=[[0, 1], [0, 1]])
im = ax.imshow(h2, cmap="Blues", extent=[0, 640, 640, 0])
ax.grid(False)
ax.set_xlabel("x (pixel)")
ax.set_ylabel("y (pixel)")
fig.colorbar(im, ax=ax, fraction=0.046, label="Số tâm khung")
fig.savefig(OUT_IMG / "eda_center_heatmap.png")
plt.close(fig)


# ---------- Hình 5: ảnh mẫu có khung ----------
def draw(img, rows):
    out = img.copy()
    for c, x, y, w, h in rows:
        x1, y1, x2, y2 = [int(v * IMG) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)]
        col = tuple(int(COLORS[int(c)][i:i + 2], 16) for i in (1, 3, 5))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
    return out


def load(split, stem_):
    img = cv2.cvtColor(cv2.imread(str(DATA / split / "images" / f"{stem_}.jpg")), cv2.COLOR_BGR2RGB)
    lab = DATA / split / "labels" / f"{stem_}.txt"
    rows = [list(map(float, l.split())) for l in lab.read_text().split("\n") if l.strip()]
    return img, rows


random.seed(3)
cands = [k for k, v in counts_img["train"].items() if v >= 4]
picks = random.sample(cands, 6)
fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
for ax, st in zip(axes.flat, picks):
    img, rows = load("train", st)
    ax.imshow(draw(img, rows))
    ax.set_axis_off()
handles = [plt.Line2D([], [], color=COLORS[k], lw=3, label=NAMES[k]) for k in range(4)]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT_IMG / "eda_samples.png", dpi=150)
plt.close(fig)

# ---------- Hình 6: ví dụ augment ban đêm ----------
from night_augment import random_night  # noqa: E402

random.seed(7)
np.random.seed(7)
st = picks[0]
img, rows = load("train", st)
r = np.array(rows)
xyxy = np.stack([(r[:, 1] - r[:, 3] / 2) * IMG, (r[:, 2] - r[:, 4] / 2) * IMG,
                 (r[:, 1] + r[:, 3] / 2) * IMG, (r[:, 2] + r[:, 4] / 2) * IMG], 1)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
axes[0].imshow(img)
axes[0].set_title("Ảnh gốc (ban ngày)")
for i in (1, 2):
    axes[i].imshow(random_night(img, xyxy, r[:, 0]))
    axes[i].set_title(f"Ảnh đêm mô phỏng #{i}")
for ax in axes:
    ax.set_axis_off()
fig.tight_layout()
fig.savefig(OUT_IMG / "night_augment_example.png", dpi=150)
plt.close(fig)
print("Đã lưu hình vào", OUT_IMG)
