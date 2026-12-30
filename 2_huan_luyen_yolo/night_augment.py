"""
night_augment.py - BIẾN ẢNH BAN NGÀY THÀNH BAN ĐÊM (augment khi train, không đổi khung nhãn).

    random_night(img, boxes_xyxy, cls) -> ảnh đêm
        img        : ảnh RGB uint8 (H, W, 3)
        boxes_xyxy : khung xe theo pixel [n, 4] (dùng để vẽ đèn pha / đèn hậu); rỗng -> chỉ làm tối + đèn đường
        cls        : id lớp [n] (1 = motorcycle -> 1 đèn, lớp khác -> 2 đèn)
"""
import random

import cv2
import numpy as np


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
