"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Hai hằng số dưới đây lấy từ KẾT QUẢ convention_probe.json trên endpoint của nhóm.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"  # đo được: mean IoU 0.8469, cao nhất trong 6 giả thuyết
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels"):
        raise ValueError(f"INFERRED_SCALE chưa điền hoặc sai: {INFERRED_SCALE!r}")
    if INFERRED_ORDER not in ("xyxy", "yxyx"):
        raise ValueError(f"INFERRED_ORDER chưa điền hoặc sai: {INFERRED_ORDER!r}")
    if raw_box is None or len(raw_box) != 4:
        raise ValueError(f"raw_box phải có 4 số, nhận {raw_box!r}")

    a, b, c, d = (float(v) for v in raw_box)
    x1, y1, x2, y2 = (a, b, c, d) if INFERRED_ORDER == "xyxy" else (b, a, d, c)

    if INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    elif INFERRED_SCALE == "absolute_pixels":
        if not img_w or not img_h:
            raise ValueError("absolute_pixels cần img_w, img_h > 0")
        x1, x2 = x1 / img_w * 1000, x2 / img_w * 1000
        y1, y2 = y1 / img_h * 1000, y2 / img_h * 1000

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    def _clip(v):
        return round(min(1000.0, max(0.0, v)), 1)

    return [_clip(x1), _clip(y1), _clip(x2), _clip(y2)]
