"""
IT5437 Assignment 2 — Question 2: Physical size of earrings from imaging geometry.

Thin-lens model: 1/f = 1/u + 1/v with f = 8 mm, object distance u = 720 mm.
Pixel pitch = 2.2 µm. Earring extent in pixels measured from earrings.jpg via Otsu mask.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from PIL import Image

BASE = Path(__file__).resolve().parent


def otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = gray.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0.0
    best_var = 0.0
    threshold = 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > best_var:
            best_var = var_between
            threshold = t
    return threshold


def main() -> None:
    f_mm = 8.0
    u_mm = 720.0
    pixel_mm = 2.2e-3  # 2.2 µm

    v_mm = 1.0 / (1.0 / f_mm - 1.0 / u_mm)
    mag = v_mm / u_mm  # image size / object size (linear)
    scale_obj_per_px = (pixel_mm / mag)  # mm object per pixel

    print("=== Thin-lens geometry ===")
    print(f"f = {f_mm} mm, u (object distance) = {u_mm} mm")
    print(f"Image distance v = {v_mm:.6f} mm")
    print(f"Linear magnification v/u = {mag:.6f}")
    print(f"Object mm per image pixel = {scale_obj_per_px:.6f} mm/px")

    img_path = BASE / "earrings.jpg"
    gray = np.array(Image.open(img_path).convert("L"))
    t = otsu_threshold(gray)
    mask = gray < t
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w_px = x1 - x0 + 1
    h_px = y1 - y0 + 1

    cx = (x0 + x1) // 2
    left = mask[:, :cx]
    right = mask[:, cx:]

    def bbox_px(m: np.ndarray) -> tuple[int, int] | None:
        yy, xx = np.where(m)
        if len(xx) == 0:
            return None
        return int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)

    bl = bbox_px(left)
    br = bbox_px(right)

    print("\n=== Segmentation (Otsu, dark foreground) ===")
    print(f"Otsu threshold = {t}")
    print(f"Combined bbox: {w_px} x {h_px} px")
    if bl:
        print(f"Left earring bbox: {bl[0]} x {bl[1]} px")
    if br:
        print(f"Right earring bbox: {br[0]} x {br[1]} px")

    def report_size(label: str, w: int, h: int) -> None:
        w_mm = w * scale_obj_per_px
        h_mm = h * scale_obj_per_px
        diam_mm = max(w, h) * scale_obj_per_px
        print(f"\n{label} (bbox):")
        print(f"  Width ~ {w_mm:.2f} mm ({w} px)")
        print(f"  Height ~ {h_mm:.2f} mm ({h} px)")
        print(f"  Max extent (proxy for hoop diameter) ~ {diam_mm:.2f} mm")

    if bl:
        report_size("Left earring", bl[0], bl[1])
    if br:
        report_size("Right earring", br[0], br[1])
    report_size("Combined pair (outer bbox)", w_px, h_px)

    print("\n--- Interpretation ---")
    print(
        "The thin-lens relation gives the image distance v and linear magnification m = v/u. "
        "Multiplying pixel extent by (pixel pitch) / m converts image size to a scale at the object: "
        "each pixel samples a small patch on the earring. The Otsu threshold separates dark "
        "jewellery from a brighter background; the bounding box of the dark region estimates "
        "apparent width and height, and the larger of the two is a practical proxy for visible "
        "hoop diameter (not a true 3-D diameter unless the ring is fronto-parallel)."
    )
    print("\n--- Discussion ---")
    print(
        "Systematic error sources: (1) segmentation — Otsu is global; shadows, highlights, or hair "
        "change the mask and the bbox. (2) The bbox is axis-aligned, not a minimal rotated box around "
        "a tilted hoop. (3) Out-of-focus blur or perspective foreshortening changes apparent size. "
        "Splitting left/right by image midline assumes the pair is separated horizontally; it fails "
        "if the subjects overlap. Report earring size as an estimate with this imaging chain, not "
        "a metrology-grade measurement."
    )


if __name__ == "__main__":
    main()
