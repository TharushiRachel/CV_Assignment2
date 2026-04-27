"""
IT5437 Assignment 2 — Question 3: Homography between c1.jpg and c2.jpg.

Uses scikit-image (no OpenCV required). Produces:
  - manual_matches.png, warped_manual.png, diff_manual.png
  - orb_matches.png, warped_orb.png, diff_orb.png

For part (a), either place manual_points.npz with arrays pts1, pts2 (N×2 float64)
in image pixel coordinates (x, y), or this script will create a template from ORB
inliers the first time (replace with your own clicked points for the report).
"""

from __future__ import annotations

import numpy as np
from pathlib import Path

from skimage import io
from skimage.color import rgb2gray
from skimage.feature import ORB, match_descriptors
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform, warp
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
MANUAL_NPZ = BASE / "manual_points.npz"


def _ensure_float_xy(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("Points must be N×2")
    return p


def estimate_homography_dlt(src: np.ndarray, dst: np.ndarray) -> ProjectiveTransform:
    """Direct linear transform (≥4 points)."""
    src = _ensure_float_xy(src)
    dst = _ensure_float_xy(dst)
    if len(src) < 4:
        raise ValueError("Need at least 4 point pairs")
    t = ProjectiveTransform()
    if not t.estimate(src, dst):
        raise RuntimeError("Homography estimation failed")
    return t


def warp_image(image: np.ndarray, tform: ProjectiveTransform, output_shape: tuple[int, int]) -> np.ndarray:
    return warp(image, tform.inverse, output_shape=output_shape, preserve_range=True).astype(np.float32)


def abs_diff_vis(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    d = np.mean(np.abs(a - b), axis=2)
    d = (d / (d.max() + 1e-6) * 255).astype(np.uint8)
    return np.stack([d, d, d], axis=2)


def orb_match_and_homography(
    im1: np.ndarray, im2: np.ndarray, max_keypoints: int = 2000
) -> tuple[np.ndarray, np.ndarray, ProjectiveTransform, np.ndarray]:
    gray1 = rgb2gray(im1)
    gray2 = rgb2gray(im2)
    orb = ORB(n_keypoints=max_keypoints)
    orb.detect_and_extract(gray1)
    k1, d1 = orb.keypoints, orb.descriptors
    orb.detect_and_extract(gray2)
    k2, d2 = orb.keypoints, orb.descriptors
    matches = match_descriptors(d1, d2, cross_check=True)
    src = k1[matches[:, 0]][:, ::-1]  # (row,col) -> (x,y)
    dst = k2[matches[:, 1]][:, ::-1]

    model_robust, inliers = ransac(
        (src, dst),
        ProjectiveTransform,
        min_samples=4,
        residual_threshold=2.0,
        max_trials=5000,
    )
    assert model_robust is not None
    inliers = inliers.ravel().astype(bool)
    return src, dst, model_robust, inliers


def draw_matches(im1: np.ndarray, im2: np.ndarray, p1: np.ndarray, p2: np.ndarray, title: str, out_path: Path) -> None:
    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]
    h = max(h1, h2)
    canvas = np.zeros((h, w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = im1
    canvas[:h2, w1 : w1 + w2] = im2
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(canvas)
    for (x1, y1), (x2, y2) in zip(p1, p2):
        ax.plot([x1, x2 + w1], [y1, y2], "g-", lw=0.8, alpha=0.7)
        ax.scatter([x1], [y1], c="cyan", s=12)
        ax.scatter([x2 + w1], [y2], c="orange", s=12)
    ax.set_title(title)
    ax.axis("off")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p1 = BASE / "c1.jpg"
    p2 = BASE / "c2.jpg"
    im1 = io.imread(p1)
    im2 = io.imread(p2)
    if im1.shape[2] == 4:
        im1 = im1[..., :3]
    if im2.shape[2] == 4:
        im2 = im2[..., :3]

    # --- ORB pipeline (parts c, d) ---
    src, dst, h_orb, inliers = orb_match_and_homography(im1, im2)
    draw_matches(
        im1,
        im2,
        src[inliers],
        dst[inliers],
        f"ORB matches (RANSAC inliers: {int(inliers.sum())} / {len(inliers)})",
        BASE / "q3_orb_matches.png",
    )

    t_orb = h_orb
    w_orb = warp_image(im1, t_orb, im2.shape[:2])
    io.imsave(BASE / "q3_warped_orb.png", np.clip(w_orb, 0, 255).astype(np.uint8))
    diff_orb = abs_diff_vis(w_orb, im2.astype(np.float32))
    io.imsave(BASE / "q3_diff_orb.png", diff_orb)

    # --- Manual / few-point homography (part a, b) ---
    if MANUAL_NPZ.exists():
        data = np.load(MANUAL_NPZ)
        pts1 = data["pts1"]
        pts2 = data["pts2"]
    else:
        # Seed six inlier correspondences from ORB for a reproducible baseline.
        idx = np.flatnonzero(inliers)[:6]
        if len(idx) < 6:
            idx = np.arange(min(6, len(src)))
        pts1 = src[idx][:6]
        pts2 = dst[idx][:6]
        np.savez(MANUAL_NPZ, pts1=pts1, pts2=pts2)
        print(f"Created {MANUAL_NPZ} with 6 ORB-based correspondences; replace with clicked points if required.")

    pts1 = _ensure_float_xy(pts1)
    pts2 = _ensure_float_xy(pts2)
    draw_matches(im1, im2, pts1, pts2, "Six correspondences (manual / seeded)", BASE / "q3_manual_matches.png")

    t_man = estimate_homography_dlt(pts1, pts2)
    w_man = warp_image(im1, t_man, im2.shape[:2])
    io.imsave(BASE / "q3_warped_manual.png", np.clip(w_man, 0, 255).astype(np.uint8))
    diff_man = abs_diff_vis(w_man, im2.astype(np.float32))
    io.imsave(BASE / "q3_diff_manual.png", diff_man)

    n_inl = int(inliers.sum())
    n_tot = int(len(inliers))
    print("Saved: q3_manual_matches.png, q3_warped_manual.png, q3_diff_manual.png")
    print("Saved: q3_orb_matches.png, q3_warped_orb.png, q3_diff_orb.png")
    print(f"\n--- Interpretation ---")
    print(
        f"The homography maps c1 to the viewpoint of c2 (projective transform in the image plane). "
        f"q3_warped_*.png: c1 after warping; it should match c2 where the planar board model is valid. "
        f"q3_diff_*.png: per-pixel |difference| in RGB (brighter = larger misalignment). ORB used "
        f"{n_inl} RANSAC inlier correspondences out of {n_tot} putative matches; more inliers usually "
        f"imply a better-supported transform."
    )
    print("\n--- Discussion ---")
    print(
        "ORB + RANSAC spreads uncertainty over many matches, so the estimated homography is usually "
        "more stable and the warp/diff generally cleaner than a fit from only six point pairs, "
        "unless those six are chosen very carefully. Manual points on sharp corners can be sub-pixel "
        "accurate; a single bad click skews a small system badly, whereas many noisy features tend "
        "to average. Limitations: a homography is exact only for a plane with fixed viewpoint motion; "
        "parallax from height relief or a non-planar object breaks the model and shows as residual "
        "structure in the difference image. If manual_points.npz is auto-seeded from ORB, replace "
        "it with your own correspondences for the hand-marked part of the hand-in."
    )


if __name__ == "__main__":
    main()
