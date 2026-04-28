from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import io
from skimage.color import rgb2gray
from skimage.feature import ORB, match_descriptors
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform, warp

HERE = Path(__file__).resolve().parent
PTS_NPZ = HERE / "manual_points.npz"


def as_xy(pts):
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("expected Nx2 points")
    return pts


def fit_homography(src, dst):
    src, dst = as_xy(src), as_xy(dst)
    if len(src) < 4:
        raise ValueError("need at least 4 pairs")
    if hasattr(ProjectiveTransform, "from_estimate"):
        return ProjectiveTransform.from_estimate(src, dst)
    H = ProjectiveTransform()
    if not H.estimate(src, dst):
        raise RuntimeError("homography failed")
    return H


def warp_to(im1, H, shape_c2):
    return warp(im1, H.inverse, output_shape=shape_c2, preserve_range=True).astype(np.float32)


def rgb_diff(warped, ref):
    d = np.mean(np.abs(warped.astype(np.float32) - ref.astype(np.float32)), axis=2)
    d = (d / (d.max() + 1e-6) * 255).astype(np.uint8)
    return np.dstack([d, d, d])


def mae(warped, ref):
    return float(np.mean(np.abs(warped.astype(np.float64) - ref.astype(np.float64))))


def plot_matches(im1, im2, p1, p2, fname, title, max_lines=None):
    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]
    H = max(h1, h2)
    canvas = np.zeros((H, w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = im1
    canvas[:h2, w1:] = im2
    n = len(p1)
    idx = np.arange(n)
    if max_lines is not None and n > max_lines:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_lines, replace=False)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(canvas)
    for i in idx:
        x1, y1 = p1[i]
        x2, y2 = p2[i]
        ax.plot([x1, x2 + w1], [y1, y2], "g-", lw=0.5, alpha=0.5)
        ax.scatter([x1], [y1], c="c", s=8)
        ax.scatter([x2 + w1], [y2], c="orange", s=8)
    ax.set_title(title)
    ax.axis("off")
    fig.savefig(HERE / fname, dpi=120, bbox_inches="tight")
    plt.close(fig)


def orb_matches(im1, im2, nfeat=2000):
    g1, g2 = rgb2gray(im1), rgb2gray(im2)
    orb = ORB(n_keypoints=nfeat)
    orb.detect_and_extract(g1)
    k1, d1 = orb.keypoints, orb.descriptors
    orb.detect_and_extract(g2)
    k2, d2 = orb.keypoints, orb.descriptors
    m = match_descriptors(d1, d2, cross_check=True)
    # skimage keypoints are row,col — flip to x,y
    src = k1[m[:, 0]][:, ::-1]
    dst = k2[m[:, 1]][:, ::-1]
    return src, dst


def ransac_H(src, dst, thr=2.0):
    model, inl = ransac(
        (src, dst),
        ProjectiveTransform,
        min_samples=4,
        residual_threshold=thr,
        max_trials=5000,
    )
    assert model is not None
    return model, inl.ravel().astype(bool)


def load_or_seed_points(im1, im2):
    if PTS_NPZ.is_file():
        z = np.load(PTS_NPZ)
        return z["pts1"], z["pts2"]
    s, d = orb_matches(im1, im2)
    _, inl = ransac_H(s, d)
    pick = np.flatnonzero(inl)[:6] if inl.sum() >= 6 else np.arange(min(6, len(s)))
    p1, p2 = s[pick][:6], d[pick][:6]
    np.savez(PTS_NPZ, pts1=p1, pts2=p2)
    print("wrote", PTS_NPZ.name, "- replace with your own points from the clicking code")
    return p1, p2


def main():
    im1 = io.imread(HERE / "c1.jpg")
    im2 = io.imread(HERE / "c2.jpg")
    if im1.shape[-1] == 4:
        im1 = im1[..., :3]
    if im2.shape[-1] == 4:
        im2 = im2[..., :3]
    sh = im2.shape[:2]

    # --- (a) manual / few-point homography, warp c1 to c2 frame
    pts1, pts2 = load_or_seed_points(im1, im2)
    pts1, pts2 = as_xy(pts1), as_xy(pts2)
    plot_matches(im1, im2, pts1, pts2, "q3_manual_matches.png", "manual correspondences")
    H_man = fit_homography(pts1, pts2)
    warped_m = warp_to(im1, H_man, sh)
    io.imsave(HERE / "q3_warped_manual.png", np.clip(warped_m, 0, 255).astype(np.uint8))
    print("(a) N points:", len(pts1), "| saved q3_manual_matches.png, q3_warped_manual.png")

    # --- (b) difference image
    dm = rgb_diff(warped_m, im2.astype(np.float32))
    io.imsave(HERE / "q3_diff_manual.png", dm)
    err_m = mae(warped_m, im2)
    print("(b) q3_diff_manual.png | MAE vs c2:", round(err_m, 2))

    # --- (c) ORB + show matches
    src, dst = orb_matches(im1, im2)
    plot_matches(im1, im2, src, dst, "q3_orb_matches.png", "ORB matches", max_lines=400)
    print("(c)", len(src), "ORB matches | q3_orb_matches.png")

    # --- (d) homography from ORB, warp, diff, compare to (a)(b)
    H_o, inl = ransac_H(src, dst)
    plot_matches(
        im1,
        im2,
        src[inl],
        dst[inl],
        "q3_orb_inliers.png",
        "ORB inliers after RANSAC",
    )
    warped_o = warp_to(im1, H_o, sh)
    io.imsave(HERE / "q3_warped_orb.png", np.clip(warped_o, 0, 255).astype(np.uint8))
    dorb = rgb_diff(warped_o, im2.astype(np.float32))
    io.imsave(HERE / "q3_diff_orb.png", dorb)
    err_o = mae(warped_o, im2)
    print("(d) inliers", int(inl.sum()), "/", len(inl), "| q3_warped_orb.png q3_diff_orb.png")
    print("MAE manual", round(err_m, 2), "| MAE ORB", round(err_o, 2))
    # write the comparison / why they differ in the pdf report


if __name__ == "__main__":
    main()
