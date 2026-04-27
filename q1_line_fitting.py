"""
IT5437 Assignment 2 — Question 1: TLS on first line; sequential RANSAC for three lines.

Uses the same flattening as the assignment handout (row-major ravel of X_cols/Y_cols).
"""

from __future__ import annotations

import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent


def tls_line_2d(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Total least squares line n·x + c = 0 with ||n|| = 1 (minimize orthogonal errors)."""
    mu = xy.mean(axis=0)
    centered = xy - mu
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n = vt[-1]
    c = float(-n @ mu)
    return n, c


def ransac_line_tls_refine(
    points: np.ndarray,
    distance_thresh: float,
    *,
    max_iterations: int = 50_000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """2-point RANSAC for a line; refine coefficients with TLS on inliers."""
    rng = rng or np.random.default_rng()
    n_pts = len(points)
    best_count = -1
    best_n: np.ndarray | None = None
    best_c: float | None = None
    best_mask: np.ndarray | None = None

    for _ in range(max_iterations):
        i, j = rng.choice(n_pts, 2, replace=False)
        p1, p2 = points[i], points[j]
        d = p2 - p1
        ln = np.linalg.norm(d)
        if ln < 1e-9:
            continue
        n = np.array([-d[1], d[0]], dtype=np.float64)
        n /= ln
        c = float(-n @ p1)
        dists = np.abs(points @ n + c)
        inl = dists < distance_thresh
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_n, best_c, best_mask = n, c, inl

    assert best_n is not None and best_mask is not None
    inlier_pts = points[best_mask]
    n_r, c_r = tls_line_2d(inlier_pts)
    if n_r @ best_n < 0:
        n_r = -n_r
        c_r = float(-n_r @ inlier_pts.mean(axis=0))
    return n_r, c_r, best_mask


def load_dataset(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", skip_header=1)


def main() -> None:
    csv_path = BASE / "lines.csv"
    d = load_dataset(csv_path)

    # (a) First line only: columns x1, y1
    x1, y1 = d[:, 0], d[:, 3]
    xy1 = np.column_stack([x1, y1])
    n1, c1 = tls_line_2d(xy1)
    slope1 = -n1[0] / n1[1]
    intercept1 = -c1 / n1[1]
    print("=== (a) TLS using only the first line (x1, y1) ===")
    print(f"Unit normal n = [{n1[0]:.8f}, {n1[1]:.8f}]")
    print(f"Implicit form: {n1[0]:.8f} * x + {n1[1]:.8f} * y + {c1:.8f} = 0")
    print(f"Slope–intercept: y = {slope1:.8f} * x + {intercept1:.8f}")

    # (b) All points, same pairing as handout
    x_cols, y_cols = d[:, :3], d[:, 3:]
    pts = np.column_stack([x_cols.ravel(), y_cols.ravel()])

    # Distance threshold ~ max inlier noise (~1.3); sequential masking as in the hint.
    dist_thresh = 1.2
    remaining = np.ones(len(pts), dtype=bool)
    print("\n=== (b) Sequential RANSAC + TLS on consensus (then mask) ===")
    print(f"Distance threshold = {dist_thresh}")
    for k in range(3):
        sub_idx = np.where(remaining)[0]
        sub = pts[remaining]
        n, c, mask_local = ransac_line_tls_refine(
            sub, dist_thresh, rng=np.random.default_rng(42 + k)
        )
        in_global = sub_idx[mask_local]
        remaining[in_global] = False
        slope = -n[0] / n[1]
        icept = -c / n[1]
        idx_line1 = np.arange(0, 300, 3)
        idx_line2 = np.arange(1, 300, 3)
        idx_line3 = np.arange(2, 300, 3)
        c1n = int(np.isin(in_global, idx_line1).sum())
        c2n = int(np.isin(in_global, idx_line2).sum())
        c3n = int(np.isin(in_global, idx_line3).sum())
        print(f"\nLine fit #{k + 1}:")
        print(f"  n = [{n[0]:.8f}, {n[1]:.8f}], c = {c:.8f}")
        print(f"  y = {slope:.8f} * x + {icept:.8f}")
        print(f"  Inliers: {len(in_global)} (counts from cols x1/x2/x3: {c1n}, {c2n}, {c3n})")

    n_unassigned = int(remaining.sum())
    print(f"\nPoints not assigned to any of the three lines: {n_unassigned}")

    print("\n--- Interpretation ---")
    print(
        f"(a) Using only (x1, y1), TLS finds the line that best matches all first-column "
        f"samples in the least-squares sense. It is a single global line for that feature — "
        f"it does not separate the other two structures in the full dataset."
    )
    print(
        f"(b) Sequential RANSAC+TLS recovers up to three dominant lines. The inlier column "
        f"breakdowns (x1, x2, x3) show which of the three original line families contributed "
        f"inliers to each fit; a fit dominated by one column is consistent with that column "
        f"lying on a distinct line. Points still within distance {dist_thresh} of no remaining "
        f"line are labeled outlier-like; you have {n_unassigned} such point(s) here."
    )
    print("\n--- Discussion ---")
    print(
        "The distance threshold encodes a noise versus completeness tradeoff: too small drops "
        "valid inliers; too large absorbs wrong structure. Order matters for sequential RANSAC: "
        "the first fit removes the strongest line in the current point set, so the second and "
        "third fits operate on sparser mixtures. Why TLS on (a) is not a substitute for (b): "
        "one column of coordinates does not represent all three line-generating processes at once, "
        "and a single SVD line cannot be three different lines in the ravelled full set."
    )

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(pts[:, 0], pts[:, 1], s=8, c="0.5", alpha=0.35, label="All points")
        xs = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 200)
        ax.plot(xs, slope1 * xs + intercept1, "r-", lw=2, label="(a) TLS line 1 only")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Q1(a): TLS fit to (x1, y1) only")
        out = BASE / "q1a_tls_line1.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"\nSaved plot: {out}")
        plt.close(fig)
    except ImportError:
        print("(matplotlib not available; skip plot)")


if __name__ == "__main__":
    main()
