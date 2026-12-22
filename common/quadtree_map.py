"""
Adaptive quadtree refinement for locating islets of stability in the
Chirikov standard map (Nieto, Capeans, Sanjuan 2024).

Core idea: instead of a uniform grid, recursively subdivide only cells
whose corners disagree in classification (island / left-leak / right-leak).
Uniform cells stop immediately -> most compute goes to the fractal boundary.
"""
import os, sys  # noqa: E401  -- repository paths, see project_paths.py at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_paths import R2D, R4D  # noqa: E402,F401
import numpy as np

TWO_PI = 2 * np.pi
LEFT_LEAK = (0.1 * np.pi, 0.3 * np.pi)
RIGHT_LEAK = (1.7 * np.pi, 1.9 * np.pi)

def classify_points(theta0, p0, K, max_iter=2000):
    """
    Vectorized classification of many (theta,p) initial conditions at
    fixed K. Returns int array: 0=island, 1=left leak, 2=right leak.
    """
    theta = theta0.copy() % TWO_PI
    p = p0.copy() % TWO_PI
    label = np.full(theta.shape, -1, dtype=np.int8)   # -1 = undecided
    active = np.ones(theta.shape, dtype=bool)

    for _ in range(max_iter):
        if not active.any():
            break
        idx = np.where(active)[0] if theta.ndim == 1 else None
        p[active] = (p[active] + K * np.sin(theta[active])) % TWO_PI
        theta[active] = (theta[active] + p[active]) % TWO_PI

        th_a = theta[active]
        in_left = (th_a > LEFT_LEAK[0]) & (th_a < LEFT_LEAK[1])
        in_right = (th_a > RIGHT_LEAK[0]) & (th_a < RIGHT_LEAK[1])

        act_idx = np.flatnonzero(active)
        label[act_idx[in_left]] = 1
        label[act_idx[in_right]] = 2
        active[act_idx[in_left | in_right]] = False

    label[label == -1] = 0  # survived max_iter -> island
    return label


class QuadCell:
    __slots__ = ("theta_lo", "theta_hi", "p_lo", "p_hi", "label", "children")
    def __init__(self, theta_lo, theta_hi, p_lo, p_hi):
        self.theta_lo, self.theta_hi = theta_lo, theta_hi
        self.p_lo, self.p_hi = p_lo, p_hi
        self.label = None      # set if uniform leaf
        self.children = None   # list of 4 QuadCells if subdivided


def _corner_labels(cell, K, max_iter):
    th = np.array([cell.theta_lo, cell.theta_hi, cell.theta_lo, cell.theta_hi])
    pp = np.array([cell.p_lo, cell.p_lo, cell.p_hi, cell.p_hi])
    return classify_points(th, pp, K, max_iter)


def adaptive_refine(theta_range, p_range, K, max_depth=12, min_depth=4,
                     max_iter=2000, leaf_size_frac=None):
    """
    Build a quadtree over (theta,p) at fixed K.

    max_depth: hard cap on subdivision depth (resolution ~ range / 2^max_depth)
    min_depth: force at least this many subdivisions everywhere (avoids
               missing thin islets smaller than the initial grid)
    Returns: root QuadCell, and stats dict (n_evals, n_leaves).
    """
    root = QuadCell(theta_range[0], theta_range[1], p_range[0], p_range[1])
    stats = {"n_evals": 0, "n_leaves": 0}

    def recurse(cell, depth):
        corners = _corner_labels(cell, K, max_iter)
        stats["n_evals"] += 4
        uniform = np.all(corners == corners[0])

        if uniform and depth >= min_depth:
            cell.label = int(corners[0])
            stats["n_leaves"] += 1
            return
        if depth >= max_depth:
            # can't refine further; label by majority vote
            cell.label = int(np.bincount(corners).argmax())
            stats["n_leaves"] += 1
            return

        th_mid = 0.5 * (cell.theta_lo + cell.theta_hi)
        p_mid = 0.5 * (cell.p_lo + cell.p_hi)
        children = [
            QuadCell(cell.theta_lo, th_mid, cell.p_lo, p_mid),
            QuadCell(th_mid, cell.theta_hi, cell.p_lo, p_mid),
            QuadCell(cell.theta_lo, th_mid, p_mid, cell.p_hi),
            QuadCell(th_mid, cell.theta_hi, p_mid, cell.p_hi),
        ]
        for c in children:
            recurse(c, depth + 1)
        cell.children = children

    recurse(root, 0)
    return root, stats


def rasterize(root, nx=1000, ny=1000):
    """Convert quadtree to a dense label image + a depth image, for plotting
    and for apples-to-apples comparison with the paper's uniform-grid figures."""
    label_img = np.zeros((ny, nx), dtype=np.int8)
    depth_img = np.zeros((ny, nx), dtype=np.int16)
    th0, th1 = root.theta_lo, root.theta_hi
    p0, p1 = root.p_lo, root.p_hi

    def paint(cell, depth):
        if cell.children is None:
            x0 = int(round((cell.theta_lo - th0) / (th1 - th0) * nx))
            x1 = int(round((cell.theta_hi - th0) / (th1 - th0) * nx))
            y0 = int(round((cell.p_lo - p0) / (p1 - p0) * ny))
            y1 = int(round((cell.p_hi - p0) / (p1 - p0) * ny))
            label_img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = cell.label
            depth_img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = depth
        else:
            for c in cell.children:
                paint(c, depth + 1)

    paint(root, 0)
    return label_img, depth_img


def islet_area(root):
    """Sum of island-labeled cell areas (in theta*p units) -- exact, not rasterized."""
    total = 0.0
    def walk(cell):
        nonlocal total
        if cell.children is None:
            if cell.label == 0:
                total += (cell.theta_hi - cell.theta_lo) * (cell.p_hi - cell.p_lo)
        else:
            for c in cell.children:
                walk(c)
    walk(root)
    return total
