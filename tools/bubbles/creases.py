"""Straight lines in space checked in the photos: a wall-to-ceiling line
shows as a ridge of the low-pass filtered Laplacian running along it.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from view_support import intrinsics

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat  # noqa: E402


def runs(Q, tol, gap, min_len, min_pts, seed=0, tries=300, most=60):
    """Straight runs in plan points Q: (centre, direction, t0, t1, inlier count)."""
    rng = np.random.default_rng(seed)
    free = np.ones(len(Q), bool)
    out = []
    for _ in range(most):
        idx = np.flatnonzero(free)
        if len(idx) < min_pts:
            break
        best = (0, None)
        for _ in range(tries):
            i, j = rng.choice(idx, 2, replace=False)
            d = Q[j] - Q[i]
            if np.linalg.norm(d) < 4 * tol:
                continue
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            inl = idx[np.abs((Q[idx] - Q[i]) @ n) <= tol]
            if len(inl) > best[0]:
                best = (len(inl), inl)
        if best[0] < min_pts:
            break
        inl = best[1]
        free[inl] = False
        c = Q[inl].mean(0)
        d = np.linalg.svd(Q[inl] - c, full_matrices=False)[2][0]
        t = np.sort((Q[inl] - c) @ d)
        cuts = np.flatnonzero(np.diff(t) > gap)
        for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
            if b - a >= min_pts and t[b - 1] - t[a] >= min_len:
                out.append((c, d, t[a], t[b - 1], b - a))
    return out


class Photos:
    """The photos' poses and, made as needed, their Laplacian of Gaussian."""

    def __init__(self, cams, imgs, folder, long_side=1600, sigma=1.5):
        self.imgs, self.cams, self.folder = imgs, cams, Path(folder)
        self.R = np.array([qvec2rotmat(i["qvec"]) for i in imgs])
        self.t = np.array([i["tvec"] for i in imgs])
        self.C = -np.einsum("kji,kj->ki", self.R, self.t)
        self.long_side, self.sigma = long_side, sigma
        self.cache = {}

    def log(self, j):
        if j not in self.cache:
            cam = self.cams[self.imgs[j]["camera_id"]]
            im = Image.open(self.folder / self.imgs[j]["name"])
            f = max(cam["width"], cam["height"]) / self.long_side
            im.draft("L", (int(cam["width"] / f), int(cam["height"] / f)))
            g = np.asarray(im.convert("L"), np.float32)
            s = g.shape[1] / cam["width"]
            self.cache[j] = (ndimage.gaussian_laplace(g, self.sigma), s)
        return self.cache[j]

    def project(self, j, P):
        cam = self.cams[self.imgs[j]["camera_id"]]
        fx, fy, cx, cy = intrinsics(cam)
        q = P @ self.R[j].T + self.t[j]
        z = q[:, 2]
        u = fx * q[:, 0] / np.maximum(z, 1e-9) + cx
        v = fy * q[:, 1] / np.maximum(z, 1e-9) + cy
        ok = (z > 1e-6) & (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])
        return np.stack([u, v], 1), ok


def views(photos, A, B, who, most=12):
    """Up to `most` of the photos `who` that see most of A-B, longest in them first."""
    P = A + np.linspace(0.05, 0.95, 9)[:, None] * (B - A)
    seen = []
    for j in who:
        uv, ok = photos.project(j, P)
        if ok.mean() >= 0.6:
            seen.append((np.linalg.norm(uv[ok][-1] - uv[ok][0]), j))
    return [j for _, j in sorted(seen, reverse=True)[:most]]


def on_line(photos, A, B, who, samples=40, reach=6, min_px=40):
    """The share of samples along A-B where the photos' Laplacian peaks, across
    the line within `reach` pixels, on it: the median over the photos `who`
    (None: under 3 see it)."""
    P = A + np.linspace(0.05, 0.95, samples)[:, None] * (B - A)
    seen = []
    for j in who:
        uv, ok = photos.project(j, P)
        if ok.mean() < 0.6:
            continue
        L = np.linalg.norm(uv[ok][-1] - uv[ok][0])
        seen.append((L, j, uv, ok))
    scores = []
    for L, j, uv, ok in seen:
        img, s = photos.log(j)
        q = uv[ok] * s
        if np.linalg.norm(q[-1] - q[0]) < min_px:
            continue
        d = (q[-1] - q[0]) / np.linalg.norm(q[-1] - q[0])
        n = np.array([-d[1], d[0]])
        o = np.arange(-reach, reach + 1)
        pts = q[:, None, :] + o[None, :, None] * n
        prof = np.abs(ndimage.map_coordinates(img, [pts[..., 1], pts[..., 0]], order=1))
        top = np.argmax(prof, 1)
        peak = prof[np.arange(len(prof)), top]
        good = (np.abs(o[top]) <= 1) & (peak > 2 * np.median(prof, 1))
        scores.append(good.mean())
    return float(np.median(scores)) if len(scores) >= 3 else None


def ridge_shift(photos, A, B, who, across, samples=40, reach=15, min_px=40):
    """How far, along each of the directions `across` (3D), the line A-B must
    move so the photos `who` see a ridge of the Laplacian along it: least
    squares over the photos' own offsets of the ridge, outliers dropped.
    None where fewer than 3 photos show one."""
    P = A + np.linspace(0.05, 0.95, samples)[:, None] * (B - A)
    M = 0.5 * (A + B)
    rows, rhs = [], []
    for j in who:
        uv, ok = photos.project(j, P)
        if ok.mean() < 0.8:
            continue
        img, s = photos.log(j)
        q = uv[ok] * s
        if np.linalg.norm(q[-1] - q[0]) < min_px:
            continue
        d = (q[-1] - q[0]) / np.linalg.norm(q[-1] - q[0])
        n = np.array([-d[1], d[0]])
        o = np.arange(-reach, reach + 1)
        pts = q[:, None, :] + o[None, :, None] * n
        prof = np.abs(ndimage.map_coordinates(img, [pts[..., 1], pts[..., 0]], order=1))
        mean = prof.mean(0)
        at = int(np.argmax(mean))
        if not 0 < at < len(o) - 1 or mean[at] < 1.5 * np.median(mean):
            continue
        if (np.abs(np.argmax(prof, 1) - at) <= 2).mean() < 0.3:
            continue
        # The image motion of the line's middle per unit of each direction.
        m0 = photos.project(j, M[None])[0][0]
        J = [(photos.project(j, (M + 1e-3 * v)[None])[0][0] - m0) / 1e-3 * s @ n for v in across]
        rows.append(J)
        rhs.append(o[at])
    if len(rows) < 3:
        return None
    J, b = np.array(rows), np.array(rhs, float)
    keep = np.ones(len(b), bool)
    for _ in range(3):
        x = np.linalg.lstsq(J[keep], b[keep], rcond=None)[0]
        res = np.abs(J @ x - b)
        keep = res <= max(2.0, 2.5 * np.median(res[keep]))
        if keep.sum() < 3:
            return None
    return x, int(keep.sum())
