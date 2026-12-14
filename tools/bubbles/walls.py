#!/usr/bin/env python3
"""Walls for the viewing volume, carved from the photos' sightlines.

    python tools/bubbles/walls.py SPARSE_DIR BUBBLES_PLY OUT.npz

Each tie point's sightline from each photo that saw it passes through the
cells before it and ends in its own. A cell is solid where sightlines end
more than they pass (and not alone, nor where a photo was taken), unseen
where few reach it, free otherwise: a doorway
hung with cards stays free, as sightlines pass between them. A wall is a
column, along BUBBLES_PLY's up, with solid or unseen cells low (--low,
shares of the floor-to-ceiling height) and high (--high), free floor on
both sides within --thick, running on for --length (both shares of the
height), and no photo taken from it: a door is free low, a window has wall
under it, a sofa is thick, a chair short. Single
level scenes for now; floor and ceiling are the points' 2nd and 98th
height percentiles. OUT.npz holds the grid's frame, the counts, solid and
the wall columns. Needs numpy and scipy.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_images, read_points3D  # noqa: E402


def frame(up):
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(up, e1), up])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("bubbles", help="a bubbles .ply recording the up (comment spirula_up)")
    ap.add_argument("out")
    ap.add_argument("--cell", type=float, default=0.0, help="0: a third of the camera spacing")
    ap.add_argument("--low", type=float, nargs=2, default=[0.07, 0.35])
    ap.add_argument("--high", type=float, nargs=2, default=[0.85, 0.97])
    ap.add_argument("--thick", type=float, default=0.12, help="thickest wall, share of the height")
    ap.add_argument("--length", type=float, default=0.3, help="shortest wall, share of the height")
    ap.add_argument("--solid", type=float, default=0.5, help="ends over ends + passes")
    ap.add_argument("--seen", type=float, default=3, help="sightlines for a cell to be seen")
    a = ap.parse_args()

    head = open(a.bubbles).read().split("end_header\n", 1)[0]
    upl = [l for l in head.splitlines() if l.startswith("comment spirula_up")]
    up = np.array([float(t) for t in upl[0].split()[2:5]]) if upl else np.array([0, 0, 1.0])
    E = frame(up / np.linalg.norm(up))

    sp = Path(a.sparse)
    pts = read_points3D(sp / "points3D.bin")
    row = {int(k): i for i, k in enumerate(pts["ids"])}
    X = pts["xyz"]
    imgs = read_images(sp / "images.bin")
    C, A, B = [], [], []
    for im in imgs.values():
        R = qvec2rotmat(im["qvec"])
        c = -R.T @ im["tvec"]
        ids = im["p3D"][im["p3D"] != np.uint64(2 ** 64 - 1)]
        k = np.array([row.get(int(i), -1) for i in ids])
        k = k[k >= 0]
        C.append(c)
        A.append(np.repeat(len(C) - 1, len(k)))
        B.append(k)
    C, A, B = np.array(C), np.concatenate(A), np.concatenate(B)
    spacing = np.median(np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1])
    cell = a.cell or spacing / 3

    Xg, Cg = X @ E.T, C @ E.T
    lo = np.minimum(np.percentile(Xg, 0.5, 0), Cg.min(0)) - 2 * cell
    hi = np.maximum(np.percentile(Xg, 99.5, 0), Cg.max(0)) + 2 * cell
    shape = tuple(int(np.ceil(s)) for s in (hi - lo) / cell)
    n = int(np.prod(shape))
    print(f"{len(C)} photos, {len(X)} points, {len(A)} sightlines; grid {shape}, cell {cell:.3g}")

    def flat(g):
        ok = ((g >= 0) & (g < shape)).all(-1)
        return np.ravel_multi_index(tuple(g[ok].T), shape)

    ends = np.bincount(flat(((Xg[B] - lo) / cell).astype(int)), minlength=n).astype(np.float32)
    passes = np.zeros(n, np.float32)
    L = np.linalg.norm(Xg[B] - Cg[A], axis=1)
    order = np.argsort(L)
    step = cell / 2
    for ch in np.array_split(order, max(1, len(order) // 20000)):
        m = int(np.ceil(L[ch].max() / step))
        t = np.arange(m) * step
        keep = t[None] < (L[ch, None] - 1.5 * cell)   # stop short of the point's own cell
        d = (Xg[B[ch]] - Cg[A[ch]]) / L[ch, None]
        q = Cg[A[ch], None] + t[None, :, None] * d[:, None]
        passes += 0.5 * np.bincount(flat(((q[keep] - lo) / cell).astype(int)), minlength=n)
    ends, passes = ends.reshape(shape), passes.reshape(shape)
    seen = ends + passes >= a.seen
    solid = seen & (ends >= a.seen) & (ends > a.solid * (ends + passes))
    solid &= ndimage.convolve(solid.astype(np.uint8), np.ones((3, 3, 3), np.uint8),
                              mode="constant") > 1   # not alone
    stood = np.clip(((Cg - lo) / cell).astype(int), 0, np.array(shape) - 1)
    body = np.zeros(shape, bool)
    body[tuple(stood.T)] = True
    r = max(int(round(0.5 * spacing / cell)), 1)
    solid &= ~ndimage.binary_dilation(body, np.ones((2 * r + 1,) * 3))   # the camera's own space

    h = Xg[:, 2]
    floor, ceil = np.percentile(h, [2, 98])
    z = lo[2] + (np.arange(shape[2]) + 0.5) * cell
    rel = (z - floor) / (ceil - floor)
    blocked = solid | ~seen
    low = blocked[:, :, (rel >= a.low[0]) & (rel <= a.low[1])].any(2)
    high = blocked[:, :, (rel >= a.high[0]) & (rel <= a.high[1])].any(2)
    # Thin: free floor on both sides within --thick, as a partition has and a sofa has not.
    H = ceil - floor
    K = max(int(round(a.thick * H / cell)), 1)
    near = []
    for d in ((1, 0), (0, 1), (1, 1), (1, -1)):
        side = [np.zeros(low.shape, bool), np.zeros(low.shape, bool)]
        for j, sg in enumerate((1, -1)):
            for k in range(1, K + 1):
                side[j] |= np.roll(~low, (-sg * k * d[0], -sg * k * d[1]), (0, 1))
        near.append(side[0] & side[1])
    wall = low & high & np.any(near, 0)
    # Long: a wall runs on, a chair does not.
    lab, n = ndimage.label(wall, np.ones((3, 3)))
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        ij = np.argwhere(lab[sl] == k) * cell
        if len(ij) < 2 or np.ptp((ij - ij.mean(0)) @ np.linalg.svd(ij - ij.mean(0))[2][0]) < a.length * H:
            wall[sl][lab[sl] == k] = False
    wall[stood[:, 0], stood[:, 1]] = False   # where a photo was taken from is no wall
    print(f"floor {floor:.3f}, ceiling {ceil:.3f}; solid {solid.mean():.1%}, unseen {(~seen).mean():.1%}; "
          f"wall columns {wall.mean():.1%}")
    np.savez_compressed(a.out, origin=lo, axes=E, cell=cell, up=E[2], floor=floor, ceiling=ceil,
                        ends=ends, passes=passes, solid=solid, seen=seen, wall=wall)

    print("wrote", a.out)


if __name__ == "__main__":
    main()
