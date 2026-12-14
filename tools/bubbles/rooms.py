#!/usr/bin/env python3
"""Split a scene's floor plan into rooms, and note the openings between them.

    python tools/bubbles/rooms.py WALLS_NPZ SPARSE_DIR OUT.npz [--png PLAN.png]

WALLS_NPZ is walls.py's. The floor is where the low band (--low, shares of
the floor-to-ceiling height) is mostly free. A door is open low but has a
lintel above, and a window has wall above it too, so rooms are the pieces of
floor with no solid cell in --band, just above door height, nor a wall
column, both grown by --gap cells. A piece is a room if it holds a photo's
position or is --min-area (a share of the height, squared) big. The rest of
the floor, and where sightlines cross at --wide above the furniture
(--passes), goes to the nearest room. Where two rooms meet on floor that is
free low, there is an opening, noted, not opened: OUT.npz holds the rooms'
map in walls.py's plan grid (0 none, else the room), the photos' rooms, and
the openings (rooms a and b, centre, width). Single level scenes for now.
Needs numpy and scipy.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("walls")
    ap.add_argument("sparse")
    ap.add_argument("out")
    ap.add_argument("--low", type=float, nargs=2, default=[0.07, 0.35])
    ap.add_argument("--band", type=float, nargs=2, default=[0.6, 0.8])
    ap.add_argument("--wide", type=float, nargs=2, default=[0.4, 0.75])
    ap.add_argument("--passes", type=float, default=0.05,
                    help="sightlines crossing, a share of the floor's median")
    ap.add_argument("--gap", type=int, default=1, help="cells the separators grow by")
    ap.add_argument("--min-area", type=float, default=0.3)
    ap.add_argument("--png", help="draw the plan here")
    a = ap.parse_args()

    w = np.load(a.walls)
    solid, seen, wall = w["solid"], w["seen"], w["wall"]
    lo, E, cell = w["origin"], w["axes"], float(w["cell"])
    floor, ceil = float(w["floor"]), float(w["ceiling"])
    H = ceil - floor
    rel = (lo[2] + (np.arange(solid.shape[2]) + 0.5) * cell - floor) / H

    def band(b):
        return (rel >= b[0]) & (rel <= b[1])

    low_free = (solid | ~seen)[:, :, band(a.low)].mean(2) < 0.5
    C = []
    for im in read_images(Path(a.sparse) / "images.bin").values():
        R = qvec2rotmat(im["qvec"])
        C.append(-R.T @ im["tvec"])
    g = np.clip(((np.array(C) @ E.T - lo) / cell).astype(int)[:, :2], 0,
                np.array(low_free.shape) - 1)
    stood = np.zeros(low_free.shape, bool)
    stood[g[:, 0], g[:, 1]] = True   # floor wherever a photo was taken
    stood = ndimage.binary_dilation(stood, np.ones((5, 5)))
    plan = ndimage.binary_fill_holes(ndimage.binary_closing(low_free | stood, np.ones((3, 3))))
    sep = solid[:, :, band(a.band)].any(2) | wall
    sep = ndimage.binary_dilation(sep, np.ones((2 * a.gap + 1,) * 2))
    lab, n = ndimage.label(plan & ~sep)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    held = set(np.unique(lab[g[:, 0], g[:, 1]])) - {0}
    keep = [k for k in range(1, n + 1) if k in held or sizes[k - 1] * cell ** 2 >= (a.min_area * H) ** 2]
    room = np.zeros(plan.shape, np.int16)
    for i, k in enumerate(keep, 1):
        room[lab == k] = i
    # The rest of the floor, and the space sightlines cross at --wide above
    # furniture, go to the nearest room.
    passes = w["passes"][:, :, band(a.wide)].sum(2)
    wide = (passes >= a.passes * np.median(passes[plan])) & ~wall
    reach, _ = ndimage.label(plan | wide)
    reach = np.isin(reach, np.unique(reach[plan]))
    reach = ndimage.binary_fill_holes(reach) & ~wall
    _, (ii, jj) = ndimage.distance_transform_edt(room == 0, return_indices=True)
    room = np.where(reach, room[ii, jj], 0).astype(np.int16)
    cam_room = room[g[:, 0], g[:, 1]]
    # Openings: rooms meeting on floor that is free low and no wall.
    pairs = {}
    for d in ((1, 0), (0, 1)):
        r0 = room[: room.shape[0] - d[0], : room.shape[1] - d[1]]
        r1 = room[d[0]:, d[1]:]
        ok = (r0 > 0) & (r1 > 0) & (r0 != r1)
        lf = low_free | stood
        ok &= lf[d[0]:, d[1]:] & lf[: room.shape[0] - d[0], : room.shape[1] - d[1]]
        ok &= ~wall[d[0]:, d[1]:] & ~wall[: room.shape[0] - d[0], : room.shape[1] - d[1]]
        for i, j in np.argwhere(ok):
            key = tuple(sorted((int(r0[i, j]), int(r1[i, j]))))
            pairs.setdefault(key, []).append((i + 0.5 * d[0], j + 0.5 * d[1]))
    openings = []
    for (ra, rb), ij in sorted(pairs.items()):
        ij = np.array(ij)
        # A pair's contacts apart from each other are separate openings.
        cells = np.zeros(room.shape, bool)
        cells[ij[:, 0].astype(int), ij[:, 1].astype(int)] = True
        lab2, m = ndimage.label(cells, np.ones((3, 3)))
        for k in range(1, m + 1):
            p = np.argwhere(lab2 == k) + 0.5
            if len(p) < 2:
                continue
            q = p - p.mean(0)
            width = (np.ptp(q @ np.linalg.svd(q)[2][0]) + 1) * cell
            ctr = np.r_[lo[:2] + p.mean(0) * cell, floor] @ E
            openings.append([ra, rb, *ctr, width])
    openings = np.array(openings).reshape(-1, 6)

    areas = [(room == k).sum() * cell ** 2 for k in range(1, len(keep) + 1)]
    print(f"{len(keep)} rooms, areas {', '.join(f'{s:.2f}' for s in areas)}; "
          f"photos per room {np.bincount(cam_room, minlength=len(keep) + 1).tolist()}")
    for ra, rb, *_, wd in openings:
        print(f"opening between rooms {int(ra)} and {int(rb)}, {wd:.2f} wide")
    np.savez_compressed(a.out, origin=lo, axes=E, cell=cell, floor=floor, ceiling=ceil,
                        room=room, cam_room=cam_room, openings=openings)
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14, 14 * plan.shape[1] / plan.shape[0] + 1))
        plt.imshow(np.ma.masked_equal(room, 0).T, origin="lower", cmap="tab10",
                   vmin=0.5, vmax=10.5)
        plt.contour(wall.T, [0.5], colors="k", linewidths=0.8)
        for ra, rb, x, y, z, wd in openings:
            p = (np.array([x, y, z]) @ E.T - lo) / cell
            plt.plot(p[0], p[1], "k^")
            plt.annotate(f"{int(ra)}-{int(rb)}", (p[0], p[1]), fontsize=8)
        for k in range(1, len(keep) + 1):
            p = np.argwhere(room == k).mean(0)
            plt.annotate(str(k), p, fontsize=14, weight="bold")
        plt.plot(g[:, 0], g[:, 1], ".", color="grey", ms=2)
        plt.title("rooms; black lines walls, triangles openings, dots photos")
        plt.savefig(a.png, dpi=60)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
