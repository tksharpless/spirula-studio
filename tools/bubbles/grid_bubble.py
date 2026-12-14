#!/usr/bin/env python3
"""A viewing volume as a grid, not balls: one smooth, connected piece.

    python tools/bubbles/grid_bubble.py SPARSE_DIR BUBBLES_PLY RATED_NPZ OUT_DIR [--run RUN_DIR]

RATED_NPZ holds viewpoints rated good or bad (support_bubbles.py --cache).
On a grid aligned with BUBBLES_PLY's up (--cells along its longest side),
their share of good ones, smoothed over --sigma spacings, is the field; the
volume is where it reaches --keep, opened and closed by --smooth spacings,
the parts holding cameras kept, with --around spacings about each camera.
With --walls (walls.py), walls and solid cells stay outside and no path
crosses them. At each level the cameras stand on, pieces
holding cameras are joined to the main one by the cheapest path near that
height, bad cells costing --bad-cost; any pieces left are joined in 3D the
same way; paths are --corridor spacings wide, and with --widen so are
narrower necks. OUT_DIR gets bubble_grid.npz (signed distance, negative
inside, and the grid's frame), the same in a signed byte a cell for the
trainer and web viewer (bubble_grid.bin), bubble_mesh.ply (its boundary
faces) and, with --run, the boundary as faint splats added to the run's
model, for the web viewer. Needs numpy and scipy.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
from view_support import read_bubbles  # noqa: E402


def ball(r):
    k = int(np.ceil(r))
    g = np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1]
    return (g ** 2).sum(0) <= r * r + 1e-9


def grid_path(cost, src, dst):
    """Cells of the cheapest 26-connected path from any src cell to any dst cell."""
    shape, idx = cost.shape, np.arange(cost.size).reshape(cost.shape)
    rows, cols, w = [], [], []
    for d in np.ndindex(3, 3, 3):
        d = np.array(d) - 1
        if (d == 0).all() or tuple(d) < (0, 0, 0):
            continue
        sl0 = tuple(slice(max(0, -k), s - max(0, k)) for k, s in zip(d, shape))
        sl1 = tuple(slice(max(0, k), s - max(0, -k)) for k, s in zip(d, shape))
        a, b = idx[sl0].ravel(), idx[sl1].ravel()
        rows.append(a)
        cols.append(b)
        w.append(0.5 * (cost[sl0].ravel() + cost[sl1].ravel()) * np.linalg.norm(d))
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(cost.size, cost.size)).tocsr()
    dist, prev, _ = dijkstra(G, directed=False, indices=np.flatnonzero(src.ravel()),
                             min_only=True, return_predecessors=True)
    ends = np.flatnonzero(dst.ravel())
    if not len(ends) or not np.isfinite(dist[ends]).any():
        return None
    i, path = ends[np.argmin(dist[ends])], []
    while i >= 0:
        path.append(i)
        i = prev[i]
    out = np.zeros(cost.size, bool)
    out[path] = True
    return out.reshape(shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("bubbles")
    ap.add_argument("rated")
    ap.add_argument("out")
    ap.add_argument("--run", help="a run whose model gets the boundary as splats")
    ap.add_argument("--cells", type=int, default=96, help="along the longest side")
    ap.add_argument("--sigma", type=float, default=0.0,
                    help="smoothing of the ratings, spacings (0: the viewpoints' own spacing)")
    ap.add_argument("--keep", type=float, default=0.6, help="share of good viewpoints kept")
    ap.add_argument("--smooth", type=float, default=2.0, help="opening and closing, spacings")
    ap.add_argument("--bad-cost", type=float, default=10.0)
    ap.add_argument("--corridor", type=float, default=3.0, help="width of joining paths, spacings")
    ap.add_argument("--walls", help="walls.py's .npz: walls and solid cells stay outside")
    ap.add_argument("--widen", action="store_true",
                    help="widen necks narrower than a corridor (better left to after training)")
    ap.add_argument("--around", type=float, default=0.0,
                    help="keep this many spacings around each camera (0: none)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(a.rated)
    C, P, good = z["C"], z["P"], z["good"]
    B, R = read_bubbles(a.bubbles)
    head = open(a.bubbles).read().split("end_header\n", 1)[0]
    upl = [l for l in head.splitlines() if l.startswith("comment spirula_up")]
    up = np.array([float(t) for t in upl[0].split()[2:5]]) if upl else np.array([0, 0, 1.0])
    up /= np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    E = np.stack([e1, np.cross(up, e1), up])  # rows: grid axes
    spacing = np.median(np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1])

    # The grid covers the rated viewpoints.
    Pg = P @ E.T
    lo, hi = Pg.min(0), Pg.max(0)
    cell = (hi - lo).max() / a.cells
    shape = tuple(int(np.ceil(s)) + 1 for s in (hi - lo) / cell)
    centres = lo + (np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
                    + 0.5) * cell
    print(f"{len(C)} cameras, spacing {spacing:.3g}; grid {shape}, cell {cell:.3g}")

    # The field: the smoothed share of good viewpoints; no viewpoints near is bad.
    vs = (np.prod(hi - lo) / len(P)) ** (1 / 3)
    sigma = (a.sigma * spacing) if a.sigma > 0 else vs
    hit = np.zeros(shape)
    gd = np.zeros(shape)
    ij = np.clip(((Pg - lo) / cell).astype(int), 0, np.array(shape) - 1)
    np.add.at(hit, tuple(ij.T), 1)
    np.add.at(gd, tuple(ij.T), good.astype(float))
    hit_s = ndimage.gaussian_filter(hit, sigma / cell, mode="constant")
    gd_s = ndimage.gaussian_filter(gd, sigma / cell, mode="constant")
    expect = len(P) * cell ** 3 / np.prod(hi - lo)
    field = np.where(hit_s > 0.2 * expect, gd_s / np.maximum(hit_s, 1e-12), 0)
    print(f"field from {len(P)} viewpoints, sigma {sigma:.3g}; {good.mean():.0%} good")

    blocked = np.zeros(shape, bool)
    if a.walls:
        w = np.load(a.walls)
        wc = float(w["cell"])
        k = max(int(np.ceil(0.5 * cell / wc)), 1)   # no wall thinner than a cell here
        wall = ndimage.binary_dilation(w["wall"], np.ones((2 * k + 1,) * 2))
        g = ((centres @ E @ w["axes"].T - w["origin"]) / wc).astype(int)
        ok = ((g >= 0) & (g < w["solid"].shape)).all(-1)
        g = np.clip(g, 0, np.array(w["solid"].shape) - 1)
        blocked = ok & (wall[g[..., 0], g[..., 1]] | w["solid"][g[..., 0], g[..., 1], g[..., 2]])
        print(f"walls from {a.walls}: {blocked.mean():.1%} of cells blocked")
    cam = np.clip(((C @ E.T - lo) / cell).astype(int), 0, np.array(shape) - 1)
    blocked[tuple(cam.T)] = False   # a photo was taken from there
    field[blocked] = 0
    inside = field >= a.keep
    rs = a.smooth * spacing / cell
    if rs >= 1:
        inside = ndimage.binary_closing(ndimage.binary_opening(inside, ball(rs)), ball(rs))
    if a.around > 0:
        near = np.zeros(shape, bool)
        near[tuple(cam.T)] = True
        inside |= ndimage.binary_dilation(near, ball(a.around * spacing / cell))
    inside &= ~blocked
    cost = np.where(blocked, 1e6, 1 + (a.bad_cost - 1) * (1 - field))
    wid = ball(max(0.5 * a.corridor * spacing / cell, 0.5))

    def camera_pieces(mask, slab=None):
        lab, n = ndimage.label(mask, np.ones((3, 3, 3)))
        k = lab[tuple(cam.T)]
        if slab is not None:
            k = k[slab]
        return lab, np.unique(k[k > 0])

    # Each level the cameras stand on, joined within a slab around its height.
    ch = cam[:, 2]
    order = np.argsort(ch)
    cuts = np.flatnonzero(np.diff(ch[order]) > max(3 * spacing / cell, 2)) + 1
    for grp in np.split(order, cuts):
        if len(grp) < 0.05 * len(C):
            continue
        h = int(np.median(ch[grp]))
        band = max(int(np.ceil(1.5 * spacing / cell)), 1)
        slab = np.zeros(shape, bool)
        slab[:, :, max(h - band, 0):h + band + 1] = True
        on = np.zeros(len(C), bool)
        on[grp] = True
        joined = 0
        while True:
            lab, ks = camera_pieces(inside & slab, on)
            if len(ks) <= 1:
                break
            counts = [(lab[tuple(cam[on].T)] == k).sum() for k in ks]
            main = ks[int(np.argmax(counts))]
            other = [k for k in ks if k != main]
            path = grid_path(np.where(slab, cost, 1e6), lab == main, np.isin(lab, other))
            if path is None or blocked[path].any():
                break
            inside |= ndimage.binary_dilation(path, wid) & slab & ~blocked
            joined += 1
        print(f"level at {lo[2] + (h + 0.5) * cell:.2f} ({len(grp)} cameras): {joined} paths")
    while True:
        lab, ks = camera_pieces(inside)
        if len(ks) <= 1:
            break
        sizes = [(lab == k).sum() for k in ks]
        main = ks[int(np.argmax(sizes))]
        path = grid_path(cost, lab == main, np.isin(lab, [k for k in ks if k != main]))
        if path is None or blocked[path].any():
            break
        inside |= ndimage.binary_dilation(path, wid) & ~blocked
        print("joined two pieces in 3D")
    inside &= ~blocked
    # With --widen, necks narrower than a corridor, such as a doorway, widen to one.
    wide = ndimage.binary_opening(inside, wid)
    stay = np.where(inside, cost, 1e6)
    widened = 0
    for _ in range(50 if a.widen else 0):
        lab, ks = camera_pieces(wide)
        if len(ks) <= 1:
            break
        sizes = [(lab == k).sum() for k in ks]
        main = ks[int(np.argmax(sizes))]
        path = grid_path(stay, lab == main, np.isin(lab, [k for k in ks if k != main]))
        if path is None or not inside[path].all():
            break
        tube = ndimage.binary_dilation(path, wid) & ~blocked
        inside |= tube
        wide |= tube
        widened += 1
    if widened:
        print(f"widened {widened} necks")
    lab, ks = camera_pieces(inside)
    inside = np.isin(lab, ks)

    sdf = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * cell
    inC = inside[tuple(cam.T)]
    inP = inside[tuple(ij.T)]
    print(f"volume {inside.sum() * cell ** 3:.4g}; cameras inside {inC.sum()}/{len(C)}; "
          f"viewpoints inside: {inP.sum()}, {good[inP].mean():.1%} good "
          f"(outside {good[~inP].mean():.1%})")
    np.savez_compressed(out / "bubble_grid.npz", sdf=sdf.astype(np.float32), origin=lo,
                        axes=E, cell=cell, up=up)
    # For the web viewer: a line of JSON, then a signed byte per cell (C order).
    step = cell / 16
    q = np.clip(np.round(sdf / step), -127, 127).astype(np.int8)
    hdr = dict(format="spirula-bubble-grid", version=1, shape=list(sdf.shape),
               origin=[float(v) for v in lo], axes=E.tolist(), cell=float(cell), step=float(step),
               up=[float(v) for v in up])
    with open(out / "bubble_grid.bin", "wb") as f:
        f.write((json.dumps(hdr) + "\n").encode())
        f.write(q.tobytes())

    # Boundary faces as a mesh, in the dataset's frame.
    verts, faces = {}, []
    corner = lambda q: verts.setdefault(q, len(verts))
    for ax in range(3):
        for s in (-1, 1):
            sh = np.zeros(3, int)
            sh[ax] = s
            nb = np.zeros(shape, bool)
            src = tuple(slice(max(0, -k), n - max(0, k)) for k, n in zip(sh, shape))
            dst = tuple(slice(max(0, k), n - max(0, -k)) for k, n in zip(sh, shape))
            nb[src] = inside[dst]
            for c in np.argwhere(inside & ~nb):
                o = c + (sh > 0)
                u, v = [(ax + 1) % 3, (ax + 2) % 3]
                q = [tuple(o), tuple(o + np.eye(3, dtype=int)[u]),
                     tuple(o + np.eye(3, dtype=int)[u] + np.eye(3, dtype=int)[v]),
                     tuple(o + np.eye(3, dtype=int)[v])]
                ids = [corner(t) for t in q]
                faces.append(ids if s > 0 else ids[::-1])
    V = (lo + np.array(list(verts.keys())) * cell) @ E
    with open(out / "bubble_mesh.ply", "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 f"element face {len(faces)}\nproperty list uchar int vertex_indices\n"
                 "end_header\n").encode())
        f.write(V.astype("<f4").tobytes())
        rec = np.zeros(len(faces), [("n", "u1"), ("i", "<i4", 4)])
        rec["n"], rec["i"] = 4, np.array(faces)
        f.write(rec.tobytes())
    print(f"mesh: {len(V)} vertices, {len(faces)} faces")

    if a.run:
        from hole_map import read_splats  # noqa: E402
        from fit_patches import rot_to_quat  # noqa: E402
        run = Path(a.run)
        stj = json.load(open(run / "scene_transform.json"))["train_from_world"]
        s, Rt, tt = stj["scale"], np.array(stj["rotation"]["matrix_3x3"]), np.array(stj["translation"])
        plys = [p for p in run.glob("*.ply") if p.stem == run.name]
        head, props, sa = read_splats(plys[0])
        Pi = {k: i for i, k in enumerate(props)}
        shell = np.argwhere(inside & ~ndimage.binary_erosion(inside))
        gx = np.stack(np.gradient(sdf), -1)[tuple(shell.T)]
        n = gx @ E
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        X = (lo + (shell + 0.5) * cell) @ E
        m = np.zeros((len(X), len(props)), np.float32)
        m[:, [Pi["x"], Pi["y"], Pi["z"]]] = s * X @ Rt.T + tt
        hgt = (shell[:, 2] - shell[:, 2].min()) / max(np.ptp(shell[:, 2]), 1)
        col = np.stack([0.3 + 0.7 * hgt, 0.9 - 0.5 * hgt, 1.0 - 0.7 * hgt], 1)
        for j in range(3):
            m[:, Pi[f"f_dc_{j}"]] = (col[:, j] - 0.5) / 0.28209
        m[:, Pi["opacity"]] = np.log(0.25 / 0.75)
        m[:, Pi["scale_0"]] = m[:, Pi["scale_1"]] = np.log(0.6 * cell * s)
        m[:, Pi["scale_2"]] = np.log(0.05 * cell * s)
        for k, nk in enumerate(n):
            t = np.cross(nk, up)
            t = t / np.linalg.norm(t) if np.linalg.norm(t) > 1e-6 else e1
            q = rot_to_quat(Rt @ np.stack([t, np.cross(nk, t), nk], 1))
            for j in range(4):
                m[k, Pi[f"rot_{j}"]] = q[j]

        def write(path, body):
            lines = [f"element vertex {len(body)}\n" if l.startswith("element vertex") else l
                     for l in head.splitlines(keepends=True)]
            open(path, "wb").write("".join(lines).encode("latin-1") + body.astype("<f4").tobytes())

        write(out / "bubble_shell.ply", m)
        write(out / (plys[0].stem + "_shell.ply"), np.vstack([sa, m]))
        for f in ("background.webp", "scene_transform.json"):
            if (run / f).exists():
                shutil.copy(run / f, out / f)
        print(f"wrote {len(m)} shell splats")
    print("wrote", out)


if __name__ == "__main__":
    main()
