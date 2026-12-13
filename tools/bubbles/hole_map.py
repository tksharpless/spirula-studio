#!/usr/bin/env python3
"""Find well-photographed surface that a trained model leaves transparent.

    python tools/bubbles/hole_map.py SPARSE_DIR RUN_DIR OUT_DIR

A surface point is worth filling when at least --min-obs photos have it in
frame and unhidden (a depth test against the points), seen over at least
--span degrees. It is flat when a plane fits its --k nearest neighbours. Its
cover is the opacity the run's splats put on a short stretch of the ray from
each of its nearest observers, through it, of +-(--depth-tol x distance);
the median over --rays observers. A point worth filling with cover under
--hole is a hole. OUT_DIR gets holes.ply (markers only), a copy of the
model with the markers added, and the run's sky and scene transform, so the
copy opens in the web viewer as the run does. Needs numpy and scipy.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from view_support import intrinsics, read_ply_points, zbuffer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_cameras, read_images, read_points3D  # noqa: E402

COLOURS = {"hole, flat": (1.0, 0.1, 0.1), "hole, not flat": (1.0, 0.6, 0.0),
           "covered": (0.1, 0.5, 1.0)}


def read_splats(path):
    raw = open(path, "rb").read()
    h = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:h].decode("latin-1")
    props = [l.split()[2] for l in head.splitlines() if l.startswith("property float")]
    n = int(head.split("element vertex")[1].split()[0])
    a = np.frombuffer(raw, "<f4", count=n * len(props), offset=h).reshape(n, len(props))
    return head, props, a


def splat_geometry(props, a, s, R, t):
    """Centres, opacities and inverse covariances, taken into the dataset's frame."""
    P = {k: i for i, k in enumerate(props)}
    mu = (a[:, [P["x"], P["y"], P["z"]]].astype(np.float64) - t) @ R / s
    alpha = 1 / (1 + np.exp(-a[:, P["opacity"]].astype(np.float64)))
    sc = np.exp(a[:, [P["scale_0"], P["scale_1"], P["scale_2"]]].astype(np.float64)) / s
    q = a[:, [P["rot_0"], P["rot_1"], P["rot_2"], P["rot_3"]]].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    Rq = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                   2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                   2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)
    Rs = R.T @ Rq.reshape(-1, 3, 3)  # splat axes in the dataset frame
    Q = np.einsum("nij,nj,nkj->nik", Rs, 1 / np.maximum(sc, 1e-9) ** 2, Rs)
    return mu, alpha, sc.max(1), Q


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("run", help="run folder: a splat .ply and scene_transform.json")
    ap.add_argument("out")
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--span", type=float, default=5.0)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--flat", type=float, default=0.05, help="smallest/middle eigenvalue")
    ap.add_argument("--rays", type=int, default=3)
    ap.add_argument("--front", type=float, default=0.9, help="ray share before the point")
    ap.add_argument("--behind", type=float, default=0.5, help="ray share past the point")
    ap.add_argument("--hole", type=float, default=0.5)
    ap.add_argument("--grid", type=int, default=96)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--every", type=int, default=1, help="score every n-th point only")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)

    sparse = Path(a.sparse)
    cams = read_cameras(sparse / "cameras.bin")
    imgs = list(read_images(sparse / "images.bin", with_points=False).values())
    Rw = np.array([qvec2rotmat(i["qvec"]) for i in imgs])
    tw = np.array([i["tvec"] for i in imgs])
    C = -np.einsum("kji,kj->ki", Rw, tw)
    pts = read_points3D(sparse / "points3D.bin")
    X = pts["xyz"][pts["track_len"] >= 2]
    n = len(X)

    # Observers, depth-tested against the points themselves.
    M = np.zeros((n, len(imgs)), bool)
    for j, im in enumerate(imgs):
        cam = cams[im["camera_id"]]
        fx, fy, cx, cy = intrinsics(cam)
        W, H = cam["width"], cam["height"]
        cell = max(W, H) / a.grid
        shape = (int(np.ceil(H / cell)), int(np.ceil(W / cell)))
        q = X @ Rw[j].T + tw[j]
        z = q[:, 2]
        u = fx * q[:, 0] / np.maximum(z, 1e-9) + cx
        v = fy * q[:, 1] / np.maximum(z, 1e-9) + cy
        inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        c = (v / cell).astype(np.int64).clip(0, shape[0] - 1) * shape[1] + \
            (u / cell).astype(np.int64).clip(0, shape[1] - 1)
        zb = zbuffer(c[inside], z[inside], shape)
        M[:, j] = inside & (z <= zb[c] * (1 + a.tol))
    nobs = M.sum(1)
    span = np.zeros(n)
    for i in np.flatnonzero(nobs >= 2):
        r = X[i] - C[M[i]]
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        m = r.mean(0)
        m /= np.linalg.norm(m)
        span[i] = 2 * np.degrees(np.arccos(np.clip(r @ m, -1, 1)).max())
    worth = (nobs >= a.min_obs) & (span >= a.span)

    # Flatness from the nearest neighbours' spread.
    tree = cKDTree(X)
    dk, ik = tree.query(X, a.k + 1)
    N = X[ik[:, 1:]] - X[ik[:, 1:]].mean(1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", N, N))
    flat = ev[:, 0] <= a.flat * ev[:, 1]
    spacing = dk[:, 1]

    # The run's splats, in the dataset's frame.
    st = json.load(open(run / "scene_transform.json"))["train_from_world"]
    s, Rt, tt = st["scale"], np.array(st["rotation"]["matrix_3x3"]), np.array(st["translation"])
    plys = [p for p in run.glob("*.ply") if not p.stem.endswith("_classes")]
    head, props, sa = read_splats(plys[0])
    mu, alpha, smax, Q = splat_geometry(props, sa, s, Rt, tt)
    keep = alpha > 1 / 255
    mu, alpha, smax, Q = mu[keep], alpha[keep], smax[keep], Q[keep]
    r0 = np.quantile(3 * smax, 0.99)
    big = np.flatnonzero(3 * smax > r0)
    small = np.flatnonzero(3 * smax <= r0)
    stree = cKDTree(mu[small])
    print(f"{n} points, {worth.sum()} worth filling ({worth.mean():.0%}), {flat.mean():.0%} flat; "
          f"{len(mu)} splats, {len(big)} searched for every point")

    # Cover: the opacity on a short stretch of each nearest observer's ray.
    cover = np.full(n, np.nan)
    idx = np.flatnonzero(worth)[:: a.every]
    for i in idx:
        obs = np.flatnonzero(M[i])
        d = np.linalg.norm(C[obs] - X[i], axis=1)
        obs, d = obs[np.argsort(d)[: a.rays]], np.sort(d)[: a.rays]
        L = max(a.front, a.behind) * d.max()
        cand = np.concatenate([small[stree.query_ball_point(X[i], r0 + L)], big])
        w = X[i] - mu[cand]
        Qw = np.einsum("nij,nj->ni", Q[cand], w)
        wQw = (w * Qw).sum(1)
        vals = []
        for o, dist in zip(obs, d):
            uu = (X[i] - C[o]) / dist
            Qu = np.einsum("nij,j->ni", Q[cand], uu)
            uQu = Qu @ uu
            uQw = Qw @ uu
            tt_ = np.clip(-uQw / np.maximum(uQu, 1e-30), -a.front * dist, a.behind * dist)
            d2 = wQw + 2 * tt_ * uQw + tt_ * tt_ * uQu
            g = np.minimum(alpha[cand] * np.exp(-0.5 * np.maximum(d2, 0)), 0.99)
            vals.append(1 - np.exp(np.log1p(-g).sum()))
        cover[i] = np.median(vals)
    worth &= ~np.isnan(cover)
    hole = worth & (cover < a.hole)
    cls = {"hole, flat": hole & flat, "hole, not flat": hole & ~flat, "covered": worth & ~hole}
    print(f"cover of the points worth filling: median {np.nanmedian(cover):.2f}; "
          f"holes {hole.sum()} ({hole.sum() / max(worth.sum(), 1):.1%}), of which flat "
          f"{(hole & flat).sum()} ({(hole & flat).sum() / max(hole.sum(), 1):.0%}); "
          f"flat points that are holes {(hole & flat).sum() / max((worth & flat).sum(), 1):.1%}, "
          f"other points {(hole & ~flat).sum() / max((worth & ~flat).sum(), 1):.1%}")

    # Markers: small opaque splats in the run's own frame, holes only, coloured by class.
    out.mkdir(parents=True, exist_ok=True)
    P = {k: i for i, k in enumerate(props)}
    rows = []
    for name in ("hole, flat", "hole, not flat"):
        sel = cls[name]
        m = np.zeros((sel.sum(), len(props)), np.float32)
        m[:, [P["x"], P["y"], P["z"]]] = s * X[sel] @ Rt.T + tt
        for j, c in enumerate(COLOURS[name]):
            m[:, P[f"f_dc_{j}"]] = (c - 0.5) / 0.28209
        m[:, P["opacity"]] = 6.0
        lg = np.log(np.maximum(0.3 * spacing[sel] * s, 1e-6))
        for j in range(3):
            m[:, P[f"scale_{j}"]] = lg
        m[:, P["rot_0"]] = 1.0
        rows.append(m)
    marks = np.vstack(rows)

    def write(path, body):
        lines = head.splitlines(keepends=True)
        lines = [f"element vertex {len(body)}\n" if l.startswith("element vertex") else l
                 for l in lines]
        open(path, "wb").write("".join(lines).encode("latin-1") + body.astype("<f4").tobytes())

    write(out / "holes.ply", marks)
    write(out / (plys[0].stem + "_holes.ply"), np.vstack([sa, marks]))
    for f in ("background.webp", "scene_transform.json"):
        if (run / f).exists():
            shutil.copy(run / f, out / f)
    print(f"wrote {len(marks)} markers to {out}")


if __name__ == "__main__":
    main()
