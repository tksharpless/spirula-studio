#!/usr/bin/env python3
"""Measure how well the photos support views from inside the viewing volume.

    python tools/bubbles/view_support.py SPARSE_DIR BUBBLES_PLY

A view is a cone: a viewpoint, a direction, and the cameras' half field of
view. The points are COLMAP's, or any set in its frame (--points-ply),
thinned to one per voxel. A point's observers are the photos whose frames
hold it, depth-tested against the points with --occlusion, or with --tracks
the photos a tie point was matched in. One in the cone is supported when at
least --min-obs observers saw it from within --angle degrees of the view's
ray to it, so the view sees it much as they did. A view's support is the
in-cone share of supported points (with --occlusion, those the viewpoint
sees), weighted by 1/distance^2 for screen area; points past --far times the
cameras' spread count as background and are left out, and so are views with
too few points in them. Views are binned by depth inside the volume, in
multiples of the cameras' median spacing (negative: outside, up to
--outside), and by the angle between the view and the way out from the
volume's centre; then by the angle to the nearest axis of the photos within
--near spacings. The cameras' own views are the reference row. Needs numpy.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_cameras, read_images, read_points3D  # noqa: E402


def read_bubbles(path):
    lines = open(path).read().split("end_header\n", 1)[1].split()
    a = np.array(lines, float).reshape(-1, 4)
    return a[:, :3], a[:, 3]


def fibonacci(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(np.maximum(0, 1 - z * z))
    a = 2.39996323 * np.arange(n)
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def half_fov(cam):
    p, w = cam["params"], cam["width"]
    f = p[0]
    return np.arctan(0.5 * w / f) if cam["model"] != "EQUIRECTANGULAR" else np.pi / 2


def intrinsics(cam):
    p, m = cam["params"], cam["model"]
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
             "RADIAL_FISHEYE", "SIMPLE_FISHEYE", "SIMPLE_DIVISION"):
        return p[0], p[0], p[1], p[2]
    return p[0], p[1], p[2], p[3]


def read_ply_points(path):
    """x, y, z of a .ply's vertices (ascii or binary, a mesh's faces ignored)."""
    raw = open(path, "rb").read()
    h = raw.index(b"end_header") + len(b"end_header")
    h += 2 if raw[h : h + 2] == b"\r\n" else 1
    lines = raw[:h].decode("latin-1").splitlines()
    fmt = lines[1].split()[1]
    types = dict(char="i1", uchar="u1", short="i2", ushort="u2", int="i4", uint="u4",
                 float="f4", double="f8", int8="i1", uint8="u1", int16="i2", uint16="u2",
                 int32="i4", uint32="u4", float32="f4", float64="f8")
    elem, props = None, []
    for l in lines:
        w = l.split()
        if w[:1] == ["element"]:
            if elem == "vertex":
                break
            if props:
                raise ValueError("vertices must come first in " + str(path))
            elem, n = w[1], int(w[2])
        elif w[:1] == ["property"] and elem == "vertex":
            if w[1] == "list":
                raise ValueError("list property in the vertices of " + str(path))
            props.append((w[2], types[w[1]]))
    names = [n for n, _ in props]
    if fmt == "ascii":
        body = raw[h:].decode("latin-1").split("\n", n)[:n]
        a = np.array([l.split()[: len(props)] for l in body], float)
        return a[:, [names.index(k) for k in "xyz"]]
    end = "<" if fmt == "binary_little_endian" else ">"
    dt = np.dtype([(k, end + t) for k, t in props])
    a = np.frombuffer(raw, dt, count=n, offset=h)
    return np.stack([a[k].astype(np.float64) for k in "xyz"], 1)


def voxel_thin(X, n, rng):
    """About n points, one per occupied voxel, so the surface is sampled evenly."""
    if len(X) <= n:
        return X
    lo, hi = np.log(1e-6), np.log(np.ptp(X, 0).max())
    for _ in range(30):
        size = np.exp(0.5 * (lo + hi))
        key = np.floor(X / size).astype(np.int64)
        m = len(np.unique(key, axis=0))
        if abs(m - n) < 0.05 * n:
            break
        lo, hi = (lo, np.log(size)) if m < n else (np.log(size), hi)
    order = rng.permutation(len(X))
    _, first = np.unique(key[order], axis=0, return_index=True)
    return X[order[first]]


def zbuffer(cells, depth, shape):
    z = np.full(shape[0] * shape[1], np.inf)
    np.minimum.at(z, cells, depth)
    return z


def load(sparse, max_points, seed, frames, points_ply=None, occlusion=False,
         max_occluders=300000, tol=0.05, grid=96):
    sparse = Path(sparse)
    cams = read_cameras(sparse / "cameras.bin")
    imgs = list(read_images(sparse / "images.bin", with_points=not frames).values())
    Rw = np.array([qvec2rotmat(i["qvec"]) for i in imgs])
    t = np.array([i["tvec"] for i in imgs])
    C = -np.einsum("kji,kj->ki", Rw, t)
    A = Rw[:, 2]  # optical axes, world frame
    fov = np.median([half_fov(cams[i["camera_id"]]) for i in imgs])
    g = np.random.default_rng(seed)
    if points_ply:
        if not frames:
            raise ValueError("--tracks needs the COLMAP points")
        allX = read_ply_points(points_ply)
    else:
        pts = read_points3D(sparse / "points3D.bin")
        keep = np.flatnonzero(pts["track_len"] >= 2)
        allX = pts["xyz"][keep]
    X = voxel_thin(allX, max_points, g)
    O = voxel_thin(allX, max_occluders, g) if occlusion else None
    M = np.zeros((len(X), len(imgs)), bool)
    if frames:
        # Observers: every photo whose frame holds the point, in front of it,
        # and with occlusion, not behind the nearest occluder in its cell.
        for j, im in enumerate(imgs):
            cam = cams[im["camera_id"]]
            fx, fy, cx, cy = intrinsics(cam)
            W, H = cam["width"], cam["height"]
            cell = max(W, H) / grid
            shape = (int(np.ceil(H / cell)), int(np.ceil(W / cell)))

            def project(P):
                q = P @ Rw[j].T + t[j]
                z = q[:, 2]
                u = fx * q[:, 0] / np.maximum(z, 1e-9) + cx
                v = fy * q[:, 1] / np.maximum(z, 1e-9) + cy
                inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                c = (v / cell).astype(np.int64).clip(0, shape[0] - 1) * shape[1] + \
                    (u / cell).astype(np.int64).clip(0, shape[1] - 1)
                return inside, c, z

            inside, c, z = project(X)
            if O is not None:
                oi, oc, oz = project(O)
                zb = zbuffer(oc[oi], oz[oi], shape)
                inside &= z <= zb[c] * (1 + tol)
            M[:, j] = inside
    else:
        ids = pts["ids"][keep]
        X = allX
        if len(X) > max_points:
            pick = np.sort(g.choice(len(X), max_points, replace=False))
            ids, X = ids[pick], X[pick]
        index = {int(pid): k for k, pid in enumerate(ids)}
        M = np.zeros((len(X), len(imgs)), bool)
        for j, im in enumerate(imgs):
            for pid in im["p3D"]:
                k = index.get(int(pid))
                if k is not None:
                    M[k, j] = True
    U = (X[:, None] - C[None]).astype(np.float32)
    U /= np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-12)
    U[~M] = 0
    return C, A, fov, X, U, O


def sphere_cells(v, n=128):
    """Equirectangular cells (n x n/2) of unit directions."""
    lon = (np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (2 * np.pi)
    lat = np.arccos(np.clip(v[:, 2], -1, 1)) / np.pi
    return (lat * (n // 2)).astype(np.int64).clip(0, n // 2 - 1) * n + \
        (lon * n).astype(np.int64).clip(0, n - 1)


def score(p, dirs, X, U, cos_obs, min_obs, cos_fov, w_far, min_pts, O=None, tol=0.05):
    v = X - p
    d = np.linalg.norm(v, axis=1)
    v /= np.maximum(d, 1e-12)[:, None]
    seen = 1.0
    if O is not None:
        # Only points the viewpoint itself sees count: a coarse depth map around it.
        o = O - p
        od = np.linalg.norm(o, axis=1)
        zb = zbuffer(sphere_cells(o / np.maximum(od, 1e-12)[:, None]), od, (64, 128))
        seen = (d <= zb[sphere_cells(v)] * (1 + tol)).astype(float)
    ok = (np.einsum("nkd,nd->nk", U, v.astype(np.float32)) >= cos_obs).sum(1) >= min_obs
    near = (d <= w_far).astype(float) * seen
    w = near / np.maximum(d, 1e-9) ** 2
    inc = (v @ dirs.T >= cos_fov).astype(float)  # points x directions
    tot = w @ inc
    sup = (w * ok) @ inc
    cnt = near @ inc
    s = np.where(tot > 0, sup / np.maximum(tot, 1e-30), np.nan)
    s[cnt < min_pts] = np.nan
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("bubbles")
    ap.add_argument("--angle", type=float, default=15.0, help="degrees from an observer's ray")
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--far", type=float, default=8.0, help="background past this x camera spread")
    ap.add_argument("--views", type=int, default=1500, help="viewpoints sampled in the volume")
    ap.add_argument("--dirs", type=int, default=96)
    ap.add_argument("--points", type=int, default=20000)
    ap.add_argument("--points-ply", help="any point set in the model's frame, e.g. a dense "
                    "cloud or mesh, in place of the COLMAP points")
    ap.add_argument("--occlusion", action="store_true",
                    help="depth-test points against the point set, per photo and per view")
    ap.add_argument("--tracks", action="store_true",
                    help="observers from the tie points' tracks, not the photos' frames")
    ap.add_argument("--min-pts", type=int, default=30, help="fewer in the cone: not scored")
    ap.add_argument("--outside", type=float, default=1.0, help="spacings sampled past the edge")
    ap.add_argument("--near", type=float, default=2.0, help="photos this close, in spacings")
    ap.add_argument("--bad", type=float, default=0.7, help="support below this is a bad view")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    C, A, fov, X, U, O = load(a.sparse, a.points, a.seed, not a.tracks, a.points_ply,
                              a.occlusion)
    B, R = read_bubbles(a.bubbles)
    gap = lambda P: (np.linalg.norm(P[:, None] - B[None], axis=2) - R[None]).min(1)
    c0 = C.mean(0)
    spread = np.median(np.linalg.norm(C - c0, axis=1))
    nn = np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1]
    spacing = np.median(nn)
    w_far = a.far * spread + np.linalg.norm(C - c0, axis=1).max()
    print(f"{len(C)} cameras, half FOV {np.degrees(fov):.1f} deg, {len(X)} tie points, "
          f"{len(B)} balls; camera spacing {spacing:.3g}, spread {spread:.3g}")
    g = gap(C)
    print(f"cameras inside the volume: {(g <= 0).sum()}/{len(C)}; depth inside, in spacings: "
          f"min {-g.max() / spacing:.2f}, median {np.median(-g) / spacing:.2f}")

    args = (np.cos(np.radians(a.angle)), a.min_obs, np.cos(fov), w_far, a.min_pts, O)
    ref = np.array([score(C[i], A[i : i + 1], X, U, *args)[0] for i in range(len(C))])
    ref = ref[~np.isnan(ref)]
    print(f"\nreference, the cameras' own views: {len(ref)} scored, mean support {ref.mean():.3f}, "
          f"10th percentile {np.quantile(ref, 0.1):.3f}, below {a.bad:g}: {(ref < a.bad).mean():.1%}")

    rng = np.random.default_rng(a.seed)
    pad = a.outside * spacing
    lo, hi = (B - R[:, None]).min(0) - pad, (B + R[:, None]).max(0) + pad
    P = np.empty((0, 3))
    while len(P) < a.views:
        S = rng.uniform(lo, hi, (20000, 3))
        P = np.vstack([P, S[gap(S) <= pad]])
    P = P[: a.views]
    D = fibonacci(a.dirs)
    depth = -gap(P) / spacing
    vc = (B * R[:, None] ** 3).sum(0) / (R ** 3).sum()
    out = P - vc
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    rows = []
    for i, p in enumerate(P):
        s = score(p, D, X, U, *args)
        ang = np.degrees(np.arccos(np.clip(D @ out[i], -1, 1)))
        close = np.linalg.norm(C - p, axis=1) <= a.near * spacing
        ax = np.degrees(np.arccos(np.clip((D @ A[close].T).max(1), -1, 1))) if close.any() \
            else np.full(len(D), np.nan)
        rows.append(np.stack([np.full(len(D), depth[i]), ang, s, ax], 1))
    T = np.vstack(rows)
    T = T[~np.isnan(T[:, 2])]

    dbins = [-a.outside, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, np.inf]
    abins = [(0, 60, "outward"), (60, 120, "sideways"), (120, 180.1, "inward")]
    print(f"\nviews in and near the volume ({len(T)} scored of {len(P) * len(D)}): "
          f"mean support / share below {a.bad:g}")
    print(f"{'depth (spacings)':18}" + "".join(f"{n:>20}" for _, _, n in abins) + f"{'views':>8}")
    for d0, d1 in zip(dbins[:-1], dbins[1:]):
        sel = (T[:, 0] >= d0) & (T[:, 0] < d1)
        line = f"{f'{d0:g} - {d1:g}':18}"
        for a0, a1, _ in abins:
            t = T[sel & (T[:, 1] >= a0) & (T[:, 1] < a1), 2]
            line += f"{(f'{t.mean():.3f} / {(t < a.bad).mean():5.1%}' if len(t) else '-'):>20}"
        print(line + f"{sel.sum():8d}")

    xbins = [0, 15, 30, 45, 60, 90, 180.1]
    print(f"\nby angle to the nearest axis of a photo within {a.near:g} spacings "
          f"(no such photo: {np.isnan(T[:, 3]).mean():.1%} of views)")
    print(f"{'depth (spacings)':18}" + "".join(f"{f'{x0}-{x1:.0f} deg':>17}" for x0, x1 in
                                            zip(xbins[:-1], xbins[1:])))
    for d0, d1 in ((-a.outside, 0), (0, 0.5), (0.5, 2), (2, np.inf)):
        sel = (T[:, 0] >= d0) & (T[:, 0] < d1)
        line = f"{f'{d0:g} - {d1:g}':18}"
        for x0, x1 in zip(xbins[:-1], xbins[1:]):
            t = T[sel & (T[:, 3] >= x0) & (T[:, 3] < x1), 2]
            line += f"{(f'{t.mean():.2f} / {(t < a.bad).mean():4.0%}' if len(t) else '-'):>17}"
        print(line)


if __name__ == "__main__":
    main()
