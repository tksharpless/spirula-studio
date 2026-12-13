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
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_cameras, read_images, read_points3D  # noqa: E402


def read_bubbles(path):
    lines = open(path).read().split("end_header\n", 1)[1].split()
    a = np.array(lines, float).reshape(-1, 4)
    return a[:, :3], a[:, 3]


def read_grid(path):
    """A grid volume (grid_bubble.py): its gap function (signed distance,
    trilinear), its bounds, its centre and a description."""
    z = np.load(path)
    sdf, lo, E, cell = z["sdf"], z["origin"], z["axes"], float(z["cell"])
    shape = np.array(sdf.shape)

    def gap(P):
        g = (P @ E.T - lo) / cell - 0.5
        i0 = np.clip(np.floor(g).astype(int), 0, shape - 2)
        f = np.clip(g - i0, 0, 1)
        out = np.zeros(len(P))
        for corner in np.ndindex(2, 2, 2):
            w = np.prod(np.where(corner, f, 1 - f), 1)
            out += w * sdf[tuple((i0 + corner).T)]
        beyond = np.linalg.norm(np.maximum(g - (shape - 1), 0) + np.maximum(-g, 0), axis=1)
        return out + beyond * cell

    ins = np.argwhere(sdf < 0)
    X = (lo + (ins + 0.5) * cell) @ E
    corners = (lo + np.array(list(np.ndindex(2, 2, 2))) * shape * cell) @ E
    return gap, (corners.min(0), corners.max(0)), X.mean(0), f"a grid of {sdf.shape}"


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


def read_ply_points(path, colors=False):
    """x, y, z of a .ply's vertices (ascii or binary, a mesh's faces ignored),
    and with colors, their red, green, blue (None if it has none)."""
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
        X = a[:, [names.index(k) for k in "xyz"]]
        has = all(k in names for k in ("red", "green", "blue"))
        rgb = a[:, [names.index(k) for k in ("red", "green", "blue")]] if has else None
        return (X, rgb) if colors else X
    end = "<" if fmt == "binary_little_endian" else ">"
    dt = np.dtype([(k, end + t) for k, t in props])
    a = np.frombuffer(raw, dt, count=n, offset=h)
    X = np.stack([a[k].astype(np.float64) for k in "xyz"], 1)
    has = all(k in names for k in ("red", "green", "blue"))
    rgb = np.stack([a[k].astype(np.float64) for k in ("red", "green", "blue")], 1) if has else None
    return (X, rgb) if colors else X


def voxel_thin(X, n, rng, groups=False):
    """About n points, one per occupied voxel, so the surface is sampled evenly.
    With groups, also each point's voxel (an index into the result) and the size."""
    if len(X) <= n:
        return (X, np.arange(len(X)), None) if groups else X
    lo, hi = np.log(1e-6), np.log(np.ptp(X, 0).max())
    for _ in range(30):
        size = np.exp(0.5 * (lo + hi))
        key = np.floor(X / size).astype(np.int64)
        m = len(np.unique(key, axis=0))
        if abs(m - n) < 0.05 * n:
            break
        lo, hi = (lo, np.log(size)) if m < n else (np.log(size), hi)
    order = rng.permutation(len(X))
    _, first, inv = np.unique(key[order], axis=0, return_index=True, return_inverse=True)
    if not groups:
        return X[order[first]]
    g = np.empty(len(X), np.int64)
    g[order] = inv.ravel()
    return X[order[first]], g, size


def contrast(X, rgb, thin, g, k=16):
    """How much each thinned point's patch varies in lightness: the spread of the
    points in its voxel, or of its k nearest where a voxel holds few."""
    L = rgb @ np.array([0.299, 0.587, 0.114]) / 255
    n = np.bincount(g, minlength=len(thin))
    m1 = np.bincount(g, L, len(thin)) / np.maximum(n, 1)
    m2 = np.bincount(g, L * L, len(thin)) / np.maximum(n, 1)
    K = np.sqrt(np.maximum(m2 - m1 * m1, 0))
    few = n < 8
    if few.any():
        _, nb = cKDTree(X).query(thin[few], min(k, len(X)))
        K[few] = L[nb].std(1)
    return K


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
        allX, rgb = read_ply_points(points_ply, colors=True)
    else:
        pts = read_points3D(sparse / "points3D.bin")
        keep = np.flatnonzero(pts["track_len"] >= 2)
        allX, rgb = pts["xyz"][keep], pts["rgb"][keep].astype(float)
    X, grp, vox = voxel_thin(allX, max_points, g, groups=True)
    if vox is None:
        vox = float(np.median(cKDTree(X).query(X, 2)[0][:, 1]))
    K = contrast(allX, rgb, X, grp) if rgb is not None else None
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
    return C, A, fov, X, U, O, K, vox


def sphere_cells(v, n=128):
    """Equirectangular cells (n x n/2) of unit directions."""
    lon = (np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (2 * np.pi)
    lat = np.arccos(np.clip(v[:, 2], -1, 1)) / np.pi
    return (lat * (n // 2)).astype(np.int64).clip(0, n // 2 - 1) * n + \
        (lon * n).astype(np.int64).clip(0, n - 1)


# (largest gap, widest angle) in degrees, or None: see supported().
SURROUND = None


def supported(U, v, cos_obs, min_obs):
    """Whether each point is supported along its ray v: min_obs observers within
    the angle, or with SURROUND, observers around v on every side (no gap
    wider than its first value between them, none farther than its second)."""
    c = np.einsum("nkd,nd->nk", U, v.astype(np.float32))
    ok = (c >= cos_obs).sum(1) >= min_obs
    if SURROUND is None or ok.all():
        return ok
    gap, widest = SURROUND
    m = np.flatnonzero(~ok)
    vm, Um, cm = v[m], U[m], c[m]
    ref = np.where(np.abs(vm[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    e1 = np.cross(vm, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(vm, e1)
    az = np.arctan2(np.einsum("nkd,nd->nk", Um, e2), np.einsum("nkd,nd->nk", Um, e1))
    az = np.where((cm >= np.cos(np.radians(widest))) & (np.abs(Um).sum(2) > 0), az, np.nan)
    az = np.sort(az, 1)  # nan last
    n = (~np.isnan(az)).sum(1)
    first = az[:, 0]
    last = az[np.arange(len(az)), np.maximum(n - 1, 0)]
    d = np.diff(az, axis=1)
    big = np.nanmax(np.where(np.isnan(d), -np.inf, d), 1, initial=-np.inf)
    big = np.maximum(big, 2 * np.pi - (last - first))
    ok[m] = (n >= 3) & (big <= np.radians(gap))
    return ok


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
    ok = supported(U, v, cos_obs, min_obs)
    near = (d <= w_far).astype(float) * seen
    w = near / np.maximum(d, 1e-9) ** 2
    inc = (v @ dirs.T >= cos_fov).astype(float)  # points x directions
    tot = w @ inc
    sup = (w * ok) @ inc
    cnt = near @ inc
    s = np.where(tot > 0, sup / np.maximum(tot, 1e-30), np.nan)
    s[cnt < min_pts] = np.nan
    return s


def blemish(p, dirs, X, U, cos_obs, min_obs, cos_fov, w_far, min_pts, O, K, vox, tol=0.05):
    """Per direction, the share of the view that unsupported content fills,
    weighted by its contrast against the scene's median."""
    v = X - p
    d = np.linalg.norm(v, axis=1)
    v /= np.maximum(d, 1e-12)[:, None]
    seen = 1.0
    if O is not None:
        o = O - p
        od = np.linalg.norm(o, axis=1)
        zb = zbuffer(sphere_cells(o / np.maximum(od, 1e-12)[:, None]), od, (64, 128))
        seen = (d <= zb[sphere_cells(v)] * (1 + tol)).astype(float)
    ok = supported(U, v, cos_obs, min_obs)
    near = (d <= w_far).astype(float) * seen
    area = vox ** 2 / np.maximum(d, vox) ** 2  # its patch's solid angle
    w = near * area * (K / max(np.median(K), 1e-6) if K is not None else 1.0)
    inc = (v @ dirs.T >= cos_fov).astype(float)
    # Overlapping patches can add up to more than the view; it is filled at most once.
    full = np.maximum((near * area) @ inc, 2 * np.pi * (1 - cos_fov))
    b = (w * ~ok) @ inc / full
    b[near @ inc < min_pts] = np.nan
    return b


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
    ap.add_argument("--surround", type=float, nargs=2, metavar=("GAP", "WIDEST"),
                    help="also supported: observers around the ray on every side, no gap "
                    "over GAP degrees, none over WIDEST degrees off it")
    ap.add_argument("--blemish", type=float,
                    help="instead, a view is bad when unsupported content, weighted by its "
                    "contrast against the scene's median, fills more than this share of it")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    global SURROUND
    SURROUND = a.surround

    C, A, fov, X, U, O, K, vox = load(a.sparse, a.points, a.seed, not a.tracks, a.points_ply,
                              a.occlusion)
    if a.bubbles.endswith(".npz"):
        gap, (lo_v, hi_v), vc, nb = read_grid(a.bubbles)
    else:
        B, R = read_bubbles(a.bubbles)
        gap = lambda P: (np.linalg.norm(P[:, None] - B[None], axis=2) - R[None]).min(1)
        lo_v, hi_v = (B - R[:, None]).min(0), (B + R[:, None]).max(0)
        vc = (B * R[:, None] ** 3).sum(0) / (R ** 3).sum()
        nb = f"{len(B)} balls"
    c0 = C.mean(0)
    spread = np.median(np.linalg.norm(C - c0, axis=1))
    nn = np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1]
    spacing = np.median(nn)
    w_far = a.far * spread + np.linalg.norm(C - c0, axis=1).max()
    print(f"{len(C)} cameras, half FOV {np.degrees(fov):.1f} deg, {len(X)} tie points, "
          f"{nb}; camera spacing {spacing:.3g}, spread {spread:.3g}")
    g = gap(C)
    print(f"cameras inside the volume: {(g <= 0).sum()}/{len(C)}; depth inside, in spacings: "
          f"min {-g.max() / spacing:.2f}, median {np.median(-g) / spacing:.2f}")

    args = (np.cos(np.radians(a.angle)), a.min_obs, np.cos(fov), w_far, a.min_pts, O)
    if a.blemish is not None:
        if K is None:
            print("no colours: contrast taken as even")
        rate = lambda p, dirs: blemish(p, dirs, X, U, *args, K, vox)
        is_bad, what = (lambda t: t > a.blemish), f"mean blemish / share over {a.blemish:g}"
    else:
        rate = lambda p, dirs: score(p, dirs, X, U, *args)
        is_bad, what = (lambda t: t < a.bad), f"mean support / share below {a.bad:g}"
    ref = np.array([rate(C[i], A[i : i + 1])[0] for i in range(len(C))])
    ref = ref[~np.isnan(ref)]
    print(f"\nreference, the cameras' own views: {len(ref)} scored, {what}: {ref.mean():.3f} / "
          f"{is_bad(ref).mean():.1%}")

    rng = np.random.default_rng(a.seed)
    pad = a.outside * spacing
    lo, hi = lo_v - pad, hi_v + pad
    P = np.empty((0, 3))
    while len(P) < a.views:
        S = rng.uniform(lo, hi, (20000, 3))
        P = np.vstack([P, S[gap(S) <= pad]])
    P = P[: a.views]
    D = fibonacci(a.dirs)
    depth = -gap(P) / spacing
    out = P - vc
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    rows = []
    for i, p in enumerate(P):
        s = rate(p, D)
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
          f"{what}")
    print(f"{'depth (spacings)':18}" + "".join(f"{n:>20}" for _, _, n in abins) + f"{'views':>8}")
    for d0, d1 in zip(dbins[:-1], dbins[1:]):
        sel = (T[:, 0] >= d0) & (T[:, 0] < d1)
        line = f"{f'{d0:g} - {d1:g}':18}"
        for a0, a1, _ in abins:
            t = T[sel & (T[:, 1] >= a0) & (T[:, 1] < a1), 2]
            line += f"{(f'{t.mean():.3f} / {is_bad(t).mean():5.1%}' if len(t) else '-'):>20}"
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
            line += f"{(f'{t.mean():.2f} / {is_bad(t).mean():4.0%}' if len(t) else '-'):>17}"
        print(line)


if __name__ == "__main__":
    main()
