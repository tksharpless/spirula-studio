#!/usr/bin/env python3
"""Extend the sky in a background prior, so the background behind near
foreground (trees, roofs) is sky rather than the foreground itself.

    python tools/background/extend_sky.py PRIOR.png SPARSE_DIR OUT.png [--preview P.png]

A prior stacked from the training photos has the nearby foreground baked in
as a dark band around the sky. Wherever splats at a foreground edge turn
partly transparent, that band shows through as dark fog and halos. On
test8dec, extending the sky over it gave cleaner distant detail than the
plain prior.

The sky is the largest bright, bluish, smooth region. Pixels within --band
degrees outside it take the colour of the nearest sky, fully at the inner
edge and fading to none at the outer, but only where they are darker than
that sky and only in front of near content: SfM points along the direction
nearer than --near camera spreads from the cameras' centroid get sky behind
them, points past --far keep the prior (distant houses), and between the two
it blends. The prior's layout is the background's (+Z at the centre, +X a
quarter turn right, +Y up; docs/notes/cube-skybox.md), in the model's axes.
--preview writes an upright before/after, the sky marked red in the before.
Needs numpy, scipy, Pillow.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_images, read_points3D  # noqa: E402


def directions(H, W):
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
    LO, LA = np.meshgrid(lon, lat)
    return np.stack([np.cos(LA) * np.sin(LO), np.sin(LA), np.cos(LA) * np.cos(LO)], -1)


def find_sky(a, elev, min_lum, min_blue, max_rough):
    r, b = a[..., 0], a[..., 2]
    lum = 0.3 * r + 0.59 * a[..., 1] + 0.11 * b
    m = ndimage.uniform_filter(lum, 7)
    rough = np.sqrt(np.maximum(ndimage.uniform_filter(lum * lum, 7) - m * m, 0))
    sky = (b - r > min_blue) & (lum > min_lum) & (rough < max_rough) & (elev > -3)
    lab, n = ndimage.label(sky)
    if n == 0:
        sys.exit("no sky found; try a lower --sky-lum or --sky-blue")
    sky = lab == 1 + int(np.argmax(ndimage.sum(sky, lab, range(1, n + 1))))
    return ndimage.binary_opening(sky, iterations=2) & sky, lum


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("prior", help="equirectangular prior (PNG or JPEG)")
    ap.add_argument("sparse", help="COLMAP model folder (images.bin, points3D.bin)")
    ap.add_argument("out", help="extended prior to write")
    ap.add_argument("--preview", help="upright before/after image to write")
    ap.add_argument("--band", type=float, nargs=2, default=(5, 12), metavar=("FULL", "EDGE"),
                    help="degrees outside the sky: replaced fully to FULL, fading out by EDGE")
    ap.add_argument("--near", type=float, default=4, help="camera spreads: nearer gets sky (default 4)")
    ap.add_argument("--far", type=float, default=8, help="camera spreads: farther keeps the prior (default 8)")
    ap.add_argument("--up", type=float, nargs=3, help="up direction (default: from the cameras)")
    ap.add_argument("--sky-lum", type=float, default=0.55, help="sky's least luminance, 0-1")
    ap.add_argument("--sky-blue", type=float, default=0.02, help="sky's least blue minus red, 0-1")
    ap.add_argument("--sky-rough", type=float, default=0.015, help="sky's most local luminance spread")
    args = ap.parse_args()

    imgs = read_images(Path(args.sparse) / "images.bin", with_points=False).values()
    R = [qvec2rotmat(i["qvec"]) for i in imgs]
    C = np.array([-r.T @ i["tvec"] for r, i in zip(R, imgs)])
    c0 = C.mean(0)
    spread = np.median(np.linalg.norm(C - c0, axis=1))
    up = np.array(args.up) if args.up else -np.mean([r[1] for r in R], 0)
    up /= np.linalg.norm(up)
    X = read_points3D(Path(args.sparse) / "points3D.bin")["xyz"] - c0
    XR = np.maximum(np.linalg.norm(X, axis=1), 1e-9)
    points = cKDTree(X / XR[:, None])

    a = np.asarray(Image.open(args.prior).convert("RGB")).astype(np.float32) / 255
    H, W = a.shape[:2]
    D = directions(H, W)
    sky, lum = find_sky(a, np.degrees(np.arcsin(np.clip(D @ up, -1, 1))),
                        args.sky_lum, args.sky_blue, args.sky_rough)

    # The nearest sky's colour and angle, from up to 200k sky directions.
    si = np.flatnonzero(sky.ravel())
    si = si[:: max(1, len(si) // 200000)]
    dist, idx = cKDTree(D.reshape(-1, 3)[si]).query(D.reshape(-1, 3), k=16)
    ang = 2 * np.arcsin(np.clip(dist[:, 0] / 2, 0, 1)).reshape(H, W)
    col = a.reshape(-1, 3)[si][idx].mean(1).reshape(H, W, 3)
    full, edge = np.radians(args.band)
    w = np.clip((edge - ang) / max(edge - full, 1e-6), 0, 1)
    w = w * w * (3 - 2 * w) * np.clip((col.mean(-1) - lum) / 0.15, 0, 1)
    w = np.where(sky, 0, w)

    # Depth gate: the 20th-percentile distance of the SfM points within 1.5 degrees.
    cand = np.flatnonzero(w.ravel() > 0.01)
    pd, pi = points.query(D.reshape(-1, 3)[cand], k=24, distance_upper_bound=2 * np.sin(np.radians(0.75)))
    dep = np.where(np.isfinite(pd), XR[np.minimum(pi, len(XR) - 1)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d20 = np.nanquantile(dep, 0.2, axis=1)
    near, far = args.near * spread, max(args.far, args.near + 1e-3) * spread
    wf = w.ravel()
    wf[cand] *= np.where(np.isnan(d20), 1.0, np.clip((far - d20) / (far - near), 0, 1))
    w = np.where(sky, 0, ndimage.gaussian_filter(wf.reshape(H, W), H / 256))

    res = a * (1 - w[..., None]) + col * w[..., None]
    Image.fromarray((np.clip(res, 0, 1) * 255 + 0.5).astype(np.uint8)).save(args.out)
    print(f"sky {sky.mean():.1%} of the image; changed {(w > 0.01).mean():.1%}, fully {(w > 0.99).mean():.1%}; "
          f"near {near:.3g}, far {far:.3g} (camera spread {spread:.3g})")

    if args.preview:
        e0 = np.cross([0, 1.0, 0], up)
        if np.linalg.norm(e0) < 1e-6:
            e0 = np.array([1.0, 0, 0])
        e0 /= np.linalg.norm(e0)
        e2 = np.cross(up, e0)
        V = directions(512, 1024) @ np.stack([e0, up, e2])
        u = ((np.arctan2(V[..., 0], V[..., 2]) / (2 * np.pi) + 0.5) * W).astype(int) % W
        v = np.clip(((0.5 - np.arcsin(np.clip(V[..., 1], -1, 1)) / np.pi) * H).astype(int), 0, H - 1)
        marked = np.where(sky[..., None], np.array([1.0, 0.2, 0.2]), a)
        Image.fromarray((np.vstack([marked[v, u], res[v, u]]) * 255).astype(np.uint8)).save(args.preview)


if __name__ == "__main__":
    main()
