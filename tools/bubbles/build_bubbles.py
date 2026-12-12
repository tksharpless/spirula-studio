#!/usr/bin/env python3
"""Build the viewing-volume bubbles from a COLMAP model, as the trainer does
for the dataset's bubbles.ply (src/data/ViewingVolume.h, build_viewing_volume):
change one, change both. Optionally classify a trained splat .ply against them.

    python tools/bubbles/build_bubbles.py SPARSE_DIR OUT.ply
    python tools/bubbles/build_bubbles.py SPARSE_DIR OUT.ply --classify RUN.ply

The volume is the camera hull scaled about the cameras' centroid, grown by a
margin from the SfM points' depth, covered greedily by at most 64 balls. It
also prints the Bubble's radius (the same centres at 4x the cameras' mean
distance to the nearest one), a diagnostic the trainer does not file. Output
is in the dataset's frame, as the trainer saves it.
Classes (see docs/notes/cube-skybox.md): blur, the splat's angular size from
the centroid, over parallax, the angle the balls span seen from the splat;
grey near, green detail, yellow borderline, red background candidate.
Needs numpy.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_images, read_points3D  # noqa: E402


def camera_centres(sparse):
    imgs = read_images(Path(sparse) / "images.bin", with_points=False)
    return np.array([-qvec2rotmat(i["qvec"]).T @ i["tvec"] for i in imgs.values()])


def build(C, X, scale=1.25, margin_frac=0.1, depth_q=0.6, K=64, seed=9001):
    c0 = C.mean(0)
    near = np.sqrt(((X[:, None] - C[None]) ** 2).sum(2).min(1))
    margin = margin_frac * np.quantile(near, depth_q)
    k = np.arange(256) + 0.5
    z = 1 - 2 * k / 256
    r = np.sqrt(np.maximum(0, 1 - z * z))
    a = 2.39996323 * np.arange(256)
    dirs = np.stack([r * np.cos(a), r * np.sin(a), z], 1)
    h, hc = (C @ dirs.T).max(0), c0 @ dirs.T
    support = hc + scale * (h - hc)
    sdist = lambda p: (p @ dirs.T - support).max(1)

    g = np.random.default_rng(seed)
    cand = [C]
    for m in (2, 3, 4):
        w = g.dirichlet(np.ones(m), 1024)
        cand.append(np.einsum("nk,nkd->nd", w, C[g.integers(0, len(C), (1024, m))]))
    cand = np.vstack(cand)
    crad = margin - sdist(cand)

    ext = scale * np.ptp(C, 0) + margin
    S = g.uniform(C.min(0) - ext, C.max(0) + ext, (400000, 3))
    S = S[sdist(S) <= margin][:8000]
    hit = (np.linalg.norm(S[:, None] - cand[None], axis=2) <= crad[None]) & (crad[None] > 0)
    covered, pick = np.zeros(len(S), bool), []
    for _ in range(K):
        gain = (hit & ~covered[:, None]).sum(0)
        j = int(gain.argmax())
        if gain[j] <= 0:
            break
        pick.append(j)
        covered |= hit[:, j]
    B, R = cand[pick], crad[pick]
    bubble = 4 * np.linalg.norm(C[:, None] - B[None], axis=2).min(1).mean()
    print(f"{len(B)} balls cover {covered.mean():.1%} of the volume; margin {margin:.3g}; "
          f"Bubble radius {bubble:.3g}")
    return c0, B, R, bubble


def write_bubbles(path, B, R):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\ncomment spirula viewing-volume bubbles\n"
                f"element vertex {len(B)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property float radius\nend_header\n")
        for b, r in zip(B, R):
            f.write(f"{b[0]:.6g} {b[1]:.6g} {b[2]:.6g} {r:.6g}\n")


def classify(ply, c0, B, R, lo=0.05, hi=0.2, near_deg=60.0):
    raw = open(ply, "rb").read()
    h = raw.index(b"end_header\n") + 11
    props = [l.split()[-1].decode() for l in raw[:h].split(b"\n") if l.startswith(b"property")]
    a = np.frombuffer(raw[h:], "<f4").reshape(-1, len(props)).copy()
    P = {k: i for i, k in enumerate(props)}
    xyz = a[:, [P["x"], P["y"], P["z"]]].astype(np.float64)
    smax = np.exp(a[:, [P["scale_0"], P["scale_1"], P["scale_2"]]]).max(1)
    blur = 2.35 * smax / np.maximum(np.linalg.norm(xyz - c0, axis=1), 1e-6)
    par = np.empty(len(xyz))
    for i in range(0, len(xyz), 100000):
        x = xyz[i:i + 100000]
        u = c0 - x
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        v = B[None] - x[:, None]
        d = np.maximum(np.linalg.norm(v, axis=2), 1e-9)
        ang = np.arccos(np.clip(np.einsum("nkd,nd->nk", v, u) / d, -1, 1)) + np.arcsin(np.minimum(R / d, 1))
        p = np.minimum(2 * ang.max(1), np.pi)
        p[(d < R).any(1)] = np.pi
        par[i:i + 100000] = p
    q = blur / par
    cls = np.where(par >= np.radians(near_deg), 0, np.where(q < lo, 1, np.where(q < hi, 2, 3)))
    names = ["near", "detail", "borderline", "background candidate"]
    for c, n in enumerate(names):
        print(f"{n:22}{(cls == c).sum():10d}")
    pal = np.array([[.55, .55, .55], [.1, .8, .1], [.95, .85, .1], [.95, .1, .1]])
    for j in range(3):
        a[:, P[f"f_dc_{j}"]] = (pal[cls, j] - 0.5) / 0.28209
    for k in props:
        if k.startswith("f_rest_"):
            a[:, P[k]] = 0
    out = str(Path(ply).with_suffix("")) + "_classes.ply"
    open(out, "wb").write(raw[:h] + a.astype("<f4").tobytes())
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse", help="COLMAP model folder (images.bin, points3D.bin)")
    ap.add_argument("out", help="bubbles .ply to write")
    ap.add_argument("--classify", metavar="SPLAT_PLY", help="also write SPLAT_PLY's classes")
    ap.add_argument("--scale", type=float, default=1.25, help="hull scale (--bg-sweet-scale)")
    ap.add_argument("--margin", type=float, default=0.1, help="margin share (--bg-sweet-margin)")
    args = ap.parse_args()
    C = camera_centres(args.sparse)
    X = read_points3D(Path(args.sparse) / "points3D.bin")["xyz"]
    if len(X) > 20000:
        X = X[:: len(X) // 20000]
    c0, B, R, bubble = build(C, X, args.scale, args.margin)
    write_bubbles(args.out, B, R)
    if args.classify:
        classify(args.classify, c0, B, R)


if __name__ == "__main__":
    main()
