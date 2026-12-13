#!/usr/bin/env python3
"""Build viewing-volume bubbles from measured view support, not the camera hull.

    python tools/bubbles/support_bubbles.py SPARSE_DIR BUBBLES_PLY OUT.ply

Viewpoints are sampled in and around BUBBLES_PLY's volume and scored as in
view_support.py. One is good when at least --good-share of its scored
directions reach --bad support. Each good viewpoint offers a ball reaching to
the nearest bad one; a greedy cover of the good viewpoints by at most 64 such
balls is written to OUT.ply in the dataset's frame, with BUBBLES_PLY's up.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from view_support import fibonacci, load, read_bubbles, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("bubbles", help="the current volume: where to sample, and its up")
    ap.add_argument("out")
    ap.add_argument("--points-ply", help="any point set in the model's frame (view_support.py)")
    ap.add_argument("--occlusion", action="store_true", help="depth-test points (view_support.py)")
    ap.add_argument("--angle", type=float, default=15.0)
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--far", type=float, default=8.0)
    ap.add_argument("--bad", type=float, default=0.7)
    ap.add_argument("--good-share", type=float, default=0.8)
    ap.add_argument("--views", type=int, default=4000)
    ap.add_argument("--dirs", type=int, default=64)
    ap.add_argument("--points", type=int, default=20000)
    ap.add_argument("--min-pts", type=int, default=30)
    ap.add_argument("--outside", type=float, default=1.0, help="spacings sampled past the edge")
    ap.add_argument("--balls", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    C, A, fov, X, U, O = load(a.sparse, a.points, a.seed, True, a.points_ply, a.occlusion)
    B, R = read_bubbles(a.bubbles)
    head = open(a.bubbles).read().split("end_header\n", 1)[0]
    up = [l for l in head.splitlines() if l.startswith("comment spirula_up")]
    gap = lambda P, B, R: (np.linalg.norm(P[:, None] - B[None], axis=2) - R[None]).min(1)
    c0 = C.mean(0)
    spread = np.median(np.linalg.norm(C - c0, axis=1))
    spacing = np.median(np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1])
    w_far = a.far * spread + np.linalg.norm(C - c0, axis=1).max()
    args = (np.cos(np.radians(a.angle)), a.min_obs, np.cos(fov), w_far, a.min_pts, O)

    rng = np.random.default_rng(a.seed)
    pad = a.outside * spacing
    lo, hi = (B - R[:, None]).min(0) - pad, (B + R[:, None]).max(0) + pad
    P = np.empty((0, 3))
    while len(P) < a.views:
        S = rng.uniform(lo, hi, (20000, 3))
        P = np.vstack([P, S[gap(S, B, R) <= pad]])
    P = np.vstack([P[: a.views], C])  # the photos' own positions are candidates too
    D = fibonacci(a.dirs)
    good = np.zeros(len(P), bool)
    for i, p in enumerate(P):
        s = score(p, D, X, U, *args)
        s = s[~np.isnan(s)]
        good[i] = len(s) > 0 and (s >= a.bad).mean() >= a.good_share
    G, Bd = P[good], P[~good]
    print(f"{len(C)} cameras, spacing {spacing:.3g}; {good.sum()}/{len(P)} viewpoints good "
          f"({good[: a.views].mean():.1%} of the sampled ones, {good[a.views:].mean():.1%} "
          "of the photos' positions)")

    # Each good viewpoint's ball reaches to the nearest bad one.
    r = np.linalg.norm(G[:, None] - Bd[None], axis=2).min(1) if len(Bd) else np.full(len(G), 1e9)
    hit = np.linalg.norm(G[:, None] - G[None], axis=2) <= r[None]  # sample i in ball j
    covered, pick = np.zeros(len(G), bool), []
    for _ in range(a.balls):
        gain = (hit & ~covered[:, None]).sum(0)
        j = int(gain.argmax())
        if gain[j] <= 0:
            break
        pick.append(j)
        covered |= hit[:, j]
    NB, NR = G[pick], r[pick]
    print(f"{len(NB)} balls cover {covered.mean():.1%} of the good viewpoints")

    # Volumes, by sampling, and where the cameras sit.
    S = rng.uniform(lo, hi, (400000, 3))
    box = np.prod(hi - lo)
    v_old = (gap(S, B, R) <= 0).mean() * box
    v_new = (gap(S, NB, NR) <= 0).mean() * box
    g_new = gap(C, NB, NR)
    print(f"volume: old {v_old:.4g}, new {v_new:.4g} ({v_new / v_old:.0%} of old); "
          f"cameras inside the new: {(g_new <= 0).sum()}/{len(C)}")

    with open(a.out, "w") as f:
        f.write("ply\nformat ascii 1.0\ncomment spirula viewing-volume bubbles, dataset frame\n")
        f.write("comment built from view support (tools/bubbles/support_bubbles.py)\n")
        for l in up:
            f.write(l + "\n")
        f.write(f"element vertex {len(NB)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property float radius\nend_header\n")
        for b, rr in zip(NB, NR):
            f.write(f"{b[0]:.7g} {b[1]:.7g} {b[2]:.7g} {rr:.7g}\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
