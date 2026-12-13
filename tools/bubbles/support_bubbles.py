#!/usr/bin/env python3
"""Build viewing-volume bubbles from measured view support, not the camera hull.

    python tools/bubbles/support_bubbles.py SPARSE_DIR BUBBLES_PLY OUT.ply

Viewpoints are sampled in and around BUBBLES_PLY's volume and scored as in
view_support.py. One is good when at least --good-share of its scored
directions reach --bad support (or stay under --blemish). Each good viewpoint
offers a ball reaching to the nearest bad one; a greedy cover of the good
viewpoints by at most 64 such balls, each opening onto one before it
(--opening), covering each viewpoint --cover times, none under --min-radius
and bigger ones preferred (--favor-big), then joined at each level the
cameras stand on (--bridges), is written to OUT.ply
in the dataset's frame, with BUBBLES_PLY's up.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
import view_support  # noqa: E402
from view_support import blemish, fibonacci, load, read_bubbles, score  # noqa: E402


def bridge_levels(NB, NR, C, P, good, up, spacing, a):
    """At each level the cameras stand on, join the pieces of the volume that hold
    cameras to the main one: balls along the cheapest route through the rated
    viewpoints near that height, bad ones costing --bad-cost times as much."""
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    plan = lambda X: np.stack([X @ e1, X @ e2], 1)
    ch = C @ up
    order = np.argsort(ch)
    cuts = np.flatnonzero(np.diff(ch[order]) > 3 * spacing) + 1
    rb = max(a.min_radius, 1.0) * spacing
    added = 0
    for grp in np.split(order, cuts):
        if len(grp) < 0.1 * len(C) or added >= a.bridges:
            continue
        h = float(np.median(ch[grp]))

        def pieces(NB, NR):
            r2 = NR ** 2 - (NB @ up - h) ** 2
            m = np.flatnonzero(r2 > 0)
            c, r = plan(NB[m]), np.sqrt(r2[m])
            lab = connected_components(np.linalg.norm(c[:, None] - c[None], axis=2)
                                       < r[:, None] + r[None])[1]
            where = lambda Q: np.where((np.linalg.norm(Q[:, None] - c[None], axis=2) < r[None]).any(1),
                                       lab[np.argmin(np.linalg.norm(Q[:, None] - c[None], axis=2)
                                                     - r[None], 1)], -1)
            return where

        where = pieces(NB, NR)
        cam = where(plan(C[grp]))
        held = np.bincount(cam[cam >= 0]) if (cam >= 0).any() else np.zeros(1)
        if (held > 0).sum() <= 1:
            continue
        main = int(held.argmax())
        # Viewpoints near this height, flattened onto it, as a graph.
        near = np.abs(P @ up - h) <= max(rb, 2 * spacing)
        Q, ok = plan(P[near]), good[near]
        link = 3 * spacing
        while True:
            Dq = np.linalg.norm(Q[:, None] - Q[None], axis=2)
            if connected_components(Dq < link)[0] == 1 or link > 50 * spacing:
                break
            link *= 1.5
        cost = np.where(Dq < link, Dq * (1 + (a.bad_cost - 1) * 0.5 * (~ok[:, None] + ~ok[None])),
                        0)
        dist, prev, _ = dijkstra(cost, directed=False, indices=np.flatnonzero(where(Q) == main),
                              min_only=True, return_predecessors=True)
        for k in np.flatnonzero(held > 0):
            if k == main or added >= a.bridges:
                continue
            ends = np.flatnonzero(where(Q) == k)
            if not len(ends) or not np.isfinite(dist[ends]).any():
                continue
            i, path = ends[np.argmin(dist[ends])], []
            while i >= 0:
                path.append(Q[i])
                i = prev[i]
            # Balls along the stretches outside the volume, rb apart.
            pts = [path[0]]
            for p0, p1 in zip(path[:-1], path[1:]):
                n = int(np.ceil(np.linalg.norm(p1 - p0) / rb))
                pts += [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n + 1)[1:]]
            pts = np.array(pts)
            out = where(pts) < 0
            for q in pts[out]:
                if added >= a.bridges:
                    break
                NB = np.vstack([NB, q[0] * e1 + q[1] * e2 + h * up])
                NR = np.append(NR, rb)
                added += 1
            where = pieces(NB, NR)
        print(f"level at {h:.2f} ({len(grp)} cameras): {(held > 0).sum()} pieces with cameras; "
              f"{added} bridge balls so far")
    return NB, NR


def rate_viewpoints(a, B, R, gap, rng):
    """Viewpoints sampled in and near the volume, and the photos' own, each good or not."""
    C, A, fov, X, U, O, K, vox = load(a.sparse, a.points, a.seed, True, a.points_ply, a.occlusion)
    c0 = C.mean(0)
    spread = np.median(np.linalg.norm(C - c0, axis=1))
    spacing = np.median(np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1])
    w_far = a.far * spread + np.linalg.norm(C - c0, axis=1).max()
    args = (np.cos(np.radians(a.angle)), a.min_obs, np.cos(fov), w_far, a.min_pts, O)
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
        if a.blemish is not None:
            s = blemish(p, D, X, U, *args, K, vox)
            s = s[~np.isnan(s)]
            good[i] = len(s) > 0 and (s <= a.blemish).mean() >= a.good_share
        else:
            s = score(p, D, X, U, *args)
            s = s[~np.isnan(s)]
            good[i] = len(s) > 0 and (s >= a.bad).mean() >= a.good_share
    return C, P, good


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
    ap.add_argument("--blemish", type=float, help="rate views by blemish (view_support.py)")
    ap.add_argument("--surround", type=float, nargs=2, metavar=("GAP", "WIDEST"),
                    help="also supported when surrounded (view_support.py)")
    ap.add_argument("--good-share", type=float, default=0.8)
    ap.add_argument("--views", type=int, default=4000)
    ap.add_argument("--dirs", type=int, default=64)
    ap.add_argument("--points", type=int, default=20000)
    ap.add_argument("--min-pts", type=int, default=30)
    ap.add_argument("--outside", type=float, default=1.0, help="spacings sampled past the edge")
    ap.add_argument("--balls", type=int, default=64)
    ap.add_argument("--min-radius", type=float, default=0.0, help="smallest ball, in spacings")
    ap.add_argument("--favor-big", type=float, default=0.0,
                    help="a ball's gain is weighted by its radius to this power")
    ap.add_argument("--bridges", type=int, default=0,
                    help="at most this many balls joining the pieces at each camera level")
    ap.add_argument("--bad-cost", type=float, default=10.0, help="a bridge's cost through bad views")
    ap.add_argument("--cover", type=int, default=1,
                    help="a good viewpoint is covered once inside this many balls")
    ap.add_argument("--opening", type=float, default=1.0,
                    help="spacings across the opening between joined balls")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache", help="an .npz of the rated viewpoints, written once and reused")
    a = ap.parse_args()
    view_support.SURROUND = a.surround

    B, R = read_bubbles(a.bubbles)
    head = open(a.bubbles).read().split("end_header\n", 1)[0]
    up = [l for l in head.splitlines() if l.startswith("comment spirula_up")]
    gap = lambda P, B, R: (np.linalg.norm(P[:, None] - B[None], axis=2) - R[None]).min(1)
    rng = np.random.default_rng(a.seed)
    if a.cache and Path(a.cache).exists():
        z = np.load(a.cache)
        C, P, good = z["C"], z["P"], z["good"]
    else:
        C, P, good = rate_viewpoints(a, B, R, gap, rng)
        if a.cache:
            np.savez(a.cache, C=C, P=P, good=good)
    spacing = np.median(np.sort(np.linalg.norm(C[:, None] - C[None], axis=2), 1)[:, 1])
    pad = a.outside * spacing
    lo, hi = (B - R[:, None]).min(0) - pad, (B + R[:, None]).max(0) + pad
    G, Bd = P[good], P[~good]
    print(f"{len(C)} cameras, spacing {spacing:.3g}; {good.sum()}/{len(P)} viewpoints good "
          f"({good[: a.views].mean():.1%} of the sampled ones, {good[a.views:].mean():.1%} "
          "of the photos' positions)")

    # Each good viewpoint's ball reaches to the nearest bad one.
    r = np.linalg.norm(G[:, None] - Bd[None], axis=2).min(1) if len(Bd) else np.full(len(G), 1e9)
    r = np.minimum(r, pad - gap(G, B, R))  # nor past where viewpoints were sampled
    small = r < a.min_radius * spacing  # too small to offer: their viewpoints still count
    hit = np.linalg.norm(G[:, None] - G[None], axis=2) <= r[None]  # sample i in ball j
    # Each ball after the first must open onto one already picked, at least
    # --opening spacings across, so the volume is one piece to move through.
    dG = np.linalg.norm(G[:, None] - G[None], axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        along = (dG ** 2 + r[None] ** 2 - r[:, None] ** 2) / (2 * dG)  # [i, j]: from j's centre
        lens = np.sqrt(np.maximum(r[None] ** 2 - along ** 2, 0))
    lens = np.where(dG <= np.abs(r[:, None] - r[None]), np.minimum(r[:, None], r[None]), lens)
    lens = np.where(dG < r[:, None] + r[None], lens, 0)
    joins = np.zeros(len(G), bool)
    count, pick = np.zeros(len(G), int), []
    for _ in range(a.balls):
        gain = (hit & (count < a.cover)[:, None]).sum(0) * r ** a.favor_big
        gain[small] = 0
        if pick:
            gain = np.where(joins, gain, -1)
        j = int(gain.argmax())
        if gain[j] <= 0:
            break
        pick.append(j)
        count += hit[:, j]
        joins |= lens[j] >= a.opening * spacing
    NB, NR = G[pick], r[pick]
    print(f"{len(NB)} balls cover {(count >= 1).mean():.1%} of the good viewpoints, "
          f"{(count >= a.cover).mean():.1%} {a.cover} times")

    if up and a.bridges > 0:
        upv = np.array([float(t) for t in up[0].split()[2:5]])
        NB, NR = bridge_levels(NB, NR, C, P, good, upv / np.linalg.norm(upv), spacing, a)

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
