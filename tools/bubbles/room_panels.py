#!/usr/bin/env python3
"""Fit each room's floor, ceiling and wall panels, and check the walls rooms share.

    python tools/bubbles/room_panels.py ROOMS_NPZ SPARSE_DIR OUT.npz [--png PLAN.png]

ROOMS_NPZ is rooms.py's. A room's outline in plan is straightened
(--straight, a share of the floor-to-ceiling height) into sides at least
--min-side long. Each side is a wall panel from floor to ceiling, moved onto
the tie points above furniture (--band, shares of the height) from --reach
inside it to --search outside: to their densest layer, where --min-points of
them say, and turned to that layer. Then where it meets the ceiling the
room's photos (--images) should show a peak of the low-pass filtered
Laplacian along it: each half of that line moves, across and up by at most
--slide, to where up to --views photos see that ridge (creases.py), and if
the line then has the peaks on it --confirm more than the line --control
lower on the wall, the side goes through it. Neighbouring sides then meet again at their corners. Floor and ceiling are the
median heights of the room's points near the scene's floor and ceiling.
Where sides of two rooms face each other, parallel within --deg and closer
than --search, they are one wall seen from both sides: its thickness and the
angle between them are printed. OUT.npz holds one row per panel (room, kind
0 floor, 1 ceiling, 2 wall, the plane's normal out of the room and offset,
and a wall's two ends in plan). Needs numpy, scipy and matplotlib.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib import contour as mcontour
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_cameras, read_images, read_points3D  # noqa: E402
import creases  # noqa: E402
from room_planes import layers  # noqa: E402


def straighten(P, tol):
    """Douglas-Peucker on a closed polygon."""
    def dp(Q):
        if len(Q) < 3:
            return Q
        d = Q[-1] - Q[0]
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-12)
        e = np.abs((Q - Q[0]) @ n)
        k = int(np.argmax(e))
        if e[k] <= tol:
            return np.array([Q[0], Q[-1]])
        return np.vstack([dp(Q[: k + 1])[:-1], dp(Q[k:])])
    far = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    return np.vstack([dp(P[: far + 1])[:-1], dp(np.vstack([P[far:], P[:1]]))[:-1]])


def outline(mask, r):
    """The largest boundary of a plan mask, slivers under r cells wide dropped."""
    if r >= 1:
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        mask = ndimage.binary_opening(mask, x * x + y * y <= r * r)
    m = ndimage.gaussian_filter(np.pad(mask, 2).astype(float), 1.0)
    gen = mcontour.QuadContourGenerator if hasattr(mcontour, "QuadContourGenerator") else None
    if gen is None:
        import contourpy
        lines = contourpy.contour_generator(z=m.T).lines(0.5)
    else:
        lines = gen(*np.meshgrid(np.arange(m.shape[0]), np.arange(m.shape[1])), m.T, None).create_contour(0.5)
    P = max(lines, key=len)
    return P - 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rooms")
    ap.add_argument("sparse")
    ap.add_argument("out")
    ap.add_argument("--straight", type=float, default=0.05)
    ap.add_argument("--min-side", type=float, default=0.15)
    ap.add_argument("--band", type=float, nargs=2, default=[0.45, 0.95])
    ap.add_argument("--reach", type=float, default=0.15, help="search inward")
    ap.add_argument("--search", type=float, default=0.15, help="search outward")
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--deg", type=float, default=8.0)
    ap.add_argument("--top", type=float, default=0.35, help="wall tops: this far under the ceiling")
    ap.add_argument("--line-tol", type=float, default=0.01, help="off a straight run")
    ap.add_argument("--line-gap", type=float, default=0.15, help="a gap this long splits a run")
    ap.add_argument("--line-len", type=float, default=0.25, help="shortest run")
    ap.add_argument("--line-points", type=int, default=15)
    ap.add_argument("--snap", type=float, default=0.25, help="runs this far outside a side")
    ap.add_argument("--slide", type=float, default=0.06, help="wall tops: moved at most this far")
    ap.add_argument("--views", type=int, default=16, help="photos per wall top")
    ap.add_argument("--confirm", type=float, default=0.12,
                    help="share along a wall top where the photos' Laplacian peaks on it, "
                         "over the same line --control lower")
    ap.add_argument("--control", type=float, default=0.15)
    ap.add_argument("--sigma", type=float, default=1.5, help="the Laplacian's low-pass, pixels")
    ap.add_argument("--long-side", type=int, default=1600, help="photos scaled to about this")
    ap.add_argument("--images", help="the photos (default: SPARSE_DIR/../../images)")
    ap.add_argument("--png", help="draw the plan here")
    a = ap.parse_args()

    r = np.load(a.rooms)
    room, lo, E, cell = r["room"], r["origin"], r["axes"], float(r["cell"])
    floor = float(r["floor"])
    pts = read_points3D(Path(a.sparse) / "points3D.bin")
    X = pts["xyz"][pts["track_len"] >= 2] @ E.T   # seen by one photo: no position
    sp = Path(a.sparse)
    imgs = list(read_images(sp / "images.bin", with_points=False).values())
    Cz = np.array([-qvec2rotmat(i["qvec"]).T @ i["tvec"] for i in imgs]) @ E.T
    # The ceiling: the highest dense layer of points above the photos.
    spacing = float(np.median(cKDTree(X).query(X, 2)[0][:, 1]))
    tau = 3 * spacing
    L = layers(X[:, 2], tau, max(30, int(0.002 * len(X))))
    L = L[L > Cz[:, 2].max() + 2 * tau]
    ceil = float(np.median(X[np.abs(X[:, 2] - L[-1]) <= tau, 2])) if len(L) else float(r["ceiling"])
    H = ceil - floor
    print(f"floor {floor:.3f}, ceiling {ceil:.3f}")
    q = np.floor((X[:, :2] - lo[:2]) / cell).astype(int)
    ok = ((q >= 0) & (q < room.shape)).all(1)
    q = np.clip(q, 0, np.array(room.shape) - 1)
    rel = (X[:, 2] - floor) / H
    # Each point goes to the nearest room in plan, within --search.
    reach_c = max(int(round(a.search * H / cell)), 1)
    dist, (ii, jj) = ndimage.distance_transform_edt(room == 0, return_indices=True)
    near_room = np.where(dist <= reach_c, room[ii, jj], 0)
    pr = np.where(ok, near_room[q[:, 0], q[:, 1]], 0)
    hi_pts = (rel >= a.band[0]) & (rel <= a.band[1])
    photos = creases.Photos(read_cameras(sp / "cameras.bin"), imgs,
                            a.images or sp.parent.parent / "images", a.long_side, a.sigma)
    cam_room = r["cam_room"]
    lines = []   # (room, ends of the wall top found, confirmed, its scores, the control's)

    rows, sides = [], []
    for k in range(1, int(room.max()) + 1):
        mine = pr == k
        f = X[mine & (np.abs(rel) < 0.05), 2]
        c = X[mine & (np.abs(rel - 1) < 0.05), 2]
        fk = float(np.median(f)) if len(f) > 20 else floor
        ck = float(np.median(c)) if len(c) > 20 else ceil
        rows.append([k, 0, 0, 0, -1, -fk, 0, 0, 0, 0])
        rows.append([k, 1, 0, 0, 1, ck, 0, 0, 0, 0])
        P = lo[:2] + (outline(room == k, int(round(a.straight * H / cell))) + 0.5) * cell
        V = straighten(P, a.straight * H)
        ctr = P.mean(0)
        Q = X[mine & hi_pts, :2]
        # Long straight runs of the wall's points under the ceiling.
        din = ndimage.distance_transform_edt(np.pad(room == k, 1))[1:-1, 1:-1]
        dout = ndimage.distance_transform_edt(room != k)
        rim = np.where(room == k, din <= a.reach * H / cell, dout <= a.snap * H / cell)
        tops = mine & ok & rim[q[:, 0], q[:, 1]] & (X[:, 2] > ck - a.top * H) & \
            (X[:, 2] < ck - 0.01 * H)
        found = creases.runs(X[tops, :2], a.line_tol * H, a.line_gap * H, a.line_len * H,
                             a.line_points)
        who = np.flatnonzero(cam_room == k)
        for i in range(len(V)):
            p0, p1 = V[i], V[(i + 1) % len(V)]
            L = np.linalg.norm(p1 - p0)
            if L < a.min_side * H:
                continue
            d = (p1 - p0) / L
            n = np.array([d[1], -d[0]])
            area2 = np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])
            if area2 < 0:
                n = -n   # out of the room either way round
            off = p0 @ n
            # Move onto the densest layer of points above furniture near it.
            t = (Q - p0) @ d
            s = Q @ n - off
            sel = (t > 0.1 * L) & (t < 0.9 * L) & (s > -a.reach * H) & (s < a.search * H)
            moved = 0.0
            if sel.sum() >= a.min_points:
                bins = np.arange(-a.reach * H, a.search * H + cell / 2, cell / 2)
                cnt = ndimage.uniform_filter1d(np.histogram(s[sel], bins)[0].astype(float), 3)
                moved = 0.5 * (bins[np.argmax(cnt)] + bins[np.argmax(cnt) + 1])
                p0, p1, off = p0 + moved * n, p1 + moved * n, off + moved
                # Then turn it to the points of that layer.
                lay = Q[sel][np.abs(s[sel] - moved) <= cell]
                if len(lay) >= a.min_points:
                    cR = lay.mean(0)
                    dd = np.linalg.svd(lay - cR, full_matrices=False)[2][0]
                    dd = dd if dd @ d > 0 else -dd
                    if dd @ d > np.cos(np.radians(a.deg)):
                        nn = np.array([dd[1], -dd[0]])
                        nn = nn if nn @ n > 0 else -nn
                        p0 = cR + ((p0 - cR) @ dd) * dd
                        p1 = cR + ((p1 - cR) @ dd) * dd
                        n, off = nn, cR @ nn
            # A long straight run of wall-top points along it places it.
            snap = None
            for ri, (c2, d2, t0, t1, cn) in enumerate(found):
                if abs(d2 @ d) < np.cos(np.radians(a.deg)):
                    continue
                dd = d2 if d2 @ d > 0 else -d2
                nn = np.array([dd[1], -dd[0]])
                nn = nn if nn @ n > 0 else -nn
                sh = c2 @ nn - off
                lo_t, hi_t = sorted([(c2 + t0 * d2 - p0) @ d, (c2 + t1 * d2 - p0) @ d])
                over = min(hi_t, L) - max(lo_t, 0)
                if -a.reach * H < sh < a.snap * H and over > 0.3 * min(L, t1 - t0) and \
                        (snap is None or cn > snap[0]):
                    snap = (cn, ri, dd, nn, c2)
            run_id = -1
            if snap is not None:
                _, run_id, dd, nn, c2 = snap
                p0 = c2 + ((p0 - c2) @ dd) * dd
                p1 = c2 + ((p1 - c2) @ dd) * dd
                d, n, off = dd, nn, c2 @ nn
            # Where it meets the ceiling the photos show a ridge of the low-pass
            # filtered Laplacian along it: each half moves, across and up, to
            # where they see it, and stays if it beats the same line lower down.
            n3, up3 = np.r_[n, 0] @ E, E[2]
            vw = creases.views(photos, np.r_[p0, ck] @ E, np.r_[p1, ck] @ E, who, a.views)
            mid, ups, got = [], [], True
            for u0, u1 in ((0.05, 0.5), (0.5, 0.95)):
                A3 = np.r_[p0 + u0 * (p1 - p0), ck] @ E
                B3 = np.r_[p0 + u1 * (p1 - p0), ck] @ E
                sh = creases.ridge_shift(photos, A3, B3, vw, [n3, up3])
                if sh is None or np.abs(sh[0]).max() > a.slide * H:
                    got = False
                    break
                mid.append(p0 + 0.5 * (u0 + u1) * (p1 - p0) + sh[0][0] * n)
                ups.append(ck + sh[0][1])
            if got:
                m0, m1 = mid
                dd = (m1 - m0) / np.linalg.norm(m1 - m0)
                on = creases.on_line(photos, np.r_[m0, ups[0]] @ E, np.r_[m1, ups[1]] @ E, vw)
                base = creases.on_line(photos, np.r_[m0, ups[0] - a.control * H] @ E,
                                       np.r_[m1, ups[1] - a.control * H] @ E, vw)
                yes = on is not None and base is not None and on - base >= a.confirm \
                    and dd @ d > np.cos(np.radians(a.deg))
                lines.append((k, m0, m1, yes, on, ups, base))
                if yes:
                    nn = np.array([dd[1], -dd[0]])
                    nn = nn if nn @ n > 0 else -nn
                    p0 = m0 + ((p0 - m0) @ dd) * dd
                    p1 = m0 + ((p1 - m0) @ dd) * dd
                    n, off, moved = nn, m0 @ nn, np.nan
            sides.append([k, p0, p1, n, off, int(sel.sum()), moved, run_id])
        # Neighbouring sides on one run are one side.
        mine_s = [sd for sd in sides if sd[0] == k]
        sides = [sd for sd in sides if sd[0] != k]
        merged = []
        for sd in mine_s:
            if merged and sd[7] >= 0 and sd[7] == merged[-1][7]:
                merged[-1][2] = sd[2]
            else:
                merged.append(sd)
        if len(merged) > 1 and merged[0][7] >= 0 and merged[0][7] == merged[-1][7]:
            merged[0][1] = merged[-1][1]
            merged.pop()
        mine_s = merged
        sides += mine_s
        # Neighbouring sides meet again at their corners once moved.
        for i, sa in enumerate(mine_s):
            sb = mine_s[(i + 1) % len(mine_s)]
            if len(mine_s) < 3 or abs(sa[3] @ sb[3]) > np.cos(np.radians(20)):
                continue
            # The point on both lines n.x = off.
            x = np.linalg.solve(np.array([sa[3], sb[3]]), [sa[4], sb[4]])
            if max(np.linalg.norm(x - sa[2]), np.linalg.norm(x - sb[1])) < a.snap * H:
                sa[2], sb[1] = x, x
        for k_, p0, p1, n, off, *_ in mine_s:
            rows.append([k_, 2, *(np.r_[n, 0] @ E), off, *p0, *p1])
        on = [sd for sd in sides if sd[0] == k]
        print(f"room {k}: floor {fk:.3f}, ceiling {ck:.3f}, {len(on)} wall panels, "
              f"{sum(1 for sd in on if sd[7] >= 0)} on runs of {len(found)}, "
              f"{sum(1 for sd in on if np.isnan(sd[6]))} on wall-to-ceiling lines")
    for k, p0, p1, n, off, cnt, moved, _ in sides:
        print(f"  room {k} wall {np.linalg.norm(p1 - p0):.2f} long, {cnt} points, "
              f"moved {moved:+.3f}")
    for k, m0, m1, yes, on, ups, base in lines:
        print(f"  room {k} wall top {np.linalg.norm(m1 - m0) * 2:.2f} long at "
              f"{ups[0]:.3f}, {ups[1]:.3f}: peaks on it {on if on is None else round(on, 2)} "
              f"against {base if base is None else round(base, 2)} lower{', placed' if yes else ''}")

    # Walls two rooms share: sides facing each other, parallel and close.
    print("shared walls:")
    for i, (ka, a0, a1, na, oa, *_) in enumerate(sides):
        for kb, b0, b1, nb, ob, *_ in sides[i + 1:]:
            if ka == kb or na @ nb > -np.cos(np.radians(a.deg)):
                continue
            da = (a1 - a0) / np.linalg.norm(a1 - a0)
            s0, s1 = sorted([(b0 - a0) @ da, (b1 - a0) @ da])
            over = min(s1, np.linalg.norm(a1 - a0)) - max(s0, 0)
            gap = 0.5 * ((0.5 * (b0 + b1)) @ na - oa + (0.5 * (a0 + a1)) @ nb - ob)
            if over <= 0.1 * H or not (-a.reach * H < gap < a.reach * H * 2):
                continue
            ang = np.degrees(np.arccos(np.clip(-na @ nb, -1, 1)))
            print(f"  rooms {ka} and {kb}: {over:.2f} together, {gap:.3f} thick "
                  f"({gap / H:.1%} of the height), {ang:.1f} deg apart")
    np.savez_compressed(a.out, origin=lo, axes=E, panels=np.array(rows))
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14, 14 * room.shape[1] / room.shape[0] + 1))
        ext = [lo[0], lo[0] + room.shape[0] * cell, lo[1], lo[1] + room.shape[1] * cell]
        plt.imshow(np.ma.masked_equal(room, 0).T, origin="lower", cmap="tab10", vmin=0.5,
                   vmax=10.5, alpha=0.35, extent=ext)
        Qa = X[hi_pts & (pr > 0), :2]
        plt.plot(Qa[:, 0], Qa[:, 1], ",", color="grey")
        for k, m0, m1, yes, *_ in lines:
            if yes:
                plt.plot([m0[0], m1[0]], [m0[1], m1[1]], "o", color="k", ms=4)
        for k, p0, p1, n, off, cnt, moved, _ in sides:
            plt.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", color=plt.cm.tab10((k - 1) % 10), lw=2)
            m = 0.5 * (p0 + p1)
            plt.plot([m[0], m[0] + 0.05 * H * n[0]], [m[1], m[1] + 0.05 * H * n[1]], "k-", lw=0.8)
        plt.gca().set_aspect("equal")
        plt.title("wall panels per room (ticks point out); grey: points above furniture; "
                  "black dots: placed by a wall-to-ceiling line")
        plt.savefig(a.png, dpi=60)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
