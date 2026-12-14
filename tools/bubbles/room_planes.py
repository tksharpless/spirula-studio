#!/usr/bin/env python3
"""Find a room's floor, walls and ceiling, and where the photos see them.

    python tools/bubbles/room_planes.py SPARSE_DIR RUN_DIR OUT_DIR [--up x,y,z]
        [--rooms ROOMS_NPZ --room K]

With --rooms (rooms.py's), one room: its photos and the points nearest it.

Tie points crowd on texture, so plain walls are found where they meet the
ceiling, a line that catches tie points and that furniture rarely hides.
Along the up (--up, else the cameras' mean), the floor is the lowest layer of
--tau thickness holding --share of the points, the ceiling the highest above
the cameras. Points within --band below the ceiling and outside the cameras'
ring, in plan, are searched for straight runs (--line-tol, --min-line); each
run, split at gaps over --gap and kept if --min-len long and --min-density
populated, and merged with its near twins (--merge-deg, --merge-off), is a
panel. The room's outline is the inner hull of the panels that are nearest
some way from the cameras' centre (--extend, --min-arc). A line under the
ceiling may be a soffit's, a ceiling step's or a duct's face in front of the
wall, so a side goes back (within --back) to the densest layer of points at --mid
of the height where --behind times more stand there than on the line, and
a face left --hang or more in front is a hanging panel down to its lowest
points. The edges are walls from floor to
ceiling, and the floor and ceiling span them. Each plane gets cells --cell point spacings
wide. Each photo's coarse depth map (--model-grid) is built from RUN_DIR's
splats at least --model-alpha opaque, each over its footprint; a photo with a cell in frame
finds the model there or a little behind (wall), only --open-gap of the
room's radius or more beyond it, nothing (sky), or something well in front
(blocked). Openings are proven by sightlines: rays from photos to tie points
they matched well past a wall (--beyond-min) that cross it, a point that
mirrors one of the room's own across the wall (--mirror, --mirror-color)
being a reflection, dense rectangles
of them (--open-cell, --open-min, --open-count); one reaching near the floor
(--door-floor) is a door, taken down to it. Elsewhere a cell is a hole when
its sky and beyond photos number --min-obs and outnumber the wall ones. OUT_DIR gets room.ply (opaque tiles: wall in
its panel's light colour, blocked grey, door cyan, window or mirror blue,
hole red), RUN_DIR's model with the tiles faint over it (--overlay,
--overlay-hole), and the run's sky and scene transform, for the web viewer. Needs numpy and scipy.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_patches import Photos, rot_to_quat  # noqa: E402
from hole_map import read_splats, splat_geometry  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import read_images, read_points3D  # noqa: E402


def layers(s, tau, need):
    """Offsets of the layers of thickness tau holding at least `need` points."""
    lo = s.min()
    b = np.floor((s - lo) / tau).astype(int)
    cnt = np.bincount(b)
    two = cnt[:-1] + cnt[1:] if len(cnt) > 1 else cnt  # layers straddling two bins
    return lo + (np.flatnonzero(two >= need) + 1.0) * tau


def refit(X, n, off, tau, iters=3):
    """Least-squares plane through the points within tau of n.x = off."""
    for _ in range(iters):
        sel = np.abs(X @ n - off) <= tau
        if sel.sum() < 3:
            break
        P = X[sel]
        c = P.mean(0)
        nn = np.linalg.svd(P - c, full_matrices=False)[2][2]
        n = nn if nn @ n > 0 else -nn
        off = c @ n
    return n, off, sel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("run", help="run folder: a splat .ply and scene_transform.json")
    ap.add_argument("out")
    ap.add_argument("--up", help="x,y,z; default the cameras' mean up")
    ap.add_argument("--tau", type=float, default=3.0, help="layer thickness, point spacings")
    ap.add_argument("--share", type=float, default=0.002)
    ap.add_argument("--band", type=float, default=1.5, help="wall tops: this far below the ceiling")
    ap.add_argument("--line-tol", type=float, default=4.0, help="point spacings off a wall line")
    ap.add_argument("--min-line", type=int, default=40, help="points on a wall segment")
    ap.add_argument("--min-len", type=float, default=0.5, help="shortest wall segment")
    ap.add_argument("--gap", type=float, default=0.6, help="a gap this long splits a segment")
    ap.add_argument("--margin", type=float, default=0.2, help="added to each end of a wall")
    ap.add_argument("--min-density", type=float, default=18.0, help="points per unit of wall top")
    ap.add_argument("--merge-deg", type=float, default=5.0)
    ap.add_argument("--merge-off", type=float, default=0.3)
    ap.add_argument("--extend", type=float, default=0.5, help="panels' reach past their ends")
    ap.add_argument("--ray-step", type=float, default=0.25)
    ap.add_argument("--min-arc", type=float, default=2.0, help="degrees a panel must show")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", type=float, default=4.0, help="cell width, point spacings")
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--span", type=float, default=5.0)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--overlay", type=float, default=0.15, help="tile opacity over the model")
    ap.add_argument("--overlay-hole", type=float, default=0.35, help="hole tiles over the model")
    ap.add_argument("--model-alpha", type=float, default=0.3, help="splats this opaque mark depth")
    ap.add_argument("--model-grid", type=int, default=160, help="depth map cells across")
    ap.add_argument("--beyond-min", type=float, default=0.05,
                    help="tie points this far past a wall (share of room radius) prove it open")
    ap.add_argument("--open-cell", type=float, default=0.03, help="share of the room's radius")
    ap.add_argument("--open-min", type=int, default=2, help="crossings per cell")
    ap.add_argument("--open-count", type=int, default=40, help="crossings per opening")
    ap.add_argument("--door-floor", type=float, default=0.25,
                    help="an opening starting this low (share of wall height) is a door")
    ap.add_argument("--open-gap", type=float, default=0.15,
                    help="open: the model only this far past, a share of the room's radius")
    ap.add_argument("--rooms", help="rooms.py's .npz: fit one of its rooms (--room)")
    ap.add_argument("--room", type=int, default=1)
    ap.add_argument("--room-reach", type=float, default=0.3,
                    help="its points: this far outside it, a share of the height")
    ap.add_argument("--mid", type=float, nargs=2, default=[0.25, 0.6],
                    help="walls: the densest layer of points at these shares of the height")
    ap.add_argument("--back", type=float, default=0.3,
                    help="walls: searched this far behind the line under the ceiling")
    ap.add_argument("--behind", type=float, default=3.0,
                    help="...and moved where this many times the points stand there as on it")
    ap.add_argument("--hang", type=float, default=0.03,
                    help="a face this far in front of its wall hangs from the ceiling")
    ap.add_argument("--mirror", type=float, default=3.0, help="reflections: point spacings")
    ap.add_argument("--mirror-color", type=float, default=40.0)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)

    pts = read_points3D(Path(a.sparse) / "points3D.bin")
    good_pt = pts["track_len"] >= 2
    only = None
    if a.rooms:
        # One room: its photos, and the points nearest it in plan.
        rz = np.load(a.rooms)
        rm, rlo, rE, rc = rz["room"], rz["origin"], rz["axes"], float(rz["cell"])
        rH = float(rz["ceiling"]) - float(rz["floor"])
        dist, (ii, jj) = ndimage.distance_transform_edt(rm == 0, return_indices=True)
        near = np.where(dist <= a.room_reach * rH / rc, rm[ii, jj], 0)
        g = np.floor((pts["xyz"] @ rE.T - rlo)[:, :2] / rc).astype(int)
        inb = ((g >= 0) & (g < rm.shape)).all(1)
        g = np.clip(g, 0, np.array(rm.shape) - 1)
        good_pt &= inb & (near[g[:, 0], g[:, 1]] == a.room)
        only = np.flatnonzero(rz["cam_room"] == a.room)
    X = pts["xyz"][good_pt]
    photos = Photos(a.sparse, X, only=only)
    C = photos.C
    if a.up:
        up = np.array([float(v) for v in a.up.split(",")])
    else:
        up = -photos.R[:, 1].mean(0)  # image y runs down
    up /= np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    spacing = float(np.median(cKDTree(X).query(X, 2)[0][:, 1]))
    tau = a.tau * spacing
    need = max(30, int(a.share * len(X)))

    planes = []  # (name, normal pointing out of the room, offset, inlier mask)
    h = X @ up
    L = layers(h, tau, need)
    floor_h = L[0] if len(L) else h.min()
    room_h = max(np.quantile(h, 0.99) - floor_h, tau)
    if len(L):
        n, off, sel = refit(X, -up, -L[0], tau)
        planes.append(("floor", n, off, sel))
    above = L[L > (C @ up).max() + 2 * tau]
    if len(above):
        n, off, sel = refit(X, up, above[-1], tau)
        planes.append(("ceiling", n, off, sel))

    # Walls from where they meet the ceiling: straight runs of points in plan, in the
    # band --band below the ceiling and outside the cameras' ring.
    ceil_h = planes[-1][2] if planes and planes[-1][0] == "ceiling" else np.quantile(h, 0.99)
    ring = Delaunay(np.stack([C @ e1, C @ e2], 1))
    hb = (h > ceil_h - a.band) & (h < ceil_h + tau)
    Xb = X[hb]
    Q = np.stack([Xb @ e1, Xb @ e2], 1)
    Q = Q[ring.find_simplex(Q) < 0]
    rng = np.random.default_rng(a.seed)
    lt, gap = a.line_tol * spacing, a.gap
    free = np.ones(len(Q), bool)
    segs = []
    for _ in range(200):
        idx = np.flatnonzero(free)
        if len(idx) < a.min_line:
            break
        best = (0, None)
        for _ in range(500):
            i, j = rng.choice(idx, 2, replace=False)
            d = Q[j] - Q[i]
            if np.linalg.norm(d) < 10 * lt:
                continue
            nn = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            inl = np.abs((Q[idx] - Q[i]) @ nn) <= lt
            if inl.sum() > best[0]:
                best = (inl.sum(), idx[inl])
        if best[0] < a.min_line:
            break
        P2 = Q[best[1]]
        c2 = P2.mean(0)
        dvec = np.linalg.svd(P2 - c2, full_matrices=False)[2][0]
        nvec = np.array([-dvec[1], dvec[0]])
        inl = idx[np.abs((Q[idx] - c2) @ nvec) <= lt]
        free[inl] = False
        t = np.sort((Q[inl] - c2) @ dvec)
        cuts = np.flatnonzero(np.diff(t) > gap)
        for t0, t1 in zip(np.r_[t[0], t[cuts + 1]], np.r_[t[cuts], t[-1]]):
            cnt = ((t >= t0) & (t <= t1)).sum()
            if t1 - t0 >= a.min_len and cnt >= a.min_line:
                segs.append((c2, dvec, nvec, t0, t1, cnt))
    # Merge runs of one wall top: parallel within --merge-deg, within --merge-off of
    # each other, overlapping; the best-populated line stands, the spans unite.
    segs = [g for g in segs if g[5] / (g[4] - g[3]) >= a.min_density]
    segs.sort(key=lambda g: -g[5])
    merged = []
    for c2, dvec, nvec, t0, t1, cnt in segs:
        e0, e1_ = c2 + t0 * dvec, c2 + t1 * dvec
        for m in merged:
            mc, md, mn = m[0], m[1], m[2]
            if abs(dvec @ md) < np.cos(np.radians(a.merge_deg)):
                continue
            if max(abs((e0 - mc) @ mn), abs((e1_ - mc) @ mn)) > a.merge_off:
                continue
            s0, s1 = sorted([(e0 - mc) @ md, (e1_ - mc) @ md])
            if s1 < m[3] - a.gap or s0 > m[4] + a.gap:
                continue
            m[3], m[4], m[5] = min(m[3], s0), max(m[4], s1), m[5] + cnt
            break
        else:
            merged.append([c2, dvec, nvec, t0, t1, cnt])
    segs = merged
    # The panels that are nearest some way from the cameras' centre in plan.
    cam2 = np.stack([C @ e1, C @ e2], 1).mean(0)
    rays = np.radians(np.arange(0, 360, a.ray_step))
    R2 = np.stack([np.cos(rays), np.sin(rays)], 1)
    hit_id = np.full(len(rays), -1)
    hit_d = np.full(len(rays), np.inf)
    for k, (c2, dvec, nvec, t0, t1, cnt) in enumerate(segs):
        den = R2 @ nvec
        tr = ((c2 - cam2) @ nvec) / np.where(np.abs(den) < 1e-9, np.nan, den)
        along = (cam2 + tr[:, None] * R2 - c2) @ dvec
        okk = (tr > 0) & (along >= t0 - a.extend) & (along <= t1 + a.extend) & (tr < hit_d)
        hit_d[okk], hit_id[okk] = tr[okk], k
    order = []
    for k in hit_id:
        if k >= 0 and (not order or order[-1] != k):
            order.append(k)
    if len(order) > 1 and order[0] == order[-1]:
        order.pop()
    # A panel that shows only for a few rays between two others is dropped.
    runs = {k: (hit_id == k).sum() * a.ray_step for k in set(order)}
    order = [k for k in order if runs[k] >= a.min_arc]
    dedup = []
    for k in order:
        if not dedup or dedup[-1] != k:
            dedup.append(k)
    if len(dedup) > 1 and dedup[0] == dedup[-1]:
        dedup.pop()
    order = dedup

    # The inner hull: each panel seen cuts away the plan beyond its line.
    big = 10 * np.ptp(np.stack([X @ e1, X @ e2], 1), 0).max()
    poly2 = [cam2 + big * np.array(v) for v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for k in order:
        c2, dvec, nvec = segs[k][0], segs[k][1], segs[k][2]
        if (c2 - cam2) @ nvec < 0:
            nvec = -nvec
        side = lambda q: (q - c2) @ nvec  # <= 0 inside
        new = []
        for i in range(len(poly2)):
            p0, p1 = poly2[i], poly2[(i + 1) % len(poly2)]
            s0, s1 = side(p0), side(p1)
            if s0 <= 0:
                new.append(p0)
            if (s0 < 0) != (s1 < 0) and s0 != s1:
                new.append(p0 + (p1 - p0) * (s0 / (s0 - s1)))
        poly2 = new
    # The line under the ceiling may be a soffit's or duct's face in front of the
    # wall: the wall goes back to the points at --mid, the face hangs (docstring).
    wall_h = ceil_h - floor_h
    hm = (h - floor_h) / wall_h
    M2 = np.stack([X @ e1, X @ e2], 1)
    mid = (hm >= a.mid[0]) & (hm <= a.mid[1])
    upper = hm > 0.5
    lines2, hangs = [], []
    for i in range(len(poly2)):
        p0, p1 = poly2[i], poly2[(i + 1) % len(poly2)]
        L_ = np.linalg.norm(p1 - p0)
        dv = (p1 - p0) / max(L_, 1e-12)
        nv = np.array([dv[1], -dv[0]])
        if (0.5 * (p0 + p1) - cam2) @ nv < 0:
            nv = -nv
        off = p0 @ nv
        sd, td = M2 @ nv - off, (M2 - p0) @ dv
        along = (td > 0.1 * L_) & (td < 0.9 * L_)
        m = along & mid & (sd > -2 * tau) & (sd < a.back * wall_h)
        shift = 0.0
        if m.sum() >= 30 and L_ >= a.min_len / 4:
            # Only back, and only where the wall's points stand behind the line, not on it.
            bins = np.arange(-2 * tau, a.back * wall_h + tau, tau)
            cnt_ = ndimage.uniform_filter1d(np.histogram(sd[m], bins)[0].astype(float), 3)
            at = cnt_[2]   # the bin at the line
            k_ = 4 + int(np.argmax(cnt_[4:]))
            if cnt_[k_] >= a.behind * max(at, 1.0):
                shift = 0.5 * (bins[k_] + bins[k_ + 1])
        lines2.append((nv, off + shift))
        face = along & upper & (np.abs(sd) <= 2 * tau)
        if shift > a.hang * wall_h and face.sum() >= 20:
            low = float(np.quantile(h[face], 0.05))
            hangs.append((p0, p1, nv, dv, L_, low))
    # The corners again, where neighbouring sides now meet.
    new = []
    for i in range(len(lines2)):
        (na, oa), (nb, ob) = lines2[i - 1], lines2[i]
        if abs(na @ nb) > np.cos(np.radians(10)):
            new.append(poly2[i] + (ob - poly2[i] @ nb) * nb)
        else:
            new.append(np.linalg.solve(np.array([na, nb]), [oa, ob]))
    poly2 = new
    poly = [(q, -1) for q in poly2]
    walls = []
    nv = len(poly)
    for i in range(nv):
        p0, kid = poly[i]
        p1 = poly[(i + 1) % nv][0]
        d = p1 - p0
        L_ = np.linalg.norm(d)
        if L_ < a.min_len / 4:
            continue
        dvec = d / L_
        nvec = np.array([dvec[1], -dvec[0]])
        if (0.5 * (p0 + p1) - cam2) @ nvec < 0:
            nvec = -nvec  # out of the room
        n = nvec[0] * e1 + nvec[1] * e2
        u = dvec[0] * e1 + dvec[1] * e2
        base = p0[0] * e1 + p0[1] * e2 + floor_h * up
        walls.append((n, u, base, 0.0, L_, 0))
    outline = np.array([p for p, _ in poly])
    print(f"{len(Q)} points near the ceiling outside the cameras; {len(walls)} wall segments, "
          f"{len(hangs)} hanging")

    print(f"{len(X)} points, spacing {spacing:.3g}, layer {tau:.3g}; up ({up[0]:+.2f}, "
          f"{up[1]:+.2f}, {up[2]:+.2f})")
    for name, n, off, sel in planes:
        print(f"  {name:8} normal ({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f}), {sel.sum():5d} points "
              f"on it, tilt from up {np.degrees(np.arcsin(min(1, abs(n @ up)))):5.1f} deg")
    for k, (n, u, base, t0, t1, cnt) in enumerate(walls):
        print(f"  wall {k:<3} {t1 - t0:5.2f} wide, normal ({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f})")

    # Cells: walls floor to ceiling over their width; floor and ceiling over the walls' plan.
    cs = a.cell * spacing
    recs = []
    for k, (n, u, base, t0, t1, cnt) in enumerate(walls):
        gi, gj = np.meshgrid(np.arange(t0, t1, cs), np.arange(0, ceil_h - floor_h, cs), indexing="ij")
        P = base + np.outer(gi.ravel() + cs / 2, u) + np.outer(gj.ravel() + cs / 2, up)
        recs.append(dict(name=f"wall {k}", n=n, u=u, v=up, P=P))
    for k, (p0, p1, nv, dv, L_, low) in enumerate(hangs):
        n, u = nv[0] * e1 + nv[1] * e2, dv[0] * e1 + dv[1] * e2
        base = p0[0] * e1 + p0[1] * e2 + floor_h * up
        gi, gj = np.meshgrid(np.arange(0, L_, cs), np.arange(low - floor_h, wall_h, cs), indexing="ij")
        P = base + np.outer(gi.ravel() + cs / 2, u) + np.outer(gj.ravel() + cs / 2, up)
        recs.append(dict(name=f"hang {k}", n=n, u=u, v=up, P=P))
        print(f"  hang {k:<3} {L_:5.2f} wide, down to {low - floor_h:.2f} above the floor")
    room = MplPath(outline)
    for name, n, off, sel in planes:
        lo, hi = outline.min(0), outline.max(0)
        gi, gj = np.meshgrid(np.arange(lo[0], hi[0], cs), np.arange(lo[1], hi[1], cs), indexing="ij")
        a1, a2 = gi.ravel() + cs / 2, gj.ravel() + cs / 2
        keep = room.contains_points(np.stack([a1, a2], 1))
        a1, a2 = a1[keep], a2[keep]
        # On the plane n.x = off above each plan point.
        base = np.outer(a1, e1) + np.outer(a2, e2)
        hgt = (off - base @ n) / (up @ n)
        P = base + np.outer(hgt, up)
        recs.append(dict(name=name, n=n, u=e1, v=e2, P=P))

    # The trained model's depth per photo, from its splat centres: at a cell's depth
    # it is wall, only beyond it an opening, and nothing at all a hole (sky).
    stj = json.load(open(run / "scene_transform.json"))["train_from_world"]
    s, Rt, tt = stj["scale"], np.array(stj["rotation"]["matrix_3x3"]), np.array(stj["translation"])
    plys = [p for p in run.glob("*.ply") if not p.stem.endswith(("_classes", "_holes", "_patches",
                                                                  "_room"))]
    head, props, sa = read_splats(plys[0])
    mu, alpha, _, _ = splat_geometry(props, sa, s, Rt, tt)
    Pi = {k: i for i, k in enumerate(props)}
    sc = np.sort(np.exp(sa[:, [Pi["scale_0"], Pi["scale_1"], Pi["scale_2"]]]), 1) / s
    rad = 2 * np.sqrt(sc[:, 1] * sc[:, 2])  # about 2 sigma across its face
    keep = alpha >= a.model_alpha
    model = Photos(a.sparse, mu[keep], grid=a.model_grid, radii=rad[keep], only=only)
    gap_open = a.open_gap * np.median(np.linalg.norm(outline - cam2, axis=1))
    # Openings, proven by sightlines: where a photo's ray to a tie point it matched,
    # well beyond a wall, crosses that wall. Dense rectangles of crossings are
    # openings; one reaching near the floor is a door and goes down to it.
    imgs = list(read_images(Path(a.sparse) / "images.bin").values())
    if only is not None:
        imgs = [imgs[i] for i in only]
    index = {int(pid): k for k, pid in enumerate(pts["ids"])}
    ci, pk = [], []
    for j, im in enumerate(imgs):
        for pid in im["p3D"]:
            k = index.get(int(pid))
            if k is not None and pts["track_len"][k] >= 2:
                ci.append(j)
                pk.append(k)
    OA, OB = C[np.array(ci)], pts["xyz"][np.array(pk)]
    OC = pts["rgb"][np.array(pk)].astype(float)
    front = cKDTree(X)
    Xc = pts["rgb"][good_pt].astype(float)
    room_r = np.median(np.linalg.norm(outline - cam2, axis=1))
    found = []

    def openings(r, P):
        none = np.zeros(len(P), bool)
        if not r["name"].startswith("wall"):
            return none, none
        n, u = r["n"], r["u"]
        off = float((P @ n).mean())
        sa, sb = OA @ n - off, OB @ n - off
        cr = (sa < 0) & (sb > a.beyond_min * room_r)
        # A point beyond that mirrors one of the room's own, colour and all, is a
        # reflection in glass, not a view through.
        k_ = np.flatnonzero(cr)
        dm, im_ = front.query(OB[k_] - 2 * sb[k_, None] * n)
        refl = (dm <= a.mirror * spacing) & \
            (np.abs(OC[k_] - Xc[im_]).max(1) <= a.mirror_color)
        cr[k_[refl]] = False
        r["reflected"] = int(refl.sum())
        t = sa[cr] / (sa[cr] - sb[cr])
        Q = OA[cr] + t[:, None] * (OB[cr] - OA[cr])
        ps, ph = P @ u, P @ up
        qs, qh = Q @ u, Q @ up
        inw = (qs >= ps.min()) & (qs <= ps.max()) & (qh >= ph.min()) & (qh <= ph.max())
        qs, qh = qs[inw], qh[inw]
        g = a.open_cell * room_r
        shape = (int(np.ceil(np.ptp(ps) / g)) + 1, int(np.ceil(np.ptp(ph) / g)) + 1)
        ii = ((qs - ps.min()) / g).astype(int).clip(0, shape[0] - 1)
        jj = ((qh - ph.min()) / g).astype(int).clip(0, shape[1] - 1)
        cnt = np.zeros(shape)
        np.add.at(cnt, (ii, jj), 1)
        st_ = ndimage.generate_binary_structure(2, 2)
        mask = ndimage.binary_fill_holes(ndimage.binary_closing(cnt >= a.open_min, st_, 2))
        lab, nl = ndimage.label(mask, st_)
        is_open, is_door = none.copy(), none.copy()
        pi = ((ps - ps.min()) / g).astype(int).clip(0, shape[0] - 1)
        for c_ in range(1, nl + 1):
            sel = lab[ii, jj] == c_
            if sel.sum() < a.open_count:
                continue
            s0, s1 = np.quantile(qs[sel], [0.02, 0.98])
            h0, h1 = np.quantile(qh[sel], [0.02, 0.98])
            door = (h0 - floor_h <= a.door_floor * wall_h) and (h1 - h0 >= 0.35 * wall_h)
            if door:
                h0 = ph.min()
            inside = (ps >= s0) & (ps <= s1) & (ph >= h0) & (ph <= h1)
            is_open |= inside
            if door:
                is_door |= inside
            found.append((r["name"], "door" if door else "window or mirror", s1 - s0,
                          h0 - floor_h, h1 - floor_h, int(sel.sum())))
        return is_open, is_door

    for r in recs:
        P = r["P"]
        st = np.zeros((len(P), 4), int)  # wall, open, hole, blocked
        for j in range(len(C)):
            ins, c, z, _ = model._project(j, P)
            zb = model.zb[j][c]
            far = z + gap_open  # depth past the cell, near enough along the ray
            st[:, 0] += ins & (zb >= z * (1 - a.tol)) & (zb <= far)
            st[:, 1] += ins & np.isfinite(zb) & (zb > far)
            st[:, 2] += ins & np.isinf(zb)
            st[:, 3] += ins & (zb < z * (1 - a.tol))
        w_, o_, h_ = st[:, 0], st[:, 1], st[:, 2]
        r["open"], r["door"] = openings(r, P)
        # Outside the openings, a model that shows nothing, or what lies beyond, is a hole.
        r["hole"] = ~r["open"] & (o_ + h_ >= a.min_obs) & (o_ + h_ > w_)
        r["ok"] = ~r["open"] & ~r["hole"] & (w_ >= 1)
        r["st"] = st
        print(f"  {r['name']:8} {len(P):6d} cells: wall {r['ok'].mean():5.1%}, open "
              f"{r['open'].mean():5.1%}, hole {r['hole'].mean():5.1%}, only blocked "
              f"{(~r['ok'] & ~r['open'] & ~r['hole']).mean():5.1%}"
              + (f"; {r['reflected']} reflections" if r.get("reflected") else ""))

    for nm, kind, w, h0, h1, k in found:
        print(f"  opening on {nm}: {kind}, {w:.2f} wide, {h0:.2f} to {h1:.2f} above the floor, "
              f"{k} sightlines")

    # Tiles in the run's frame: one set opaque, one faint enough to overlay the model.
    Pi = {k: i for i, k in enumerate(props)}
    rng = np.random.default_rng(5)
    logit = lambda o: np.log(o / (1 - o))
    rows, faint = [], []
    for r in recs:
        col = rng.uniform(0.55, 1.0, 3)
        m = np.zeros((len(r["P"]), len(props)), np.float32)
        m[:, [Pi["x"], Pi["y"], Pi["z"]]] = s * r["P"] @ Rt.T + tt
        shade = np.where(r["ok"][:, None], col[None], np.array([0.6, 0.6, 0.6])[None])
        shade = np.where(r["open"][:, None], np.array([0.2, 0.4, 1.0])[None], shade)
        shade = np.where(r["door"][:, None], np.array([0.3, 0.95, 1.0])[None], shade)
        shade = np.where(r["hole"][:, None], np.array([1.0, 0.05, 0.05])[None], shade)
        for j in range(3):
            m[:, Pi[f"f_dc_{j}"]] = (shade[:, j] - 0.5) / 0.28209
        m[:, Pi["scale_0"]] = m[:, Pi["scale_1"]] = np.log(0.5 * cs * s)
        m[:, Pi["scale_2"]] = np.log(0.02 * cs * s)
        q = rot_to_quat(Rt @ np.stack([r["u"], np.cross(r["n"], r["u"]), r["n"]], 1))
        for j in range(4):
            m[:, Pi[f"rot_{j}"]] = q[j]
        m[:, Pi["opacity"]] = logit(0.95)
        rows.append(m)
        f = m.copy()
        f[:, Pi["opacity"]] = logit(np.where(r["hole"], a.overlay_hole,
                                             np.where(r["open"], 0.35, a.overlay)))
        faint.append(f)
    marks, faint = np.vstack(rows), np.vstack(faint)

    def write(path, body):
        lines = [f"element vertex {len(body)}\n" if l.startswith("element vertex") else l
                 for l in head.splitlines(keepends=True) if not l.startswith("comment spirula_up")]
        upt = Rt @ up   # the viewer levels by it
        lines.insert(2, "comment spirula_up %.6f %.6f %.6f\n" % tuple(upt / np.linalg.norm(upt)))
        open(path, "wb").write("".join(lines).encode("latin-1") + body.astype("<f4").tobytes())

    out.mkdir(parents=True, exist_ok=True)
    write(out / "room.ply", marks)
    write(out / (plys[0].stem + "_room.ply"), np.vstack([sa, faint]))
    for f in ("background.webp", "scene_transform.json"):
        if (run / f).exists():
            shutil.copy(run / f, out / f)
    np.savez_compressed(out / "room.npz", **{f"{r['name']}_{k}": r[k] for r in recs
                                             for k in ("n", "u", "v", "P", "ok", "open", "door", "hole",
                                                       "st")})
    print(f"wrote {len(marks)} tiles to {out}")


if __name__ == "__main__":
    main()
