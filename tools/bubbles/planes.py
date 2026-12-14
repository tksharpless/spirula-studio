#!/usr/bin/env python3
"""Large planar elements of a room, their edges, and which parts are solid or open.

    python tools/bubbles/planes.py SPARSE_DIR RUN_DIR ROOMS_NPZ OUT_DIR [--room K]

No element is named: a plane is a plane, whatever its slope. They are found
among the trained model's splat centres and the tie points in room K of
ROOMS_NPZ (rooms.py's, which also gives the scale H, floor to ceiling): a
plane through three points within --local gathers those within --tol of it;
the best of --tries, refitted, splits into connected pieces, and each piece
of --min-area (a share of H, squared) or more with --peak times the points
on it as in as wide a band off it is an element. Its cells are closed and
cut to between floor and ceiling (--margin). Its extent adds any gap they
enclose along either axis within --span, unless sightlines pass --free of
the ring round it: then it stands free, like a pole, and nothing in it is
open. Its outline, straightened (--straight), gives its edges, scored by
how often the photos show a ridge of the low-pass filtered Laplacian along
each (creases.py). Two elements meet in a crease along their planes' line where
both reach it. A cell is open where sightlines from photos to tie points
pass it to points well beyond (--beyond), more than end on it, counted over
--window squares, a point beyond that mirrors one in front, colour and all,
being a reflection; solid where they end on it or the model covers it; else
unknown. OUT_DIR gets planes.npz, planes.ply (tiles: each element its own
colour where solid, blue open, grey unknown; edges dark), the model with the
tiles faint over it, and planes.png. Needs numpy, scipy and matplotlib.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import creases  # noqa: E402
from fit_patches import rot_to_quat  # noqa: E402
from hole_map import read_splats  # noqa: E402
from room_panels import outline, straighten  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_cameras, read_images, read_points3D  # noqa: E402


def frame_of(n, up):
    """Axes in the plane: v as near up as it can be, u level."""
    u = np.cross(up, n)
    if np.linalg.norm(u) < 0.2:
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("run", help="run folder: a splat .ply and scene_transform.json")
    ap.add_argument("rooms")
    ap.add_argument("out")
    ap.add_argument("--room", type=int, default=1)
    ap.add_argument("--reach", type=float, default=0.3, help="the room's points: this far outside it")
    ap.add_argument("--alpha", type=float, default=0.1, help="splats this opaque")
    ap.add_argument("--local", type=float, default=0.3,
                    help="a candidate plane's three points this close, share of H")
    ap.add_argument("--close", type=float, default=0.04,
                    help="an element's cells closed over gaps this wide, share of H")
    ap.add_argument("--margin", type=float, default=0.05,
                    help="elements end this far below the floor and above the ceiling, share of H")
    ap.add_argument("--free", type=float, default=0.6,
                    help="a piece seen past over this share of the ring round it stands free")
    ap.add_argument("--span", type=float, default=0.5,
                    help="extent: a gap this wide (share of H) between parts of a plane is in it")
    ap.add_argument("--tol", type=float, default=0.012, help="off a plane, share of H")
    ap.add_argument("--tries", type=int, default=300)
    ap.add_argument("--peak", type=float, default=2.0,
                    help="an element has this many times the points on it as in as wide a band off it")
    ap.add_argument("--min-area", type=float, default=0.05, help="share of H squared")
    ap.add_argument("--most", type=int, default=40, help="elements at most")
    ap.add_argument("--cell", type=float, default=0.02, help="share of H")
    ap.add_argument("--straight", type=float, default=0.03, help="share of H")
    ap.add_argument("--beyond", type=float, default=0.05, help="share of H")
    ap.add_argument("--mirror", type=float, default=0.01, help="reflections: share of H")
    ap.add_argument("--mirror-color", type=float, default=40.0)
    ap.add_argument("--window", type=float, default=0.06,
                    help="sightlines counted over squares this wide, share of H")
    ap.add_argument("--min-passes", type=float, default=5)
    ap.add_argument("--views", type=int, default=12, help="photos per edge")
    ap.add_argument("--images", help="the photos (default: SPARSE_DIR/../../images)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    rz = np.load(a.rooms)
    rm, rlo, E, rc = rz["room"], rz["origin"], rz["axes"], float(rz["cell"])
    floor, ceil = float(rz["floor"]), float(rz["ceiling"])
    H = ceil - floor
    up = E[2]
    dist, (ii, jj) = ndimage.distance_transform_edt(rm == 0, return_indices=True)
    near = np.where(dist <= a.reach * H / rc, rm[ii, jj], 0)

    def in_room(P):
        g = np.floor((P @ E.T - rlo)[:, :2] / rc).astype(int)
        ok = ((g >= 0) & (g < rm.shape)).all(1)
        g = np.clip(g, 0, np.array(rm.shape) - 1)
        z = P @ up
        return ok & (near[g[:, 0], g[:, 1]] == a.room) & (z > floor - a.reach * H) & \
            (z < ceil + a.reach * H)

    # The model's flat splats, in the dataset's frame, one per cell of --tol.
    stj = json.load(open(run / "scene_transform.json"))["train_from_world"]
    s, Rt, tt = stj["scale"], np.array(stj["rotation"]["matrix_3x3"]), np.array(stj["translation"])
    plys = [p for p in run.glob("*.ply") if not p.stem.endswith(("_classes", "_holes", "_patches",
                                                                  "_room", "_planes"))]
    head, props, sa = read_splats(plys[0])
    Pi = {k: i for i, k in enumerate(props)}
    mu = (sa[:, [Pi["x"], Pi["y"], Pi["z"]]].astype(np.float64) - tt) @ Rt / s
    alpha = 1 / (1 + np.exp(-sa[:, Pi["opacity"]].astype(np.float64)))
    sc = np.exp(sa[:, [Pi["scale_0"], Pi["scale_1"], Pi["scale_2"]]].astype(np.float64)) / s
    srt = np.sort(sc, 1)
    keep = (alpha >= a.alpha) & (srt[:, 1] < 0.1 * H) & in_room(mu)
    # Splat centres and tie points, one per cell of --tol. Normals come from triples
    # of them: splats' thin axes, and their neighbours' spread, are no guide on
    # cluttered walls (on one test room's, a quarter within 25 degrees).
    pts = read_points3D(Path(a.sparse) / "points3D.bin")
    T = pts["xyz"][(pts["track_len"] >= 2) & in_room(pts["xyz"])]
    tol = a.tol * H
    P = np.vstack([mu[keep], T])
    P = P[np.unique(np.floor(P / tol).astype(np.int64), axis=0, return_index=True)[1]]
    tree = cKDTree(P)
    print(f"{keep.sum()} splats and {len(T)} tie points in room {a.room}; {len(P)} cells "
          f"of {tol:.3g}; H {H:.3g}")

    # Planes, best first: each gathers what lies on it and faces its way.
    cell = a.cell * H
    free = np.ones(len(P), bool)
    elems = []
    misses = 0
    for _ in range(4 * a.most):
        idx = np.flatnonzero(free)
        if len(idx) < 100 or len(elems) >= a.most or misses >= 5:
            break
        # Candidates scored on a sample, the best one on all.
        sub = idx if len(idx) <= 20000 else rng.choice(idx, 20000, replace=False)
        best = (0, None, None)
        for i in rng.choice(idx, min(a.tries, len(idx)), replace=False):
            nb = [j for j in tree.query_ball_point(P[i], a.local * H) if free[j]]
            if len(nb) < 3:
                continue
            j, k_ = rng.choice(nb, 2, replace=False)
            n = np.cross(P[j] - P[i], P[k_] - P[i])
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            # A surface is a peak: points on the plane, few just off it. A slab
            # through clutter has as many either side.
            d = np.abs((P[sub] - P[i]) @ n)
            cnt = (d <= tol).sum() - 0.5 * ((d > tol) & (d <= 3 * tol)).sum()
            if cnt > best[0]:
                best = (cnt, i, n)
        if best[1] is None:
            break
        i, n = best[1], best[2]
        inl = idx[np.abs((P[idx] - P[i]) @ n) <= tol]
        if len(inl) * tol * tol < a.min_area * H * H:
            misses += 1
            free[inl] = False
            continue
        c = P[inl].mean(0)
        n = np.linalg.svd(P[inl] - c, full_matrices=False)[2][2]
        inl = idx[np.abs((P[idx] - c) @ n) <= tol]
        free[inl] = False
        u, v = frame_of(n, up)
        uv = np.stack([(P[inl] - c) @ u, (P[inl] - c) @ v], 1)
        pad = (max(3, int(round(a.window * H / cell))) + 2) * cell
        lo = uv.min(0) - pad
        shp = tuple(np.ceil((uv.max(0) + pad - lo) / cell).astype(int) + 1)
        occ = np.zeros(shp, bool)
        g = ((uv - lo) / cell).astype(int)
        occ[g[:, 0], g[:, 1]] = True
        rc_ = max(2, int(round(a.close * H / cell)))
        occ = ndimage.binary_closing(occ, np.ones((3, 3)), rc_) | occ
        # Only between floor and ceiling.
        hh = ((np.stack(np.nonzero(np.ones(shp, bool)), 1) + 0.5) * cell + lo) @ np.array([u @ up, v @ up]) \
            + c @ up
        occ &= ((hh >= floor - a.margin * H) & (hh <= ceil + a.margin * H)).reshape(shp)
        lab, k = ndimage.label(occ, np.ones((3, 3)))
        dall = (P - c) @ n
        side = (np.abs(dall) > tol) & (np.abs(dall) <= 3 * tol)
        uvs = np.stack([(P[side] - c) @ u, (P[side] - c) @ v], 1)
        gs = ((uvs - lo) / cell).astype(int)
        oks = ((gs >= 0) & (gs < shp)).all(1)
        for j in range(1, k + 1):
            piece = lab == j
            if piece.sum() * cell * cell < a.min_area * H * H:
                continue
            on_ = piece[g[:, 0], g[:, 1]].sum()
            off_ = piece[gs[oks, 0], gs[oks, 1]].sum()
            if on_ < a.peak * 0.5 * off_:
                continue
            elems.append(dict(n=n, c=c, u=u, v=v, lo=lo, piece=piece, occ=occ & piece))
    print(f"{len(elems)} elements")

    # Solid or open, by sightlines.
    imgs = list(read_images(Path(a.sparse) / "images.bin").values())
    cams = read_cameras(Path(a.sparse) / "cameras.bin")
    index = {int(pid): k for k, pid in enumerate(pts["ids"])}
    C = np.array([-qvec2rotmat(im["qvec"]).T @ im["tvec"] for im in imgs])
    who = np.flatnonzero(rz["cam_room"] == a.room)
    ci, pk = [], []
    for j in who:
        for pid in imgs[j]["p3D"]:
            k = index.get(int(pid))
            if k is not None and pts["track_len"][k] >= 2:
                ci.append(j)
                pk.append(k)
    OA, OB = C[np.array(ci)], pts["xyz"][np.array(pk)]
    OC = pts["rgb"][np.array(pk)].astype(float)
    mine = in_room(pts["xyz"]) & (pts["track_len"] >= 2)
    front = cKDTree(pts["xyz"][mine])
    front_c = pts["rgb"][mine].astype(float)
    for e in elems:
        n, off = e["n"], e["n"] @ e["c"]
        sa_, sb_ = OA @ n - off, OB @ n - off
        cross_ = (np.sign(sa_) != np.sign(sb_)) & (np.abs(sb_) > a.beyond * H)
        k = np.flatnonzero(cross_)
        dm, im_ = front.query(OB[k] - 2 * sb_[k, None] * n)
        refl = (dm <= a.mirror * H) & (np.abs(OC[k] - front_c[im_]).max(1) <= a.mirror_color)
        k = k[~refl]
        t = sa_[k] / (sa_[k] - sb_[k])
        Xc = OA[k] + t[:, None] * (OB[k] - OA[k])
        on = np.flatnonzero(np.abs(sb_) <= tol)
        shp = e["piece"].shape

        def grid(X3):
            p = np.stack([(X3 - e["c"]) @ e["u"], (X3 - e["c"]) @ e["v"]], 1)
            g = np.floor((p - e["lo"]) / cell).astype(int)
            ok = ((g >= 0) & (g < shp)).all(1)
            m = np.zeros(shp)
            np.add.at(m, (g[ok, 0], g[ok, 1]), 1)
            w_ = max(3, int(round(a.window * H / cell)))
            return ndimage.uniform_filter(m, w_) * w_ * w_

        passes, ends = grid(Xc), grid(OB[on])
        seen_past = (passes >= a.min_passes) & (passes > ends)
        # A gap with the plane on both sides is in it (a hole, or a notch reaching
        # its edge), unless the piece stands free (docstring).
        piece = e["piece"]
        w_ = max(3, int(round(a.window * H / cell)))
        ring = ndimage.binary_dilation(piece, np.ones((3, 3)), w_) & ~piece
        e["free"] = float(seen_past[ring].mean()) if ring.any() else 0.0
        ext = ndimage.binary_fill_holes(piece)
        if e["free"] < a.free:
            r = max(1, int(round(a.span * H / cell)))
            for ax in (0, 1):
                ix = np.moveaxis(np.indices(shp)[ax], ax, 0)
                pc = np.moveaxis(piece, ax, 0)
                before = np.maximum.accumulate(np.where(pc, ix, -10 ** 6), 0)
                after = np.minimum.accumulate(np.where(pc, ix, 10 ** 6)[::-1], 0)[::-1]
                ext |= np.moveaxis(after - before <= r, 0, ax)
        e["ext"] = ext
        state = np.zeros(shp, np.int8)   # 0 unknown, 1 solid, 2 open
        state[(ends > 0) | e["occ"]] = 1
        if e["free"] < a.free:   # what stands free is seen past, not through
            state[seen_past] = 2
        state[~e["ext"]] = -1
        e["state"], e["reflected"] = state, int(refl.sum())

    # Edges: each element's outline, straightened.
    for e in elems:
        o = outline(e["ext"], 1)
        V = straighten(o * cell + e["lo"], a.straight * H)
        e["poly"] = V
        e["edges"] = [(V[i], V[(i + 1) % len(V)]) for i in range(len(V))
                      if np.linalg.norm(V[(i + 1) % len(V)] - V[i]) >= 2 * a.straight * H]

    def to3(e, p2):
        return e["c"] + p2[..., :1] * e["u"] + p2[..., 1:2] * e["v"]

    def covers(e, X3, grow=0):
        p = np.stack([(X3 - e["c"]) @ e["u"], (X3 - e["c"]) @ e["v"]], 1)
        g = np.floor((p - e["lo"]) / cell).astype(int)
        ok = ((g >= 0) & (g < e["ext"].shape)).all(1)
        g = np.clip(g, 0, np.array(e["ext"].shape) - 1)
        m = ndimage.binary_dilation(e["ext"], iterations=grow) if grow else e["ext"]
        return ok & m[g[:, 0], g[:, 1]]

    # Creases: where two elements' planes cross, along the stretch both reach.
    creases_ = []
    for i, ea in enumerate(elems):
        for j in range(i + 1, len(elems)):
            eb = elems[j]
            d = np.cross(ea["n"], eb["n"])
            if np.linalg.norm(d) < np.sin(np.radians(30)):
                continue
            d /= np.linalg.norm(d)
            p0 = np.linalg.lstsq(np.array([ea["n"], eb["n"], d]),
                                 [ea["n"] @ ea["c"], eb["n"] @ eb["c"], d @ ea["c"]], rcond=None)[0]
            t = np.arange(-3 * H, 3 * H, cell / 2)
            L3 = p0 + t[:, None] * d
            both = covers(ea, L3, 3) & covers(eb, L3, 3)
            if both.sum() * cell / 2 >= 0.1 * H:
                k = np.flatnonzero(both)
                creases_.append((i, j, L3[k[0]], L3[k[-1]]))
    print(f"{len(creases_)} creases")

    # Edges scored in the photos: how often a Laplacian ridge runs along each.
    sp = Path(a.sparse)
    photos = creases.Photos(cams, imgs, a.images or sp.parent.parent / "images")
    for e in elems:
        e["edge_score"] = []
        for p0, p1 in e["edges"]:
            A3, B3 = to3(e, p0[None])[0], to3(e, p1[None])[0]
            vw = creases.views(photos, A3, B3, who, a.views)
            sc_ = creases.on_line(photos, A3, B3, vw)
            e["edge_score"].append(-1.0 if sc_ is None else sc_)

    for k, e in enumerate(elems):
        st = e["state"][e["ext"]]
        tilt = np.degrees(np.arccos(min(1, abs(e["n"] @ up))))
        es = [f"{v:.2f}" for v in e["edge_score"]]
        print(f"  element {k:<2} {e['ext'].sum() * cell * cell / H / H:5.2f} H^2, "
              f"{tilt:4.0f} deg from level: solid {(st == 1).mean():4.0%}, open "
              f"{(st == 2).mean():4.0%}, unknown {(st == 0).mean():4.0%}"
              f"{'; ' + str(e['reflected']) + ' reflections' if e['reflected'] else ''}; "
              f"seen past {e['free']:.0%} round; "
              f"edges seen {' '.join(es)}")

    # Tiles: solid in the element's colour, open blue, unknown grey, edges dark.
    logit = lambda o: np.log(o / (1 - o))
    rows, faint, rec = [], [], {}
    pal = np.random.default_rng(5)
    for k, e in enumerate(elems):
        col = pal.uniform(0.5, 1.0, 3)
        gi, gj = np.nonzero(e["ext"])
        p2 = (np.stack([gi, gj], 1) + 0.5) * cell + e["lo"]
        X3 = to3(e, p2)
        st = e["state"][gi, gj]
        shade = np.where((st == 1)[:, None], col[None], np.array([0.6, 0.6, 0.6])[None])
        shade = np.where((st == 2)[:, None], np.array([0.2, 0.4, 1.0])[None], shade)
        border = e["ext"] & ~ndimage.binary_erosion(e["ext"])
        shade = np.where(border[gi, gj][:, None], 0.25 * col[None], shade)
        m = np.zeros((len(X3), len(props)), np.float32)
        m[:, [Pi["x"], Pi["y"], Pi["z"]]] = s * X3 @ Rt.T + tt
        for j in range(3):
            m[:, Pi[f"f_dc_{j}"]] = (shade[:, j] - 0.5) / 0.28209
        m[:, Pi["scale_0"]] = m[:, Pi["scale_1"]] = np.log(0.5 * cell * s)
        m[:, Pi["scale_2"]] = np.log(0.02 * cell * s)
        qq = rot_to_quat(Rt @ np.stack([e["u"], e["v"], e["n"]], 1))
        for j in range(4):
            m[:, Pi[f"rot_{j}"]] = qq[j]
        m[:, Pi["opacity"]] = logit(0.95)
        rows.append(m)
        f = m.copy()
        f[:, Pi["opacity"]] = logit(np.where(st == 2, 0.35, 0.15))
        faint.append(f)
        rec.update({f"e{k}_{nm}": e[nm] for nm in ("n", "c", "u", "v", "lo", "ext", "state", "poly")})
    upt = Rt @ up

    def write(path, body):
        lines = [f"element vertex {len(body)}\n" if l.startswith("element vertex") else l
                 for l in head.splitlines(keepends=True) if not l.startswith("comment spirula_up")]
        lines.insert(2, "comment spirula_up %.6f %.6f %.6f\n" % tuple(upt / np.linalg.norm(upt)))
        open(path, "wb").write("".join(lines).encode("latin-1") + body.astype("<f4").tobytes())

    write(out / "planes.ply", np.vstack(rows))
    write(out / (plys[0].stem + "_planes.ply"), np.vstack([sa, np.vstack(faint)]))
    np.savez_compressed(out / "planes.npz", cell=cell, H=H, up=up,
                        creases=np.array([np.r_[i, j, p, q2] for i, j, p, q2 in creases_]).reshape(-1, 8),
                        **rec)
    for f in ("background.webp", "scene_transform.json"):
        if (run / f).exists():
            (out / f).write_bytes((run / f).read_bytes())
    picture(elems, creases_, cell, E, up, H, out / "planes.png")
    print("wrote", out)


def picture(elems, creases_, cell, E, up, H, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(elems)
    cols = 4
    rows = 1 + (k + cols - 1) // cols
    fig = plt.figure(figsize=(5 * cols, 4 * rows))
    ax = fig.add_subplot(rows, 1, 1)
    cmap = {-1: (1, 1, 1), 0: (0.6, 0.6, 0.6), 1: (0.95, 0.8, 0.5), 2: (0.2, 0.4, 1.0)}
    for i, e in enumerate(elems):
        gi, gj = np.nonzero(e["ext"])
        X3 = e["c"] + ((gi + 0.5) * cell + e["lo"][0])[:, None] * e["u"] + \
            ((gj + 0.5) * cell + e["lo"][1])[:, None] * e["v"]
        g = X3 @ E.T
        level = abs(e["n"] @ up) > 0.7
        ax.plot(g[:, 0], g[:, 1], ",", color=plt.cm.tab20(i % 20), alpha=0.3 if level else 1)
        m = g.mean(0)
        ax.annotate(str(i), m[:2], fontsize=12, color="k" if not level else "grey")
    for i, j, p, q in creases_:
        a_, b_ = p @ E.T, q @ E.T
        ax.plot([a_[0], b_[0]], [a_[1], b_[1]], "k-", lw=1.5)
    ax.set_aspect("equal")
    ax.set_title("elements from above (numbers), creases black")
    for i, e in enumerate(elems):
        a2 = fig.add_subplot(rows, cols, cols + 1 + i)
        img = np.array([[cmap[int(v)] for v in row] for row in e["state"]])
        a2.imshow(img.transpose(1, 0, 2), origin="lower", aspect="equal")
        tilt = np.degrees(np.arccos(min(1, abs(e["n"] @ up))))
        a2.set_title(f"element {i}: {tilt:.0f} deg from level; yellow solid, blue open, grey unknown",
                     fontsize=7)
        a2.set_xticks([])
        a2.set_yticks([])
    plt.tight_layout()
    plt.savefig(path, dpi=60)


if __name__ == "__main__":
    main()
