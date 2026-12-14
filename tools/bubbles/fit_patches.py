#!/usr/bin/env python3
"""Fit planar patches where the photos give good evidence of a flat surface.

    python tools/bubbles/fit_patches.py SPARSE_DIR RUN_DIR OUT_DIR

Points seen unhidden by at least --min-obs photos over --span degrees are
searched for planes: three neighbours propose one, scored by the points
within --tau point spacings of it whose normals are within --normal degrees,
as tie points on plain walls scatter. The best plane is refitted, split into
pieces linked within --link times its points' own spacing, and its points leave the search; it
stops after --misses planes give no piece. Each patch of at least
--min-points gets a grid of cells --cell own spacings wide over its outline (its
points' cells, closed over --close cells, holes filled), and each cell its
evidence: the photos that see its centre unhidden. OUT_DIR gets patches.npz,
patches.ply (a flat splat per cell, a colour per patch, dimmer where the
evidence is weak), the same added to RUN_DIR's model, and the run's sky and
scene transform, so both open in the web viewer. Needs numpy and scipy.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hole_map import read_splats  # noqa: E402
from view_support import intrinsics, zbuffer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sfm"))
from colmap_io import qvec2rotmat, read_cameras, read_images, read_points3D  # noqa: E402


class Photos:
    def __init__(self, sparse, occluders, grid=96, tol=0.05, radii=None, max_cells=8, only=None):
        sparse = Path(sparse)
        cams = read_cameras(sparse / "cameras.bin")
        imgs = list(read_images(sparse / "images.bin", with_points=False).values())
        if only is not None:
            imgs = [imgs[i] for i in only]
        self.R = np.array([qvec2rotmat(i["qvec"]) for i in imgs])
        self.t = np.array([i["tvec"] for i in imgs])
        self.C = -np.einsum("kji,kj->ki", self.R, self.t)
        self.cams = [cams[i["camera_id"]] for i in imgs]
        self.grid, self.tol = grid, tol
        self.zb = [None] * len(imgs)
        for j in range(len(imgs)):
            inside, c, z, shape = self._project(j, occluders)
            zb = zbuffer(c[inside], z[inside], shape)
            if radii is not None:
                # Splats mark every cell their footprint covers, not just the centre's.
                fx = intrinsics(self.cams[j])[0]
                cell = max(self.cams[j]["width"], self.cams[j]["height"]) / grid
                rc = np.minimum(fx * radii / np.maximum(z, 1e-9) / cell, max_cells)
                big = inside & (rc >= 1)
                cb, zbig, rb = c[big], z[big], rc[big]
                row, col = cb // shape[1], cb % shape[1]
                m = int(np.ceil(rb.max())) if len(rb) else 0
                for dy in range(-m, m + 1):
                    for dx in range(-m, m + 1):
                        k = dx * dx + dy * dy <= rb * rb
                        r2, c2 = row[k] + dy, col[k] + dx
                        ok = (r2 >= 0) & (r2 < shape[0]) & (c2 >= 0) & (c2 < shape[1])
                        np.minimum.at(zb, r2[ok] * shape[1] + c2[ok], zbig[k][ok])
            self.zb[j] = zb

    def _project(self, j, P):
        cam = self.cams[j]
        fx, fy, cx, cy = intrinsics(cam)
        W, H = cam["width"], cam["height"]
        cell = max(W, H) / self.grid
        shape = (int(np.ceil(H / cell)), int(np.ceil(W / cell)))
        q = P @ self.R[j].T + self.t[j]
        z = q[:, 2]
        u = fx * q[:, 0] / np.maximum(z, 1e-9) + cx
        v = fy * q[:, 1] / np.maximum(z, 1e-9) + cy
        inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        c = (v / cell).astype(np.int64).clip(0, shape[0] - 1) * shape[1] + \
            (u / cell).astype(np.int64).clip(0, shape[1] - 1)
        return inside, c, z, shape

    def observers(self, P):
        """Photos that see each point unhidden, as a boolean matrix."""
        M = np.zeros((len(P), len(self.zb)), bool)
        for j in range(len(self.zb)):
            inside, c, z, _ = self._project(j, P)
            M[:, j] = inside & (z <= self.zb[j][c] * (1 + self.tol))
        return M

    def span(self, P, M, chunk=20000):
        """Twice the widest angle between an observer's ray and their mean, degrees."""
        out = np.zeros(len(P))
        for i in range(0, len(P), chunk):
            r = P[i : i + chunk, None] - self.C[None]
            r /= np.linalg.norm(r, axis=2, keepdims=True)
            m = M[i : i + chunk]
            mean = (r * m[..., None]).sum(1)
            mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
            cosv = np.where(m, np.einsum("nkd,nd->nk", r, mean), 1.0)
            out[i : i + chunk] = 2 * np.degrees(np.arccos(np.clip(cosv.min(1), -1, 1)))
        return out


def plane_fit(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[2], vt[0], vt[1]


def rot_to_quat(Rm):
    """wxyz of a rotation whose columns are the splat's axes."""
    m = Rm
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                         (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = np.empty(4)
    q[0] = (m[k, j] - m[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (m[j, i] + m[i, j]) / s
    q[1 + k] = (m[k, i] + m[i, k]) / s
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sparse")
    ap.add_argument("run", help="run folder: a splat .ply and scene_transform.json")
    ap.add_argument("out")
    ap.add_argument("--min-obs", type=int, default=2)
    ap.add_argument("--span", type=float, default=5.0)
    ap.add_argument("--k", type=int, default=64, help="neighbours for normals and sampling")
    ap.add_argument("--tau", type=float, default=2.0, help="plane tolerance, point spacings")
    ap.add_argument("--normal", type=float, default=25.0)
    ap.add_argument("--link", type=float, default=3.0,
                    help="piece links, in the plane's own spacing (4th-neighbour distance)")
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--misses", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-points", type=int, default=150)
    ap.add_argument("--cell", type=float, default=1.0)
    ap.add_argument("--close", type=int, default=3)
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)

    pts = read_points3D(Path(a.sparse) / "points3D.bin")
    X = pts["xyz"][pts["track_len"] >= 2]
    photos = Photos(a.sparse, X)
    M = photos.observers(X)
    seen = (M.sum(1) >= a.min_obs) & (photos.span(X, M) >= a.span)

    tree = cKDTree(X)
    dk, ik = tree.query(X, a.k + 1)
    N = X[ik[:, 1:]] - X[ik[:, 1:]].mean(1, keepdims=True)
    nrm = np.linalg.eigh(np.einsum("nki,nkj->nij", N, N))[1][:, :, 0]
    spacing = float(np.median(dk[:, 1]))
    tau = a.tau * spacing
    cos_n = np.cos(np.radians(a.normal))
    rng = np.random.default_rng(a.seed)

    patches, free, misses = [], seen.copy(), 0
    while misses < a.misses and free.sum() >= a.min_points:
        idx = np.flatnonzero(free)
        best = (0, None)
        for _ in range(a.samples):
            i = rng.choice(idx)
            j, k = rng.choice(ik[i, 1:], 2, replace=False)
            n = np.cross(X[j] - X[i], X[k] - X[i])
            if np.linalg.norm(n) < 1e-12:
                continue
            n /= np.linalg.norm(n)
            inl = (np.abs((X[idx] - X[i]) @ n) <= tau) & (np.abs(nrm[idx] @ n) >= cos_n)
            if inl.sum() > best[0]:
                best = (inl.sum(), idx[inl])
        if best[1] is None or best[0] < a.min_points:
            break
        c, n, _, _ = plane_fit(X[best[1]])
        inl = idx[(np.abs((X[idx] - c) @ n) <= tau) & (np.abs(nrm[idx] @ n) >= cos_n)]
        # Split the plane's points into connected pieces.
        pt = cKDTree(X[inl])
        local = float(np.median(pt.query(X[inl], 5)[0][:, -1]))  # this plane's own spacing
        pairs = pt.query_pairs(a.link * local, output_type="ndarray")
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(inl), len(inl)))
        ncomp, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab, minlength=ncomp)
        kept = 0
        for cpt in np.flatnonzero(sizes >= a.min_points):
            patches.append(inl[lab == cpt])
            kept += 1
        free[inl] = False  # tried; pieces too small stay out of later planes too
        misses = 0 if kept else misses + 1
    held = sum(len(p) for p in patches)
    print(f"{len(X)} points, {seen.mean():.0%} well seen; spacing {spacing:.3g}; "
          f"{len(patches)} patches hold {held} points ({held / seen.sum():.0%})")

    # A cell grid over each patch's outline, and each cell's evidence.
    recs, centres = [], []
    for pi, idx in enumerate(patches):
        c, n, u, v = plane_fit(X[idx])
        cs = a.cell * float(np.median(cKDTree(X[idx]).query(X[idx], 5)[0][:, -1]))
        ab = np.stack([(X[idx] - c) @ u, (X[idx] - c) @ v], 1)
        lo = ab.min(0) - (a.close + 1) * cs
        shape = np.ceil((ab.max(0) + (a.close + 1) * cs - lo) / cs).astype(int)
        occ = np.zeros(shape, bool)
        ij = ((ab - lo) / cs).astype(int)
        occ[ij[:, 0], ij[:, 1]] = True
        st = ndimage.generate_binary_structure(2, 1)
        mask = ndimage.binary_fill_holes(ndimage.binary_closing(occ, st, a.close))
        gi, gj = np.nonzero(mask)
        P = c + np.outer(lo[0] + (gi + 0.5) * cs, u) + np.outer(lo[1] + (gj + 0.5) * cs, v)
        recs.append(dict(c=c, n=n, u=u, v=v, cs=cs, lo=lo, shape=shape, gi=gi, gj=gj,
                         npts=len(idx), rms=float(np.sqrt((((X[idx] - c) @ n) ** 2).mean()))))
        centres.append(P)
    allP = np.vstack(centres)
    Mc = photos.observers(allP)
    ev_ok = (Mc.sum(1) >= a.min_obs) & (photos.span(allP, Mc) >= a.span)
    k0 = 0
    for r, P in zip(recs, centres):
        r["P"], r["ok"], r["nobs"] = P, ev_ok[k0 : k0 + len(P)], Mc[k0 : k0 + len(P)].sum(1)
        k0 += len(P)
    area = np.array([len(r["P"]) * r["cs"] ** 2 for r in recs])
    order = np.argsort(-area)
    print(f"{len(allP)} cells, {ev_ok.mean():.0%} with good evidence; largest patches (area, "
          "points, rms off-plane / spacing, normal):")
    for pi in order[:12]:
        r = recs[pi]
        print(f"  {area[pi]:8.3g}  {r['npts']:6d}  {r['rms'] / spacing:5.2f}  "
              f"({r['n'][0]:+.2f}, {r['n'][1]:+.2f}, {r['n'][2]:+.2f})")

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "patches.npz", **{
        f"p{i}_{k}": np.asarray(r[k]) for i, r in enumerate(recs)
        for k in ("c", "n", "u", "v", "cs", "lo", "shape", "gi", "gj", "ok", "nobs")})

    # A flat splat per cell, in the run's frame.
    st = json.load(open(run / "scene_transform.json"))["train_from_world"]
    s, Rt, tt = st["scale"], np.array(st["rotation"]["matrix_3x3"]), np.array(st["translation"])
    plys = [p for p in run.glob("*.ply") if not p.stem.endswith(("_classes", "_holes"))]
    head, props, sa = read_splats(plys[0])
    Pi = {k: i for i, k in enumerate(props)}
    rng = np.random.default_rng(3)
    rows = []
    for r in recs:
        col = rng.uniform(0.2, 1.0, 3)
        m = np.zeros((len(r["P"]), len(props)), np.float32)
        m[:, [Pi["x"], Pi["y"], Pi["z"]]] = s * r["P"] @ Rt.T + tt
        shade = np.where(r["ok"], 1.0, 0.35)[:, None] * col[None]
        for j in range(3):
            m[:, Pi[f"f_dc_{j}"]] = (shade[:, j] - 0.5) / 0.28209
        m[:, Pi["opacity"]] = np.where(r["ok"], 3.0, 0.0)
        m[:, Pi["scale_0"]] = m[:, Pi["scale_1"]] = np.log(0.5 * r["cs"] * s)
        m[:, Pi["scale_2"]] = np.log(0.02 * r["cs"] * s)
        q = rot_to_quat(Rt @ np.stack([r["u"], r["v"], r["n"]], 1))
        for j in range(4):
            m[:, Pi[f"rot_{j}"]] = q[j]
        rows.append(m)
    marks = np.vstack(rows)

    def write(path, body):
        lines = [f"element vertex {len(body)}\n" if l.startswith("element vertex") else l
                 for l in head.splitlines(keepends=True)]
        open(path, "wb").write("".join(lines).encode("latin-1") + body.astype("<f4").tobytes())

    write(out / "patches.ply", marks)
    write(out / (plys[0].stem + "_patches.ply"), np.vstack([sa, marks]))
    for f in ("background.webp", "scene_transform.json"):
        if (run / f).exists():
            shutil.copy(run / f, out / f)
    print(f"wrote {len(marks)} cell splats to {out}")


if __name__ == "__main__":
    main()
