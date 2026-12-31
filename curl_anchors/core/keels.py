#!/usr/bin/env python3
"""Lowest lines of smooth undersides ("keels"): a lying cylinder, a capsule, a ball, a round-bellied
beam. They start in the air like any overhang, but have no edge for seam_lines to run a seam along.

The underside seen from the bed is a height field (the lowest surface over every point of the bed); undersides
behind it, over a ledge or over the foot of the part, get a field of their own. In a window around every cell a quadric is
fitted to it; a keel runs where the underside rises to both sides across the line and the line itself
lies within `max_tilt` of the horizontal, as the near-horizontal ledges of seam_lines. Windows of several
sizes: a facet of a coarse cylinder is flat in a small one. A ball has a lowest point instead of a line:
it gets a short line through it."""
import numpy as np

WINDOWS = (1.5, 3.0, 6.0)   # radius of the fit, mm
RISE = 0.1                  # the underside has to rise by half a layer from the keel to the rim of the window


def height_field(mesh, c, faces=None, count=None):
    """Lowest surface over each cell: (heights (nan: nothing), its triangle, origin of the cell centres).
    faces: only these. count: filled with the cells under every face, seen or not."""
    lo = mesh.bounds[0][:2] + c / 2; n = np.maximum(np.ceil((mesh.bounds[1][:2] - mesh.bounds[0][:2]) / c).astype(int), 1)
    Z = np.full(n, np.inf); F = np.full(n, -1)
    N = mesh.face_normals; T = mesh.triangles
    for k in np.nonzero(N[:, 2] < -1e-3)[0] if faces is None else faces:
        t = T[k]; q = (t[:, :2] - lo) / c
        i0, j0 = np.maximum(np.ceil(q.min(0) - 1e-6).astype(int), 0); i1, j1 = np.minimum(np.floor(q.max(0) + 1e-6).astype(int), n - 1)
        if i0 > i1 or j0 > j1:
            continue
        x = np.arange(i0, i1 + 1)[:, None]; y = np.arange(j0, j1 + 1)[None, :]
        inside = True
        for a, b in ((0, 1), (1, 2), (2, 0)):       # a face looking down goes clockwise seen from above
            e = q[b] - q[a]
            inside = inside & (e[0] * (y - q[a, 1]) - e[1] * (x - q[a, 0]) <= 1e-6 * (1 + np.abs(e).sum()))
        z = t[0, 2] - (N[k, 0] * (x * c + lo[0] - t[0, 0]) + N[k, 1] * (y * c + lo[1] - t[0, 1])) / N[k, 2]
        z = np.clip(z, t[:, 2].min(), t[:, 2].max())
        if count is not None:
            count[k] = inside.sum()
        Zs, Fs = Z[i0:i1 + 1, j0:j1 + 1], F[i0:i1 + 1, j0:j1 + 1]
        m = inside & (z < Zs); Zs[m] = np.broadcast_to(z, Zs.shape)[m]; Fs[m] = k
    Z[~np.isfinite(Z)] = np.nan
    return Z, F, lo


def _surfaces(Z, ok, c, max_step=1.5):
    """Labels of the cells `ok`: neighbours of one surface differ by a slope, not by a step."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ids = -np.ones(Z.shape, int); ids[ok] = np.arange(ok.sum()); a, b = [], []
    for s0, s1 in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                   ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
        m = ok[s0] & ok[s1] & (np.abs(np.where(ok, Z, 0)[s0] - np.where(ok, Z, 0)[s1]) <= max_step * c)
        a.append(ids[s0][m]); b.append(ids[s1][m])
    a, b = np.concatenate(a), np.concatenate(b); n = int(ok.sum())
    lab = -np.ones(Z.shape, int)
    lab[ok] = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
    return lab


def _fit(Z, m, c, r):
    """Quadric z = q0 + q1 x + q2 y + (q3 x^2)/2 + q4 xy + (q5 y^2)/2 around every cell of the mask m."""
    from scipy.signal import fftconvolve
    k = int(np.ceil(r / c)); d = np.arange(-k, k + 1) * c; X, Y = np.meshgrid(d, d, indexing="ij")
    w = np.clip((r + c / 2 - np.hypot(X, Y)) / c, 0, 1)
    B = [np.ones_like(X), X, Y, X * X / 2, X * Y, Y * Y / 2]
    conv = lambda f, g: fftconvolve(f, g[::-1, ::-1], mode="same")[m]      # correlation: offsets from the cell
    M = m.astype(float); z0 = Z[m].mean(); zf = np.where(m, Z - z0, 0.0)
    A = np.empty((int(m.sum()), 6, 6)); R = np.empty((len(A), 6))
    for i in range(6):
        R[:, i] = conv(zf, w * B[i])
        for j in range(i, 6):
            A[:, i, j] = A[:, j, i] = conv(M, w * B[i] * B[j])
    share = A[:, 0, 0] / w.sum()
    s = np.array([1, r, r, r * r, r * r, r * r]); A = A / s[:, None] / s[None, :] / w.sum(); R = R / s / w.sum()
    q = np.linalg.solve(A + 1e-6 * np.eye(6), R[..., None])[..., 0] / s
    return q, share


def keels(mesh, lines=(), min_h=1.0, max_tilt=30.0, cell=0.4, near=2.5, deep=8):
    """Keels of the part (bed at z=0) as [dict(kind="keel", pts=...)]; what already runs along one of
    `lines` (within `near` mm on most of its length) is left out."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    span = float((mesh.bounds[1] - mesh.bounds[0])[:2].max()); c = max(cell, span / 700); n = len(mesh.faces)
    down = mesh.face_normals[:, 2] < -1e-3; high = mesh.triangles[:, :, 2].max(1) > min_h
    A = np.asarray(mesh.face_adjacency); A = A[down[A[:, 0]] & down[A[:, 1]]]
    lab = connected_components(coo_matrix((np.ones(len(A)), (A[:, 0], A[:, 1])), shape=(n, n)), directed=False)[1]
    faces = np.nonzero(down)[0]; lines = list(lines); out = []
    for _ in range(deep):
        count = np.zeros(n, int); field = height_field(mesh, c, faces, count)
        got = _keels(mesh, field, c, lines, min_h, max_tilt, near); out += got; lines += [q["pts"] for q in got]
        # undersides partly or wholly behind another one
        hid = np.bincount(lab, count - np.bincount(field[1][field[1] >= 0], minlength=n)); use = np.zeros(n, bool); use[faces] = True
        again = np.nonzero(use & (hid * c * c >= 1.0)[lab] & (np.bincount(lab, high)[lab] > 0))[0]
        if not len(again) or len(again) == len(faces):
            break
        faces = again
    return out


def _keels(mesh, field, c, lines, min_h, max_tilt, near):
    from scipy.ndimage import uniform_filter
    Z, F, lo = field
    N = mesh.face_normals
    ok = np.isfinite(Z) & (F >= 0); ok[ok] &= (N[F[ok], 2] < -np.cos(np.radians(50.0))) & (Z[ok] > min_h)
    if not ok.any():
        return []
    lab = _surfaces(Z, ok, c); out = []; seen = np.zeros((0, 2)); slope = np.tan(np.radians(max_tilt))
    held = _along(lines, near)
    size = np.bincount(lab[ok])

    def on(xy, ij):
        """Point of the surface over xy (the plane of the triangle of its cell)."""
        t = mesh.triangles[F[ij]]; n = N[F[ij]]
        return np.array([*xy, np.clip(t[0, 2] - (n[:2] @ (xy - t[0, :2])) / n[2], t[:, 2].min(), t[:, 2].max())])

    for k in np.nonzero(size * c * c >= 1.0)[0]:
        I, J = np.nonzero(lab == k); pad = int(np.ceil(WINDOWS[-1] / c)) + 1
        i0, j0 = max(I.min() - pad, 0), max(J.min() - pad, 0)
        m = lab[i0:I.max() + pad + 1, j0:J.max() + pad + 1] == k; z = Z[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
        org = lo + np.array([i0, j0]) * c; at = -np.ones(m.shape, int); at[m] = np.arange(m.sum()); P = org + np.argwhere(m) * c
        for r in WINDOWS:
            q, share = _fit(z, m, c, r)
            H = np.stack([np.stack([q[:, 3], q[:, 4]], -1), np.stack([q[:, 4], q[:, 5]], -1)], -2)
            ew, ev = np.linalg.eigh(H); k1, k2 = ew[:, 1], ew[:, 0]; e1, e2 = ev[:, :, 1], ev[:, :, 0]; g = q[:, 1:3]
            t = -(g * e1).sum(1) / np.where(np.abs(k1) > 1e-9, k1, 1e-9); along = np.abs((g * e2).sum(1))
            bent = (k1 * r * r / 2 >= RISE) & (share > 0.4)
            # the quadric only extrapolates where the surface ends: it has to rise on both sides for real
            for sgn in (-1, 1):
                far = np.zeros(len(P))
                for s in np.arange(c, r + 1e-9, c):
                    ij = np.rint((P + sgn * s * e1 - org) / c).astype(int)
                    ins = (ij >= 0).all(1) & (ij < m.shape).all(1); ij[~ins] = 0
                    ins &= at[ij[:, 0], ij[:, 1]] >= 0
                    far = np.maximum(far, np.where(ins, z[ij[:, 0], ij[:, 1]] - sgn * s * (g * e1).sum(1) - z[m], 0))
                bent &= far >= 0.7 * RISE
            line = bent & (k2 <= 0.5 * k1) & (along <= slope)

            def cell_of(p):
                i, j = np.rint((p - org) / c).astype(int)
                return int(at[i, j]) if 0 <= i < m.shape[0] and 0 <= j < m.shape[1] else -1

            def put(path):
                nonlocal seen
                xyz = np.array([on(p, (i0 + int(round((p[0] - org[0]) / c)), j0 + int(round((p[1] - org[1]) / c)))) for p in path])
                seen = np.vstack([seen, _dense(xyz, c)[:, :2]]); L = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
                if L < 2.9 or held(xyz) > 0.6:
                    return
                out.append(dict(kind="keel", pts=np.round(xyz, 3).tolist(), window=r))

            def walk(p, d):
                path = []
                for _ in range(20000):
                    p = p + d * c; i = cell_of(p)
                    if i < 0 or not line[i]:
                        break
                    v = p - P[i]; s = -((g[i] + H[i] @ v) @ e1[i]) / k1[i]
                    if abs(s) > r / 2:
                        break
                    p = p + s * e1[i]
                    if cell_of(p) < 0:
                        break
                    e = e2[i] * np.sign(e2[i] @ d)
                    if e @ d < 0.7:
                        break
                    d = e; path.append(p)
                    if len(path) > 8 and np.linalg.norm(p - start) < 1.2 * c:      # a ring closed
                        path.append(start); return path, True
                return path, False

            free = max(r * 0.75, 2 * c)
            # on a cone or a bowl every generator is such a line: a keel is one with none beside it
            mark = np.zeros(m.shape); mark[m] = line & (np.abs(t) <= 0.75 * c); w = 2 * int(np.ceil(2.0 / c)) + 1
            crowd = uniform_filter(mark, w, mode="constant") / np.maximum(uniform_filter(m.astype(float), w, mode="constant"), 1e-9)
            line &= crowd[m] < 0.6
            for i in np.nonzero(line & (np.abs(t) <= 0.75 * c))[0][np.argsort(np.abs(t[line & (np.abs(t) <= 0.75 * c)]))]:
                start = P[i] + t[i] * e1[i]
                if cell_of(start) < 0 or (len(seen) and np.hypot(*(seen - start).T).min() < free):
                    continue
                a, ring = walk(start, e2[i])
                b = [] if ring else walk(start, -e2[i])[0]
                if len(a) + len(b) > 1:
                    put(b[::-1] + [start] + a)
            # a lowest point: the offset to the vertex of the quadric is within the cell both ways
            ball = bent & (k2 > 0.5 * k1); t2 = -(g * e2).sum(1) / np.where(k2 > 1e-9, k2, 1e-9)
            pts = np.nonzero(ball & (np.hypot(t, t2) <= 0.75 * c))[0]
            for i in pts[np.argsort(np.hypot(t[pts], t2[pts]))]:
                p = P[i] + t[i] * e1[i] + t2[i] * e2[i]; half = max(1.5, 0.25 / k1[i])
                if len(seen) and np.hypot(*(seen - p).T).min() < max(free, half):
                    continue
                put([q_ for s in np.arange(-half, half + 1e-9, half / 6) for q_ in [p + s * e2[i]] if cell_of(q_) >= 0] or [p])
    return out


def rims(mesh, lines=(), min_h=1.0, near=2.5, sharp=15.0, wide=2.5):
    """Rims of flat undersides that hang in the air and round off upwards (a tray, a disc with a rounded edge):
    too wide for a keel, and the rounding has no sharp edge to run a seam along. The line is the border of the
    flat, the first thing printed in the air there. Same result and `lines` as keels()."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from seam_lines import _join
    m = mesh.copy(); m.merge_vertices()
    N = m.face_normals; T = m.triangles
    flat = (N[:, 2] < -0.9995) & (T[:, :, 2].min(1) > min_h)
    if not flat.any():
        return []
    A = m.face_adjacency; both = flat[A[:, 0]] & flat[A[:, 1]]; n = len(N)
    lab = connected_components(coo_matrix((np.ones(both.sum()), A[both].T), shape=(n, n)), directed=False)[1]
    one = flat[A[:, 0]] != flat[A[:, 1]]
    ins = np.where(flat[A[one, 0]], A[one, 0], A[one, 1]); outs = np.where(flat[A[one, 0]], A[one, 1], A[one, 0])
    E = m.face_adjacency_edges[one]
    soft = (N[outs, 2] < -0.1) & (m.face_adjacency_angles[one] < np.radians(sharp)) & m.face_adjacency_convex[one]
    held = _along(lines, near)
    out = []
    for k in np.unique(lab[ins[soft]]):
        face = unary_union([Polygon(t[:, :2]).buffer(1e-4) for t in T[lab == k]])
        if face.buffer(-wide).is_empty:
            continue
        for q in _join([m.vertices[e] for e in E[soft & (lab[ins] == k)]]):
            q = np.asarray(q, float)
            if len(q) < 2 or np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < 2.9:
                continue
            if held(q) > 0.6:
                continue
            out.append(dict(kind="rim", pts=np.round(q, 3).tolist()))
    return out


def _along(lines, near):
    """share(q): how much of the line q has one of `lines` within `near` mm that runs the way q does; one that only
    crosses it holds a point of it."""
    from scipy.spatial import cKDTree
    way = lambda d: (lambda t: t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None])(np.gradient(d, axis=0))
    ds = [_dense(np.asarray(q, float), 0.5) for q in lines if len(q) > 1]
    if not ds:
        return lambda q: 0.0
    T = np.vstack([way(d) for d in ds]); tree = cKDTree(np.vstack(ds))

    def share(q):
        d = _dense(np.asarray(q, float), 0.5); t = way(d)
        return float(np.mean([bool(len(i)) and np.abs(T[i] @ u).max() > 0.7 for i, u in zip(tree.query_ball_point(d, near), t)]))
    return share


def _dense(q, step):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, L[-1], max(2, int(L[-1] / step) + 1))
    return np.column_stack([np.interp(t, L, q[:, k]) for k in range(q.shape[1])])
