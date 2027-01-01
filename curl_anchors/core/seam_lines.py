#!/usr/bin/env python3
"""Seam line detection (seam = where an anchor will attach to the part).

Draft rule: a seam runs along sharp edges (dihedral > 15 deg) that border a downward-facing
surface (overhang, chamfer, fillet, round end) and where the shrink model predicts lift >= T.
Only convex edges: a re-entrant (concave) edge is an inner corner, not a seam. An anchor holds a
slope from its base along its length, so a seam runs on rising edges (slope >= flat_deg); a flat
edge is a seam only under a near-horizontal overhang (face normal z <= steep_nz: cantilever,
wing). A long flat edge of a moderate slope is held by intermediate seams (`anchors`), and so is a
nearly flat slope (5-30 deg) that rises from the bed: its edge anchor comes only with the last layers. Edges lying on the bed (both ends z < zbed) are not seams. Consecutive accepted segments of one
edge chain merge into one polyline."""
import numpy as np
from scipy.spatial import cKDTree
import edge_chains


def _reach_bed(P, ok, geo, zbed):
    """A seam ends on the bed: where an accepted run continues down the same edge (geometry
    fits, lift is just below T near the bed), extend it while the edge descends; keep the
    extension only if it reaches the bed."""
    n = len(ok)
    for step in (-1, 1):
        for i in range(n):
            if not ok[i] or not (0 <= i + step < n) or ok[i + step]:
                continue
            k, ext = i + step, []
            while 0 <= k < n and geo[k] and not ok[k]:
                lo, hi = (P[k], P[k + 1]) if step == 1 else (P[k + 1], P[k])
                if hi[2] >= lo[2] - 1e-6:
                    break
                ext.append(k)
                if hi[2] < zbed:
                    for e in ext:
                        ok[e] = True
                    break
                k += step


def hangs(n1, n2, d):
    """An edge flatter than 30 deg both faces rise from (straight down lies between their normals): the print starts
    there in the air, all along a level edge, from its low end along a tilted one."""
    h = np.array([-d[1], d[0]]) / max(np.hypot(d[0], d[1]), 1e-12); a, b = n1[:2] @ h, n2[:2] @ h
    return abs(d[2]) < 0.5 * np.linalg.norm(d) and a * b < -1e-4 and n1[2] * abs(b) + n2[2] * abs(a) < -1e-3


FREE = dict(rise=45.0, length=5.0)
CORNER = dict(steep=70.0, base=3.0, out=1.5, length=5.0, flat=45.0, high=8.0)


def _corners(P, geo, lifts, z=CORNER):
    """Segments of an edge that rises from the base (its low end within `base` mm of the bed) no steeper than `steep`
    degrees, gets `out` mm out in plan and is `length` mm long. The shrink model (2026-12-31, bodies that widen upwards): such an edge lifts
    0.17 mm at 45 degrees and 0.11 at 70, over the 0.085 that asks for an anchor, though no layer hangs there for the
    slicer; the middle of the faces beside it lifts 0.05-0.07 and needs none.
    One flatter than `flat` degrees lifts as much from higher up: `high` mm (head 15, 2027-01-01: two edges at 42 degrees that
    start at 3.8 and 4.2 mm had none, the ring beside them kept them out of the overhangs).
    Where the overhang (`lifts`, by segment) already marks half of the edge, it stays as marked."""
    n = len(geo); ok = [False] * n; i = 0
    while i < n:
        j = i
        while j < n and geo[j]:
            j += 1
        if j > i:
            lo, hi = sorted((P[i], P[j]), key=lambda q: q[2]); d = np.linalg.norm((hi - lo)[:2])
            rise = np.degrees(np.arctan2(hi[2] - lo[2], d))
            if lo[2] <= (z["high"] if rise <= z["flat"] else z["base"]) and d >= z["out"] and np.linalg.norm(hi - lo) >= z["length"] and 2 * sum(map(bool, lifts[i:j])) < j - i and rise <= z["steep"]:
                ok[i:j] = [True] * (j - i)
        i = j + 1
    return ok


def seams(mesh, xyz, lift, T=0.085, a=0.75, zbed=0.05, down=-0.1, flat_deg=30.0, steep_nz=-0.866, min_h=1.0):
    """lift=None: geometry only (every edge the rule accepts, no shrink-model check)."""
    tree = cKDTree(xyz) if lift is not None else None
    out = []; all_chains = list(edge_chains.chains(mesh)); ends = []       # ends of the edges that start in the air
    for c in all_chains:
        P = np.asarray(c["pts"])
        ends += [q for i in range(len(P) - 1) if min(P[i, 2], P[i + 1, 2]) >= zbed and c["cx"][i]
                 and hangs(*(np.asarray(v) for v in c["fn"][i]), P[i + 1] - P[i]) for q in (P[i], P[i + 1])]
    ends = np.array(ends).reshape(-1, 3)
    for c in all_chains:
        P = np.asarray(c["pts"]); ok = []; geo = []; under = []
        for i in range(len(P) - 1):
            n1, n2 = (np.asarray(v) for v in c["fn"][i])
            dv = P[i + 1] - P[i]; rising = np.degrees(np.arctan2(abs(dv[2]), np.linalg.norm(dv[:2]))) >= flat_deg
            flat_face = min(n1[2], n2[2]) <= steep_nz  # near-horizontal overhang: its flat edges hold it
            flat_face = flat_face or hangs(n1, n2, dv)
            under.append(flat_face)
            g = c["cx"][i] and min(n1[2], n2[2]) <= down and max(P[i, 2], P[i + 1, 2]) >= zbed
            geo.append(g)  # geometry only: the run may be extended down to the bed along it
            if not (g and (rising or flat_face)):
                ok.append(False); continue
            if tree is None:
                ok.append(True); continue
            seg = np.linspace(P[i], P[i + 1], max(2, int(np.linalg.norm(P[i + 1] - P[i]) / (a / 2)) + 1))
            idx = tree.query_ball_point(seg, 1.2 * a)
            lv = [lift[j].max() for j in idx if j]
            ok.append(bool(lv) and max(lv) >= T)
        if tree is not None:
            d = np.diff(P, axis=0); rise = np.degrees(np.arctan2(np.abs(d[:, 2]), np.linalg.norm(d[:, :2], axis=1)))
            ok = [bool(x or y) for x, y in zip(ok, _corners(P, [bool(g and u >= flat_deg) for g, u in zip(geo, rise)], ok))]
        _reach_bed(P, ok, geo, zbed)
        i = 0
        while i < len(ok):
            if ok[i]:
                j = i
                while j + 1 < len(ok) and ok[j + 1]:
                    j += 1
                pts = P[i:j + 2]
                lo, hi = pts[pts[:, 2].argmin()], pts[pts[:, 2].argmax()]
                rise = np.degrees(np.arctan2(hi[2] - lo[2], np.linalg.norm((hi - lo)[:2]) + 1e-9)); run = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
                # a straight edge flatter than 45 deg curls up from its free end wherever it starts, in the air beside a wall too
                # (the prow of projects/anchor-check, 2027-01-01: one of its two mirrored edges was held, by a hair's breadth)
                free = rise < FREE["rise"] and run >= FREE["length"] and np.linalg.norm(hi - lo) > 0.99 * run
                if rise >= flat_deg:
                    # a vertical always starts at the base: the bed or material going down to it. A rounded
                    # underside that hangs (its bottom is near-horizontal) is a ledge: the anchor stands on the bed
                    if lo[2] > zbed + 0.5 and not free and not any(under[i:j + 1]) and not (np.linalg.norm(ends - lo, axis=1) < 0.1).any() and not mesh.contains(lo + np.array([[dx, dy, -0.3] for dx in (-0.5, 0, 0.5) for dy in (-0.5, 0, 0.5)])).any():
                        i = j + 1; continue
                    if hi[2] - lo[2] < min_h + 0.05:  # 1 mm and lower: too low
                        i = j + 1; continue  # too low an anchor: none
                out.append(dict(chain=c["id"], pts=np.round(pts, 3).tolist(),
                                len=round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 2)))
                i = j + 1
            else:
                i += 1
    return out


def _join(polys, nd=4):
    """Join polyline pieces that share end points into longest polylines."""
    from collections import defaultdict
    key = lambda p: tuple(np.round(p, nd))
    pcs = [np.asarray(q) for q in polys if len(q) > 1]
    at = defaultdict(list)
    for i, q in enumerate(pcs):
        at[key(q[0])].append(i); at[key(q[-1])].append(i)
    used = [False] * len(pcs); out = []
    for i in range(len(pcs)):
        if used[i]:
            continue
        used[i] = True; line = list(pcs[i])
        for side in (1, 0):
            while True:
                end = key(line[-1] if side else line[0])
                nxt = [j for j in at[end] if not used[j]]
                if not nxt:
                    break
                j = nxt[0]; used[j] = True; q = pcs[j]
                if key(q[0]) != end:
                    q = q[::-1]
                line = line + list(q[1:]) if side else list(q[::-1][:-1]) + line
        out.append(np.array(line))
    return out


BRIDGE = 5.0  # a face flatter than 30 deg prints as a bridge between the lines: the span that sags a layer at most
INTERVAL_MAX = 10.0  # intermediates: gaps between neighbouring lines shorter than 10 mm, evenly (user: 7-10 mm, no calculation)
LAMBDA_PER_DEPTH = 0.9  # decay length of a line restraint / overhang depth (anchor_spacing.py runs)


def spacing(f0, depth, T=0.07):
    """Largest gap between seam lines (mm) that keeps the middle below T.
    Between two lines held on the part the lift grows from 0 like f0*(1 - exp(-x/lam)) and the
    middle of a gap s is at x = s/2; lam ~ 0.9 * overhang depth (horizontal width of the
    downward face across the seam), fitted on chamfers 2/3/5 mm at 45 deg and 3 mm at 30 deg,
    part height 5..20 mm (no effect). f0 = lift of the face with no intermediate lines."""
    if f0 <= T:
        return None
    return -2 * LAMBDA_PER_DEPTH * depth * np.log(1 - T / f0)


def _round_corners(q, Lq, brk, min_turn=45.0, seg_turn=1.0, near=1.5):
    """Rounded corners of a base: it turns in plan by >= min_turn over several segments, with no
    edge (no seam foot) there. The middle of such a turn gets a line, as an edge would: a corner
    lifts most (a box chamfer has its seam on the corner edge, a rounded corner has no edge)."""
    d = np.diff(q[:, :2], axis=0); ln = np.linalg.norm(d, axis=1); ok = ln > 1e-6
    if ok.sum() < 3:
        return []
    th = np.unwrap(np.arctan2(d[ok, 1], d[ok, 0])); L2 = Lq[1:][ok]  # heading of a segment, its end
    dth = np.diff(th); at = L2[:-1]  # turn at the vertex between segments
    cur = (np.abs(dth) > np.radians(seg_turn)) & (np.abs(dth) < np.radians(20.0)); out = []; i = 0  # a sharp single turn is an edge
    while i < len(cur):
        if not cur[i]:
            i += 1; continue
        j = i
        while j + 1 < len(cur) and cur[j + 1] and np.sign(dth[j + 1]) == np.sign(dth[i]):
            j += 1
        tot = dth[i:j + 1].sum()
        if j > i and abs(tot) >= np.radians(min_turn):
            cum = np.abs(np.cumsum(dth[i:j + 1])); t = float(at[i + int(np.searchsorted(cum, abs(tot) / 2))])
            if not any(at[i] - near <= b <= at[j] + near for b in brk):
                out.append(t)
        i = j + 1
    return out


class _Surface:
    """trimesh's closest point on a mesh, one point at a time and with the same point. trimesh builds the search tree
    of all vertices again for every call, and a line takes a call per 0.15 mm."""

    def __init__(self, mesh):
        self.rtree = mesh.triangles_tree; self.tri = np.asarray(mesh.triangles); self.nrm = np.asarray(mesh.face_normals)
        self.tree = cKDTree(np.asarray(mesh.vertices)[mesh.referenced_vertices])

    def on_surface(self, pts):
        import trimesh
        P = np.asarray(pts, float)[0]; r = self.tree.query(P)[0] + trimesh.constants.tol.merge
        c = np.fromiter(self.rtree.intersection(np.r_[P - r, P + r]), int)
        q = trimesh.triangles.closest_point(self.tri[c], np.tile(P, (len(c), 1))); w = P - q; d = (w * w).sum(1)
        i = d.argsort()[:2] if len(d) > 1 else np.array([0, 0]); k = 0; m = trimesh.constants.tol.merge
        if np.ptp(d[i]) < m and (np.abs(d[i]) > m).all():         # on an edge: the face that looks at the point more
            k = int((self.nrm[c[i]] * w[i] / d[i][:, None] ** 0.5).sum(1).argmax())
        i = i[k:k + 1]
        return q[i], d[i] ** 0.5, c[i]


def _surface_line(pq, sub, Q, hd, h=0.12, flat_deg=25.0, nmax=3000, sign=1.0):
    """Line on the surface from base point Q up to the end of the incline: the line of steepest
    rise (lines of steepest rise never cross); where the surface is flatter than `flat_deg` the
    rise direction is undefined (a small tilt along the edge would pull the line lengthwise), so
    there it goes straight on (geodesic), starting across the base (`hd`, horizontal, into the
    surface). On the surface itself, not in a plane. Ends at the surface edge. sign=-1: the same line downwards."""
    c, d, t = pq.on_surface(Q[None]); p = c[0]; path = [p]; prev = hd / np.linalg.norm(hd)
    cz = np.cos(np.radians(flat_deg))
    for _ in range(nmax):
        n = pq.nrm[t[0]]
        g = sign * (np.array([0.0, 0.0, 1.0]) - n[2] * n)
        if abs(n[2]) > cz or np.linalg.norm(g) < 1e-6:
            g = prev - (prev @ n) * n
        ln = np.linalg.norm(g)
        if ln < 1e-9:
            break
        g /= ln
        if len(path) > 1 and g @ prev < -0.5:                     # over the crest of an arch the rise points back: this
            path = path[:int(np.argmax([sign * q[2] for q in path])) + 1] # is the end, or it goes to and fro over it
            break
        c, d, t = pq.on_surface((p + h * g)[None])
        if np.linalg.norm(c[0] - p) < 0.3 * h:
            break  # stuck at the boundary
        off = d[0] > 0.3 * h  # the step left the surface: this is its edge, do not slide along it
        prev = (c[0] - p) / np.linalg.norm(c[0] - p); p = c[0]; path.append(p)
        if off:
            break
    return np.array(path) if len(path) > 1 else None


def _between(pq, sub, pts, lines, gap, h, short=3.0, nmax=200):
    """Lines where the ones that rise from the base spread apart (a cone, a ball, a corner): through the point of
    `pts` farthest from every line, until all of them are nearer than 3/4 of `gap`. Such a line is the same line of
    steepest rise, only cut where it comes within half of the gap to its neighbours."""
    dens = lambda q: np.vstack([np.linspace(a_, b_, max(2, int(np.linalg.norm(b_ - a_) / 0.5) + 1)) for a_, b_ in zip(q[:-1], q[1:])])
    held = [dens(np.asarray(q, float)) for q in lines if len(q) > 1]; new = []
    if not held or not len(pts):
        return new
    d = cKDTree(np.vstack(held)).query(pts)[0]
    for _ in range(nmax):
        i = int(d.argmax()); P = pts[i]
        if d[i] < 0.75 * gap:
            break
        # where the surface is flat the line runs as the nearest ones do
        tan = np.zeros(3); near = sorted((np.linalg.norm(q - P, axis=1).min(), k) for k, q in enumerate(held))[:2]
        for _, k in near:
            q = held[k]; j = int(np.linalg.norm(q - P, axis=1).argmin()); t = q[min(j + 2, len(q) - 1)] - q[max(j - 2, 0)]
            t = t / max(np.linalg.norm(t), 1e-9); tan += t if not tan.any() or t @ tan > 0 else -t
        tan[2] = 0.0
        if np.linalg.norm(tan) < 1e-6:
            tan = np.array([1.0, 0.0, 0.0])
        up, dn = _surface_line(pq, sub, P, tan, h=h), _surface_line(pq, sub, P, -tan, h=h, sign=-1.0)
        q = np.vstack(([dn[:0:-1]] if dn is not None else []) + [up if up is not None else P[None]])
        c = int(np.linalg.norm(q - P, axis=1).argmin()); far = cKDTree(np.vstack(held)).query(q)[0] >= gap / 2
        a_ = c - int(np.argmin(np.r_[far[c::-1], False])) + 1; b_ = c + int(np.argmin(np.r_[far[c:], False]))
        q = q[max(a_, 0):b_]
        if len(q) > 2 and np.linalg.norm(np.diff(q, axis=0), axis=1).sum() >= short:
            new.append(q); held.append(q); d = np.minimum(d, cKDTree(q).query(pts)[0])
        d[np.linalg.norm(pts - P, axis=1) < gap / 4] = 0.0
    return new


def _fine(v, f, a, many=1_000_000):
    """Mesh with no edge longer than `a`: (vertices, faces, source face of each). Splitting a face in four, as trimesh
    does, turns the long slivers of a large flat part into tens of millions of faces (938 faces of a 190 x 482 mm part:
    20 million, the slice never ended); there the slivers are cut across."""
    import trimesh
    v = np.asarray(v, float); f = np.asarray(f)
    long = np.linalg.norm(v[f] - v[np.roll(f, -1, axis=1)], axis=2).max(1)
    if (4.0 ** np.ceil(np.log2(np.maximum(long / a, 1.0)))).sum() < many:
        return trimesh.remesh.subdivide_to_size(v, f, max_edge=a, max_iter=12, return_index=True)
    t = v[f]; ix = np.arange(len(f)); done = []
    while len(t):
        e = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2); ok = e.max(1) <= a       # edge k: corners k, k+1
        done.append((t[ok], ix[ok])); t, e, ix = t[~ok], e[~ok], ix[~ok]
        thin = e.min(1) < e.max(1) / 2; k = np.where(thin, e.argmin(1), e.argmax(1)); r = np.arange(len(t))
        p, q, w = t[r, k], t[r, (k + 1) % 3], t[r, (k + 2) % 3]; half = ~thin
        m = (p + q)[half] / 2; new = [np.stack([p[half], m, w[half]], 1), np.stack([m, q[half], w[half]], 1)]
        p, q, w = p[thin], q[thin], w[thin]                      # a sliver: a piece as deep as it is wide off its base
        c = (np.maximum(e.min(1), 0.7 * a) / e.max(1))[thin][:, None].clip(max=0.5); u, z = p + c * (w - p), q + c * (w - q)
        new += [np.stack([p, q, z], 1), np.stack([p, z, u], 1), np.stack([u, z, w], 1)]
        t = np.concatenate(new); ix = np.concatenate([ix[half]] * 2 + [ix[thin]] * 3)
    t = np.concatenate([d[0] for d in done]); ix = np.concatenate([d[1] for d in done])
    v, inv = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    return v, inv.reshape(-1, 3), ix


def _along(seam_list, sub, a):
    """Whether an edge seam runs along this surface for a millimetre or more: its anchors are those between."""
    near = cKDTree(sub.triangles_center); low, high = sub.bounds[0] - a, sub.bounds[1] + a
    for s in seam_list or []:
        P = np.asarray(s["pts"], float)
        if (P.max(0) < low).any() or (P.min(0) > high).any():
            continue
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; at = np.arange(0, l[-1] + 1e-9, 0.25)
        if (near.query(np.column_stack([np.interp(at, l, P[:, k]) for k in range(3)]))[0] <= a).sum() >= 4:
            return True
    return False


def anchors(seam_list, step, mesh, xyz, lift, T=0.085, a=0.75, zbed=0.05, down=-0.1, flat_deg=30.0, steep_nz=-0.866, min_h=1.0, dense=None):
    """Intermediate seams (verticals between the edge seams) on every connected downward surface
    that lifts above T. Each line starts at the BASE of the incline (its lower boundary: bed, step
    or material below) and runs up on the surface itself (line of steepest rise, not a plane section) to the
    end of the incline without a break. Lines are spread evenly between the feet of the edge
    seams (`seam_list`) along the base; the gap comes from `spacing` (physics), `step` overrides
    it. A line rising less than `min_h` is too low an anchor: none is placed. f0 and depth use
    the upper boundary (where the surface hangs from material above).
    "edged": the surface has anchors at its edges or corners too, this one is between them.
    dense=<gap>: candidates for `anchor_refine` instead: lines every <gap> mm, each tagged with its
    surface, base and position t on the base; returns (lines, bases) with the interval ends."""
    import trimesh
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp
    # surfaces and their edges on the ORIGINAL mesh (the fine one has T-junctions that cut both
    # connectivity and edge neighbours); the fine mesh only carries the lift check and the lines
    solid = mesh.copy(); solid.merge_vertices(); o = solid
    v, f, ix = _fine(o.vertices, o.faces, a)
    m = trimesh.Trimesh(v, f, process=False)
    oz = o.vertices[o.faces][:, :, 2]
    dn = (o.face_normals[:, 2] <= down) & (oz.max(1) >= zbed)
    idx = np.nonzero(dn)[0]
    if not len(idx):
        return []
    pos = -np.ones(len(o.faces), int); pos[idx] = np.arange(len(idx))
    adj = o.face_adjacency; both = dn[adj[:, 0]] & dn[adj[:, 1]]
    # two overhangs that rise from an edge in the air are two surfaces, each with its base there
    FN = o.face_normals; EV = np.diff(o.vertices[o.face_adjacency_edges], axis=1)[:, 0]
    for i in np.nonzero(both & (o.face_adjacency_angles > np.radians(10.0)))[0]:
        both[i] = not hangs(FN[adj[i, 0]], FN[adj[i, 1]], EV[i])
    e = pos[adj[both]]
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(idx), len(idx)))
    nc, lab0 = connected_components(g, directed=False)
    lab = -np.ones(len(o.faces), int); lab[idx] = lab0
    flab = lab[ix]  # component of every fine face
    geo_only = lift is None
    if not geo_only:
        tree = cKDTree(xyz)
        fsel = np.nonzero(flab >= 0)[0]
        flift = np.zeros(len(m.faces)); lift = np.asarray(lift, float)
        if len(lift) and (lift == lift[0]).all():                       # hangs or not: the nearest point tells it
            flift[fsel] = np.where(tree.query(m.triangles_center[fsel], distance_upper_bound=1.2 * a * (1 + 1e-12))[0] <= 1.2 * a, lift[0], 0.0)
        else:
            flift[fsel] = [lift[q].max() if q else 0.0 for q in tree.query_ball_point(m.triangles_center[fsel], 1.2 * a)]
    out = []; metas = []
    # plain arrays: trimesh hashes the whole mesh each time one of these is asked for
    V, MN, FE, OC = (np.asarray(q) for q in (o.vertices, m.face_normals, o.face_adjacency_edges, o.triangles_center))
    by = np.argsort(flab, kind="stable"); ends = np.searchsorted(flab[by], np.arange(nc + 1))
    for k in range(nc):
        fk = by[ends[k]:ends[k + 1]]
        if not geo_only and (flift[fk] >= T).sum() < 3:
            continue
        nzm = np.median(MN[fk][:, 2])
        shallow = nzm <= steep_nz  # near-horizontal: held by its flat edge seams, cross lines only where it rises from the bed
        sub = m.submesh([fk], append=True)
        # boundary of the surface: original edges with the surface on one side only. Upper boundary
        # = where the surface hangs from material above: the neighbouring face outside it rises
        # from the edge (wall over a cove, the rounding going on up). Lower boundary = base: the
        # neighbour does not rise (bed, step, the surface going on down to material).
        inc = lab == k; one = inc[adj[:, 0]] ^ inc[adj[:, 1]]
        out_f = np.where(inc[adj[one, 0]], adj[one, 1], adj[one, 0]); bnd_all = FE[one]
        e0, e1 = V[bnd_all[:, 0]], V[bnd_all[:, 1]]; ev = e1 - e0
        cw = OC[out_f] - e0
        w = cw - ev * ((cw * ev).sum(1) / np.maximum((ev * ev).sum(1), 1e-12))[:, None]
        up = w[:, 2] > 0.1 * np.linalg.norm(w, axis=1)
        bnd = bnd_all[up & (np.maximum(e0[:, 2], e1[:, 2]) >= zbed)]
        dv = V[bnd[:, 1]] - V[bnd[:, 0]]
        flat = np.degrees(np.arctan2(np.abs(dv[:, 2]), np.linalg.norm(dv[:, :2], axis=1))) < flat_deg
        in_f = np.where(inc[adj[one, 0]], adj[one, 0], adj[one, 1]); nin, nout = o.face_normals[in_f], o.face_normals[out_f]
        low = np.array([hangs(a_, b_, d_) for a_, b_, d_ in zip(nin, nout, ev)], bool) & (e0[:, 2] >= zbed)   # the print starts here, in the air
        spines = [q for q in _join([V[b] for b in bnd[flat]]) if len(q) > 1]
        if not spines:                 # nothing over its edges: a free upper edge, or the ceiling of a blind pocket (walls down all around)
            turn = (nout * (OC[in_f] - e0)).sum(1) < -1e-6
            if not (turn & (np.minimum(e0[:, 2], e1[:, 2]) > zbed + 0.5)).any():
                continue
        # free lift: along the spine, the max lift of the surface in a thin slab across it at each
        # position (the lift profile along the length); f0 = its median (not the corner peak)
        own = np.zeros(0, int) if geo_only else np.flatnonzero(cKDTree(sub.triangles_center).query(xyz, distance_upper_bound=(1.2 * a) * (1 + 1e-12))[0] <= 1.2 * a)
        prof = []
        for q in ([] if geo_only else spines):
            for i in range(len(q) - 1):
                tg = q[i + 1] - q[i]; tg[2] = 0; ln = np.linalg.norm(tg)
                if ln < 1e-9:
                    continue
                tg /= ln
                for Q in np.linspace(q[i], q[i + 1], max(2, int(ln / a) + 1)):
                    sl = own[np.abs((xyz[own] - Q) @ tg) < a / 2]
                    if len(sl):
                        prof.append(lift[sl].max())
        f0 = float(np.median(prof)) if prof else (np.inf if geo_only else 0.0 if spines else float(lift[own].max(initial=0.0)))
        area_plan = float((sub.area_faces * np.abs(sub.face_normals[:, 2])).sum())
        span = sum(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in spines)
        depth = area_plan / max(span, 1e-9)
        if not dense and f0 <= T:
            continue
        if shallow and not dense and spines and sub.bounds[0][2] > zbed + 0.5:
            # walls that go down from its edge carry it: no farther than 5 mm from one, a narrow shelf, the ceiling of
            # a slot or the seat of a bolt head, it needs its edge seams at most
            root = bnd_all[(nout * (OC[in_f] - e0)).sum(1) > 1e-6]
            rim = [np.linspace(V[p], V[q], max(2, int(np.linalg.norm(V[q] - V[p]) / a) + 1)) for p, q in root]
            if rim and 2 * cKDTree(np.vstack(rim)).query(m.triangles_center[fk])[0].max() < INTERVAL_MAX:
                continue
        st = dense or step or INTERVAL_MAX
        if shallow and not dense:
            st = min(st, BRIDGE)
        # base of the incline = lower boundary of the surface (outside it the neighbour does not rise:
        # bed, step, the surface going on down to material). Lines start there and run up to the
        # end of the incline without a break; spread evenly between the vertical seams (edges).
        bb = bnd_all[~up & ~low]
        afloat = shallow and not dense and bool(spines)      # a level underside with nothing below its edges: no base to start from
        if not len(bb) and not low.any() and not afloat:
            continue
        dvb = V[bb[:, 1]] - V[bb[:, 0]]
        bb = bb[np.degrees(np.arctan2(np.abs(dvb[:, 2]), np.linalg.norm(dvb[:, :2], axis=1))) < flat_deg]
        bases = [q for q in _join([V[b] for b in bnd_all[low]]) if len(q) > 1]; nlow = len(bases)
        bases += [q for q in _join([V[b] for b in bb]) if len(q) > 1]
        feet = np.array([min(s["pts"], key=lambda p: p[2]) for s in (seam_list or [])]).reshape(-1, 3)
        pq = _Surface(sub); cuts = []; tags = []; SC = np.asarray(sub.triangles_center)
        for bi, q in enumerate(bases):
            Lq = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            if Lq[-1] < a:
                continue
            brk = [0.0, Lq[-1]]  # interval ends: base ends and the feet of vertical seams on it
            for ft in feet:
                dd = np.linalg.norm(q - ft, axis=1); i0 = int(dd.argmin())
                if dd[i0] < 1.5:
                    brk.append(Lq[i0])
            brk = sorted(brk)
            corners = _round_corners(q, Lq, brk)
            brk = sorted(brk + corners)
            metas.append(dict(comp=k, base=bi, brk=brk, L=float(Lq[-1]), q=q))
            seeds = list(corners)  # a line on every rounded corner, then evenly between
            for s0, s1 in zip(brk[:-1], brk[1:]):
                n = int((s1 - s0) / st + 1e-6) + 1  # gaps strictly shorter than st: a 10 mm span (round end) gets a line
                seeds += [s0 + (s1 - s0) * j / n for j in range(1, n)]
            for t in seeds:
                i = min(max(np.searchsorted(Lq, t) - 1, 0), len(q) - 2)
                fr = (t - Lq[i]) / max(Lq[i + 1] - Lq[i], 1e-9); Q = q[i] + fr * (q[i + 1] - q[i])
                def _at(tt):
                    tt = min(max(tt, 0.0), Lq[-1]); ii = min(max(np.searchsorted(Lq, tt) - 1, 0), len(q) - 2)
                    return q[ii] + (tt - Lq[ii]) / max(Lq[ii + 1] - Lq[ii], 1e-9) * (q[ii + 1] - q[ii])
                tb = _at(t + 1.0) - _at(t - 1.0)  # base direction over +-1 mm, not one short segment
                hd = np.array([-tb[1], tb[0], 0.0])
                cen = SC[np.linalg.norm(SC - Q, axis=1) < 1.5]
                if np.linalg.norm(hd) < 1e-9 or not len(cen):
                    continue
                if ((cen - Q) @ hd).mean() < 0:
                    hd = -hd
                best = _surface_line(pq, sub, Q, hd, h=min(0.15, a / 4))
                if best is None or len(best) < 3:
                    continue
                foot, top = best[0], best[best[:, 2].argmax()]
                if top[2] - (0.0 if shallow else foot[2]) < min_h + 0.05:  # 1 mm and lower: too low
                    continue  # too low an anchor: none at all
                if not shallow and np.degrees(np.arctan2(top[2] - foot[2], np.linalg.norm((top - foot)[:2]) + 1e-9)) < flat_deg:
                    continue  # does not rise: not a vertical
                if foot[2] > zbed + 0.5 and bi >= nlow:  # base must stand on the bed or on material going down to it
                    probe = foot + np.array([[dx, dy, -0.3] for dx in (-0.5, 0, 0.5) for dy in (-0.5, 0, 0.5)])
                    if not solid.contains(probe).any():
                        continue
                if any(min(np.linalg.norm(c[0] - foot), np.linalg.norm(c[-1] - foot)) < 1.0 or np.linalg.norm(c[-1] - best[-1]) < 1.0 for c in cuts):
                    continue
                cuts.append(best); tags.append((bi, t, t in corners))
        # lines must not cross: drop the one crossing the most others until none cross
        if len(cuts) > 1:
            kt = [cKDTree(c) for c in cuts]
            X = np.array([[i != j and kt[j].query(cuts[i])[0].min() < 0.3 for j in range(len(cuts))] for i in range(len(cuts))])
            X = X | X.T; alive = np.ones(len(cuts), bool)
            while True:
                cnt_x = (X & alive[None, :] & alive[:, None]).sum(1)
                if cnt_x.max() == 0:
                    break
                alive[int(cnt_x.argmax())] = False
            cuts = [c for c, al in zip(cuts, alive) if al]; tags = [tg_ for tg_, al in zip(tags, alive) if al]
        if not dense:
            bad = fk if geo_only else fk[flift[fk] >= T]
            nb = [np.asarray(s["pts"], float) for s in (seam_list or [])]
            box = sub.bounds + np.array([[-1.0], [1.0]])                        # seams that run along this surface
            nb = [s for s in nb if ((s >= box[0]) & (s <= box[1])).all(1).any()]
            pts = np.asarray(m.triangles_center)[bad]
            for q in _between(pq, sub, pts[pts[:, 2] > min_h], nb + cuts, st, min(0.15, a / 4)):
                cuts.append(q); tags.append((-1, 0.0, False))
        edged = any(tg_[2] for tg_ in tags) or (bool(cuts) and _along(seam_list, sub, a))
        out += [dict(kind="corner" if tg_[2] else "mid", edged=edged, pts=np.round(c, 3).tolist(), step=round(st, 2), f0=round(f0, 3), depth=round(depth, 2), comp=k, base=tg_[0], t=round(float(tg_[1]), 3)) for c, tg_ in zip(cuts, tags)]
    return (out, metas) if dense else out


