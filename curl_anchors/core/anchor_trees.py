#!/usr/bin/env python3
"""Anchors as organic tree supports with welded tips.

The place (anchor line on the part surface) comes from seam_lines; this module only builds the
body. The method follows the organic tree support of the slicers (BambuStudio
src/libslic3r/Support/TreeSupport3D.cpp, port of PrusaSlicer/Cura): tips along the line, every
tip descends layer by layer to the bed, moving at most layer*tan(angle) per layer, keeping an XY
gap from the part, neighbouring branches are pulled together and merge into a trunk, the radius
grows with the distance from the tip. The body is the union of tapered capsules (hull of two
spheres) between consecutive nodes. Difference from a support: the tip is not lifted by a Z gap,
it sits on the surface (sphere centred on the line) and welds to the part.
"""
from __future__ import annotations
import numpy as np
import tri_tree

# Defaults of BambuStudio organic tree support (src/libslic3r, see memory design/anchor-trees.md):
P = dict(
    layer=0.2,          # layer height, mm
    lw=0.42,            # support line width, mm
    tip_step=5.0,       # tree_support_branch_distance 5 mm (PrintConfig.cpp:6062) -> tips along the line
    tip_r=0.4,          # tip diameter 0.8 is a constant (TreeSupportCommon.hpp:81)
    branch_r=2.5,       # tree_support_branch_diameter 5 mm (PrintConfig.cpp:6072)
    angle=40.0,         # tree_support_branch_angle (PrintConfig.cpp:6051): fast move, used to avoid the part
    slow_angle=25.0,    # constant slow move (TreeSupportCommon.hpp:80): branches drift toward each other
    gap=0.35,           # support_object_xy_distance (PrintConfig.cpp:5666)
    free=0.6,           # descent from the tip where touching the part is allowed (the weld), mm
    free_steps=(1.2, 2.0, 3.0, 4.5, 6.5),    # under a steep wall there is no room for a line before that
    plate_r=3.75,       # bed flare: r_plate = min(3.75, r + 1.2), mean flare angle <= 12 deg (TreeSupport3D.cpp:5221)
    plate_add=1.2,
    plate_angle=12.0,
    smooth_iter=100,    # organic smoothing: laplacian in XY, 0.5, <= 0.2 mm per iteration (TreeSupport3D.cpp:3946)
    draw_step=0.4,      # spacing of drawn drops along the line, mm
    shelf=1.5,          # an overhang narrower than this gets no anchors, mm (overhangs.SHELF)
    min_h=1.0,          # no tip lower than this, mm
    bulb_max=5.0,       # bulb radius range, mm
    bulb_min=0.6,
    max_side=40.0,      # far side of the drop from vertical, deg (branch angle)
    overhang=0.0,       # how far the bulb may stick out of the top-view outline, mm
    overhang_steps=(0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0),
    gap_steps=(0.35, 0.2, 0.1),
    spacing=10.0,       # widest gap between neighbouring lines of an edge, mm (ABS; the plugin sets it by filament)
    fit_step=1.5,       # drops fitted every 1.5 mm along the line, mm
    on_part=True,       # where the part itself is below: an anchor from its top surface (stand)
    foot_r=0.42,        # half width of such an anchor's foot: two lines, as the weld of the tip, so it comes off
    belly=2.5,          # the most it widens to half way up, mm
    closed=40.0,        # a gap with walls on two opposite sides nearer than this: a hole, a window, a slot
)
STAND = dict(
    lean=25.0,          # foot off the plumb line, deg
    flat=0.7,           # the surface it stands on: normal z at least this (45 deg)
)


def radius(dtt, p=P):
    """Branch radius by layers from the tip (TreeSupportCommon.hpp:548): cone from tip_r to branch_r
    over tip_layers, then branch_r (the 5 deg growth stops at branch_r in practice)."""
    R, r0, h = p["branch_r"], p["tip_r"], p["layer"]
    tl = max((R - r0) / (p["lw"] / 3), R / h)
    return r0 + (R - r0) * min(dtt, tl) / tl


def _slices(mesh, z):
    """Part cross-sections at heights z as shapely geometry (empty where nothing)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = []
    secs = mesh.section_multiplane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=list(z))
    for s in secs:
        if s is None:
            out.append(None); continue
        polys = [Polygon(p.exterior.coords, [h.coords for h in p.interiors]) for p in s.polygons_full]
        out.append(unary_union(polys).buffer(0) if polys else None)
    return out


def _resample(Pts, step):
    Pts = np.asarray(Pts, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pts, axis=0), axis=1))]
    n = max(1, int(round(L[-1] / step)))
    t = (np.arange(n) + 0.5) * L[-1] / n if n > 1 else np.array([L[-1] * 0.5])
    return np.column_stack([np.interp(t, L, Pts[:, k]) for k in range(3)])


def grow(mesh, line, p=P):
    """Trees for one anchor line. Returns branches: lists of [x, y, z, dtt] from the tip down; a
    merged branch ends on the node of the branch it joined (that one carries on as the trunk)."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    h = p["layer"]
    fast = h * np.tan(np.radians(p["angle"])); slow = h * np.tan(np.radians(p["slow_angle"]))
    tips = _resample(line, p["tip_step"])
    zs = np.arange(np.floor(tips[:, 2].max() / h) * h, -1e-9, -h)
    secs = dict(zip(np.round(zs, 4), _slices(mesh, np.maximum(zs, 1e-3))))
    br = [dict(xy=t[:2].copy(), z0=t[2], dtt=0, path=[[t[0], t[1], t[2], 0]], st=0) for t in tips]
    for z in zs:
        sec = secs[round(z, 4)]
        for b in br:                                # 0 waiting, 1 active, 2 done
            if b["st"] == 0 and b["z0"] >= z - 1e-9:
                b["st"] = 1
        act = [b for b in br if b["st"] == 1]
        for b in act:
            b["dtt"] += 1; b["r"] = radius(b["dtt"], p)
        new = []
        for b in act:
            d = np.zeros(2)
            others = [c for c in act if c is not b]
            if others:                              # influence areas grow toward each other
                c = min(others, key=lambda c: np.linalg.norm(c["xy"] - b["xy"]))
                v = c["xy"] - b["xy"]; n = np.linalg.norm(v)
                d = v / n * min(slow, n / 2) if n > 1e-9 else d
            xy = b["xy"] + d
            if sec is not None and (b["z0"] - z) > p["free"]:   # avoidance: out of collision(r)
                pt = Point(*xy); need = b["r"] + p["gap"]
                inside = sec.contains(pt); dist = sec.boundary.distance(pt)
                if inside or dist < need:
                    q = np.array(nearest_points(sec.boundary, pt)[0].coords[0])
                    away = (xy - q) * (-1 if inside else 1); na = np.linalg.norm(away)
                    if na > 1e-9:
                        push = need + (dist if inside else -dist)
                        xy = xy + away / na * min(push, fast)
            new.append(xy)
        for b, xy in zip(act, new):
            b["xy"] = xy
        act.sort(key=lambda b: (-b["r"], -b["dtt"]))
        for i, b in enumerate(act):                 # merge: bigger branch takes the smaller
            if b["st"] != 1:
                continue
            for c in act[i + 1:]:
                if c["st"] == 1 and np.linalg.norm(c["xy"] - b["xy"]) < max(0.75 * b["r"], 2 * slow):
                    c["path"].append([*b["xy"], z, c["dtt"]]); c["st"] = 2; c["into"] = id(b)
                    b["dtt"] = max(b["dtt"], c["dtt"])
        for b in act:
            if b["st"] != 1:
                continue
            b["path"].append([*b["xy"], z, b["dtt"]])
            if z <= 1e-6 or (sec is not None and (b["z0"] - z) > p["free"] and sec.contains(Point(*b["xy"]))):
                b["st"] = 2                          # on the bed, or landed on the part
    return smooth(mesh, [np.array(b["path"], float) for b in br], p)


def smooth(mesh, paths, p=P):
    """Organic smoothing (TreeSupport3D.cpp:3946): laplacian of XY along each branch, factor 0.5,
    at most 0.2 mm per iteration; tips, roots and merge points stay; nodes pushed out of the part."""
    for a in paths:
        if len(a) < 3:
            continue
        for _ in range(p["smooth_iter"]):
            tgt = 0.5 * (a[:-2, :2] + a[2:, :2])
            dv = 0.5 * (tgt - a[1:-1, :2]); n = np.linalg.norm(dv, axis=1, keepdims=True)
            dv = np.where(n > 0.2, dv / np.maximum(n, 1e-12) * 0.2, dv)
            a[1:-1, :2] += dv
            if np.abs(dv).max() < 1e-4:
                break
    return paths


def draw(mesh, branches, p=P):
    """Body: union of tapered capsules (hull of two spheres) between nodes, flared at the bed;
    the part is cut out of it (as the slicer cuts collision(0) out of the trunk)."""
    import manifold3d as m3
    import trimesh
    H = (p["plate_add"]) / np.tan(np.radians(p["plate_angle"]))
    parts = []
    for a in branches:
        if len(a) < 2:
            continue
        keep = [0]; acc = 0.0
        for i in range(1, len(a)):
            acc += np.linalg.norm(a[i, :3] - a[i - 1, :3])
            if acc >= p["draw_step"] or i == len(a) - 1:
                keep.append(i); acc = 0.0
        sph = []
        for x, y, z, dtt in a[keep]:
            r = radius(dtt, p)
            if z < H and a[-1, 2] <= 1e-6:          # on the bed: ease-out flare to r_plate
                r += (min(p["plate_r"], r + p["plate_add"]) - r) * (1 - z / H) ** 2
            sph.append(m3.Manifold.sphere(float(r), 32).translate((float(x), float(y), float(z))))
        parts += [m3.Manifold.batch_hull([s0, s1]) for s0, s1 in zip(sph[:-1], sph[1:])]
    if not parts:
        return None
    body = m3.Manifold.batch_boolean(parts, m3.OpType.Add).trim_by_plane((0, 0, 1), 0.0)
    mm = mesh.copy()
    part = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mm.vertices, np.float32), tri_verts=np.asarray(mm.faces, np.uint32)))
    body = body - part
    out = body.to_mesh()
    return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts), process=True)


def outline(mesh):
    """Top-view outline of the part: union of the projected triangles."""
    import shapely
    tri = shapely.polygons(np.asarray(mesh.triangles)[:, :, :2])
    return shapely.union_all(tri[shapely.area(tri) > 1e-9]).buffer(1e-4)


def tip_points(line, p=P):
    """Tips along the line from its top end down, every tip_step, none lower than min_h (an anchor
    lower than 1 mm is not placed, design/curl-detection.md)."""
    Q = np.asarray(line, float)
    if Q[0, 2] > Q[-1, 2]:
        Q = Q[::-1]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.arange(L[-1], -1e-9, -p["tip_step"])
    pts = np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
    return pts[pts[:, 2] >= p["min_h"]]


def fit_drop(mesh, out, tip, p=P):
    """Drop for one tip: bulb (sphere centred on the bed, radius R) joined to the tip sphere by
    their hull. Chosen to maximise R with: the drop clear of the part by `gap` except the tip zone,
    the bulb inside the top-view outline (no overhang past the part), the far side of the drop no
    flatter than `max_side` from vertical. Returns (centre_xy, R) or None."""
    import trimesh
    from shapely.geometry import Point
    zt = tip[2]; r0 = p["tip_r"]
    lean_max = zt * np.tan(np.radians(p["max_side"]))
    best = None
    rs = np.arange(min(p["bulb_max"], zt * np.tan(np.radians(p["max_side"]))), p["bulb_min"] - 1e-9, -0.1)
    g = np.linspace(-lean_max, lean_max, 25)
    cand = np.array([[tip[0] + dx, tip[1] + dy] for dx in g for dy in g if np.hypot(dx, dy) <= lean_max])
    inner = {}
    for R in rs:
        sh = out.buffer(-(R - p["overhang"]))
        if sh.is_empty:
            continue
        ok = np.array([sh.contains(Point(*c)) for c in cand])
        C = cand[ok]
        if not len(C):
            continue
        lean = np.linalg.norm(C - tip[:2], axis=1)
        side = np.degrees(np.arctan2(lean + R - r0, zt))      # far side of the drop from vertical
        C = C[side <= p["max_side"]]
        if not len(C):
            continue
        C = C[np.argsort(np.linalg.norm(C - tip[:2], axis=1))]
        for c in C[:60]:
            ts = np.linspace(0, 1, 24)
            ax = tip[None, :] * (1 - ts[:, None]) + np.r_[c, 0.0][None, :] * ts[:, None]
            rr = r0 + (R - r0) * ts
            far = np.linalg.norm(ax - tip, axis=1) - rr > p["free"]      # past the weld zone
            if not far.any():
                continue
            sd = tri_tree.signed_distance(mesh, ax[far])          # > 0 inside the part
            if np.all(-sd >= rr[far] + p["gap"]):
                return c, R
    return None


def drop_body(mesh, tip, c, R):
    import manifold3d as m3
    import trimesh
    s0 = m3.Manifold.sphere(float(P["tip_r"]), 32).translate(tuple(map(float, tip)))
    s1 = m3.Manifold.sphere(float(R), 48).translate((float(c[0]), float(c[1]), 0.0))
    body = m3.Manifold.batch_hull([s0, s1]).trim_by_plane((0, 0, 1), 0.0)
    part = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)))
    o = (body - part).to_mesh()
    return trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3], np.asarray(o.tri_verts), process=False)  # merging float32 duplicates breaks the volume


_SHRINK = {}


def _shrunk(out, d):
    """out.buffer(-d), cached per outline: the same few radii repeat for every tip of a line."""
    k = (id(out), round(float(d), 4))
    if k not in _SHRINK:
        import shapely
        g = out.buffer(-d)
        shapely.prepare(g)
        _SHRINK[k] = g
    return _SHRINK[k]


def fit_tip(mesh, out, tip, p=P):
    """Best drop for a tip (tries): no overhang past the outline first, then a smaller gap, then a longer
    weld, only then overhang (user, 2026-12-06: minimal or no overhang past the outline seen from above; what
    is past it is not printed, so an anchor fitted there comes out torn).
    Same choice as calling fit_drop over tries(), but the work they share is done once: the candidate grid, the shrunk outlines (cached per outline), the
    containment test (vectorised) and the clearance of a (bulb centre, R) pair, which depends on
    neither overhang nor gap (one batched distance query per radius)."""
    import shapely, trimesh
    zt = tip[2]; r0 = p["tip_r"]
    lean_max = zt * np.tan(np.radians(p["max_side"]))
    rs = np.arange(min(p["bulb_max"], lean_max), p["bulb_min"] - 1e-9, -0.1)
    g = np.linspace(-lean_max, lean_max, 25)
    cand = np.array([[tip[0] + dx, tip[1] + dy] for dx in g for dy in g if np.hypot(dx, dy) <= lean_max])
    if not len(cand) or not len(rs):
        return None
    dist = np.linalg.norm(cand - tip[:2], axis=1)
    ts = np.linspace(0, 1, 24)
    margin = {}                                   # (free, R index, cand index) -> min(clear - rr) or None
    held = {}                                     # R - overhang -> which candidates keep the drop under the part
    axes = {}                                     # cand index -> (axis points, their signed distance)

    def margins(free, ri, idx):
        need = [k for k in idx if (free, ri, k) not in margin]
        new = [k for k in need if k not in axes]
        if new:
            # the axis of a drop and its distance to the part do not depend on R: one query per
            # candidate for every radius (was one per radius, ~20x the queries on a tall part)
            ax = [tip[None, :] * (1 - ts[:, None]) + np.r_[cand[k], 0.0][None, :] * ts[:, None] for k in new]
            sd = tri_tree.signed_distance(mesh, np.vstack(ax))      # > 0 inside the part
            for j, k in enumerate(new):
                axes[k] = (ax[j], sd[j * len(ts):(j + 1) * len(ts)])
        R = rs[ri]; rr = r0 + (R - r0) * ts
        for k in need:
            ax, sd = axes[k]
            far = np.linalg.norm(ax - tip, axis=1) - rr > free               # past the weld zone
            margin[(free, ri, k)] = float(np.min(-sd[far] - rr[far])) if far.any() else None
        return [margin[(free, ri, k)] for k in idx]

    for ov, free, gap in tries(p):
        for ri, R in enumerate(rs):
            sh = _shrunk(out, R - ov)
            if sh.is_empty:
                continue
            key = round(float(R - ov), 4)
            if key not in held:
                held[key] = shapely.contains_xy(sh, cand[:, 0], cand[:, 1])
            ok = held[key]
            side = np.degrees(np.arctan2(dist + R - r0, zt))      # far side of the drop from vertical
            idx = np.nonzero(ok & (side <= p["max_side"]))[0]
            if not len(idx):
                continue
            idx = idx[np.argsort(np.linalg.norm(cand[idx] - tip[:2], axis=1))][:60]   # same order as fit_drop
            for k, mg in zip(idx, margins(free, ri, list(idx))):
                if mg is not None and mg >= gap:
                    return cand[k], R, ov, gap
    return None


def tries(p=P):
    """(overhang, weld length, gap) in the order they are tried."""
    under = [(0.0, f, g) for f in (p["free"], *p["free_steps"]) for g in p["gap_steps"]]
    return under + [(ov, p["free"], g) for ov in p["overhang_steps"] if ov > 0 for g in p["gap_steps"]]


def fit_tip_ref(mesh, out, tip, p=P):
    """Reference: the plain search (slow), kept to check fit_tip against."""
    for ov, free, gap in tries(p):
        f = fit_drop(mesh, out, tip, dict(p, overhang=ov, gap=gap, free=free))
        if f is not None:
            return f[0], f[1], ov, gap
    return None


def _below(mesh, pts):
    """What is straight below each point: (height, normal z), nan where only the bed is."""
    pts = np.atleast_2d(pts)
    z = np.full(len(pts), np.nan); nz = np.full(len(pts), np.nan)
    if len(pts):
        hit, ray, tri = mesh.ray.intersects_location(pts, np.tile([0.0, 0.0, -1.0], (len(pts), 1)))
        if not len(tri):
            return z, nz
        up = tri_tree.of(mesh).normals[tri, 2]; k = np.nonzero((hit[:, 2] > 0.1) & (up > 1e-3))[0]      # only what faces up: the ray may start in the part
        k = k[np.lexsort((np.arange(len(k)), -hit[k, 2], ray[k]))]; r, first = np.unique(ray[k], return_index=True)
        z[r] = hit[k[first], 2]; nz[r] = up[k[first]]
    return z, nz


def covered(mesh, pts, drop=0.25, side=0.3):
    """The part straight below each point of an edge: its height, nan where only the bed is, and the point looked
    down from. Where the plumb line passes everything it is tried again `side` mm to the inside, under the
    overhang: an edge right over the side of what is below."""
    pts = np.atleast_2d(np.asarray(pts, float)) - [0, 0, drop]
    z = _below(mesh, pts)[0]
    k = np.nonzero(~np.isfinite(z))[0]
    if len(k):
        a = np.pi * np.arange(8) / 4; D = np.column_stack([np.cos(a), np.sin(a), 0 * a])
        q = (pts[k][:, None] + side * D).reshape(-1, 3)
        top, ray, _ = mesh.ray.intersects_location(q, np.tile([0.0, 0.0, 1.0], (len(q), 1)))
        over = np.zeros(len(q)); over[ray[top[:, 2] - q[ray, 2] < drop + side]] = 1
        inward = over.reshape(-1, 8) @ D; n = np.linalg.norm(inward, axis=1)
        k, inward, n = k[n > 0.5], inward[n > 0.5], n[n > 0.5]
        if len(k):
            p2 = pts[k] + side * inward / n[:, None]
            z2 = _below(mesh, p2)[0]; hit = np.isfinite(z2)
            z[k[hit]] = z2[hit]; pts[k[hit]] = p2[hit]
    return z, pts


def boxed(mesh, line, p=P, n=3, drop=0.25):
    """Whether the gap under this line has walls on two opposite sides, `closed` mm apart or nearer: the
    ceiling of a hole or a window (carried at both ends, it sags and does not curl) or a slot
    nothing can be broken out of."""
    Q = np.asarray(line, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    q = np.column_stack([np.interp(L[-1] * np.linspace(0.2, 0.8, n), L, Q[:, k]) for k in range(3)])
    z0, q = covered(mesh, q, drop)
    q = q[np.isfinite(z0)]; z0 = z0[np.isfinite(z0)]
    if not len(q):
        return False
    q[:, 2] = (q[:, 2] + z0) / 2
    a = np.pi * np.arange(16) / 8; D = np.column_stack([np.cos(a), np.sin(a), 0 * a])
    hit, ray, _ = mesh.ray.intersects_location(np.repeat(q, 16, 0), np.tile(D, (len(q), 1)))
    d = np.full(16 * len(q), np.inf)
    np.minimum.at(d, ray, np.linalg.norm(hit - np.repeat(q, 16, 0)[ray], axis=1))
    d = d.reshape(-1, 16)
    return bool(((d[:, :8] + d[:, 8:]).min(1) <= p["closed"]).mean() > 0.5)


def fit_foot(mesh, out, tip, p=P):
    """Where the anchor of this tip stands on the part: (x, y, height, normal z of the surface, half width half
    way up) or None. The widest middle first, then the foot nearest to the plumb line."""
    import shapely, trimesh
    reach = min(tip[2] * np.tan(np.radians(STAND["lean"])), 5.0)
    g = np.linspace(-reach, reach, 11)
    C = np.array([[tip[0] + x, tip[1] + y] for x in g for y in g if np.hypot(x, y) <= reach + 1e-9])
    C = C[np.argsort(np.linalg.norm(C - tip[:2], axis=1), kind="stable")]
    C = C[shapely.contains_xy(_shrunk(out, p["foot_r"]), C[:, 0], C[:, 1])]
    if not len(C):
        return None
    z0, nz = _below(mesh, np.column_stack([C, np.full(len(C), tip[2] - 0.05)]))
    h = tip[2] - z0
    ok = np.isfinite(z0) & (nz >= STAND["flat"]) & (h >= p["min_h"])
    ok &= np.linalg.norm(C - tip[:2], axis=1) <= np.where(ok, h, 0) * np.tan(np.radians(STAND["lean"])) + 1e-9
    C, z0, nz, h = C[ok], z0[ok], nz[ok], h[ok]
    if not len(C):
        return None
    k = 10; u = np.linspace(0, 1, k)                             # tip -> middle -> foot
    zm = z0 + h / 2; r0, rf = p["tip_r"], p["foot_r"]
    up = np.stack([np.stack([tip[i] + (c - tip[i]) * u for c in cs]) for i, cs in enumerate((C[:, 0], C[:, 1], zm))], -1)
    dn = np.stack([np.repeat(C[:, :1], k, 1), np.repeat(C[:, 1:], k, 1), zm[:, None] + (z0 - zm)[:, None] * u], -1)
    sd = -tri_tree.signed_distance(mesh, np.concatenate([up, dn], 1).reshape(-1, 3)).reshape(len(C), 2 * k)
    far = np.linalg.norm(up - tip, axis=2)
    most = np.minimum(p["belly"], rf + h / 2 * np.tan(np.radians(20.0)))
    for R in np.r_[np.arange(p["belly"], rf, -0.3), rf]:
        ru = r0 + (R - r0) * u; rd = R + (rf - R) * u
        # near the tip and the foot it touches the part on purpose
        clear = np.where(far - ru > p["free"], sd[:, :k] - ru, np.inf).min(1)
        lift = dn[:, :, 2] - z0[:, None]
        clear = np.minimum(clear, np.where(lift > rd / nz[:, None] + p["free"], sd[:, k:] - rd, np.inf).min(1))
        good = (clear >= p["gap_steps"][-1]) & (R <= most + 1e-9)
        good &= shapely.contains_xy(_shrunk(out, R), C[:, 0], C[:, 1]) if R > rf else True
        if good.any():
            i = int(np.argmax(good))
            return float(C[i, 0]), float(C[i, 1]), float(z0[i]), float(nz[i]), float(R)
    return None


def stand(mesh, line, p=P, out=None):
    """Anchors from the part's own top surface up to the line, for the stretches of it that have the part
    below: [(body, stretch of the line)]. The tip welds to the edge as on the bed; the foot welds to the
    surface below with the same narrow strip (a tie pulls both ends: no gap and no interface layers as under a
    support), and half way up it is wider, so that it stands stiff and breaks at both ends."""
    import manifold3d as m3
    import trimesh
    Q = np.asarray(line, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    at_ = lambda t: np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
    tf = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / p["fit_step"])) + 1))
    out = outline(mesh) if out is None else out
    fits = [fit_foot(mesh, out, t, p) for t in at_(tf)]
    runs = [[]]
    for i, f in enumerate(fits):
        if f is None:
            runs.append([]); continue
        if runs[-1]:                                # a step of the surface below starts a new one
            a = fits[runs[-1][-1]]; tilt = max(np.sqrt(1 - n * n) / n for n in (min(a[3], 1.0), min(f[3], 1.0)))
            if abs(f[2] - a[2]) > 0.3 + tilt * np.hypot(f[0] - a[0], f[1] - a[1]):
                runs.append([])
        runs[-1].append(i)
    res = []
    for r in runs:
        if len(r) < 2:
            continue
        F = np.array([fits[i] for i in r]); T = tf[r]
        td = np.linspace(T[0], T[-1], max(2, int(np.ceil((T[-1] - T[0]) / p["draw_step"])) + 1))
        x, y, z0, nz, R = (np.interp(td, T, F[:, k]) for k in range(5)); tips = at_(td); rf = p["foot_r"]
        sph = lambda c, rad, n: m3.Manifold.sphere(float(rad), n).translate(tuple(map(float, c)))
        ts = [sph(t, p["tip_r"], 24) for t in tips]
        bs = [sph((a, b, (c + t[2]) / 2), q, 32) for a, b, c, t, q in zip(x, y, z0, tips, R)]
        dip = 0.05 + rf * np.sqrt(np.maximum(1 - nz * nz, 0)) / nz         # down to a sloping surface
        fs = [m3.Manifold.cylinder(float(d + 0.1), rf, rf, 24).translate((float(a), float(b), float(c - d)))
              for a, b, c, d in zip(x, y, z0, dip)]
        H = [m3.Manifold.batch_hull([q[i], q[i + 1], bs[i], bs[i + 1]]) for q in (ts, fs) for i in range(len(td) - 1)]
        o = m3.Manifold.batch_boolean(H, m3.OpType.Add).to_mesh()
        res.append((trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3], np.asarray(o.tri_verts), process=False), tips))
    return res


def anchor(mesh, line, p=P, cut=True, out=None, missing=None):
    """Tie along the whole anchor line (user: the whole seam, no gaps, it is a tie, not a support).
    Drops are fitted every fit_step along the line, interpolated every draw_step; the body is the
    union of hulls of consecutive (tip, bulb) pairs, so the contact runs along the line without a
    break and every horizontal section is a drop with its point on the line.
    missing: a list that gets the stretches (points) with no way to the bed, 3 mm and longer; they are left out."""
    import manifold3d as m3
    import trimesh
    Q = np.asarray(line, float)
    if Q[0, 2] > Q[-1, 2]:
        Q = Q[::-1]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    at_ = lambda t: np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
    tf = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / p["fit_step"])) + 1))
    out = outline(mesh) if out is None else out
    fits = []
    for t, tip in zip(tf, at_(tf)):
        fits.append(fit_tip(mesh, out, tip, p) if tip[2] >= p["tip_r"] else None)
    if missing is not None:                  # with the part below, not around it over the edge of what is below
        under = np.isfinite(covered(mesh, at_(tf))[0])
        fits = [None if f is not None and u and f[2] > 0 else f for f, u in zip(fits, under)]
    ok = [i for i, f in enumerate(fits) if f is not None]
    if not ok:
        if missing is not None and under.mean() > 0.5:
            missing.append(at_(np.linspace(0, L[-1], max(2, int(L[-1] / 0.4) + 1))))
        return None, []
    T = tf[ok]; C = np.array([fits[i][0] for i in ok]); R = np.array([fits[i][1] for i in ok])
    log = [(round(float(at_(tf[i:i + 1])[0, 2]), 1), round(float(fits[i][1]), 1), fits[i][2], fits[i][3]) for i in ok]
    td = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / p["draw_step"])) + 1))
    tips = at_(td)
    cx = np.interp(td, T, C[:, 0]); cy = np.interp(td, T, C[:, 1]); rr = np.interp(td, T, R)
    sph = lambda c, r, n: m3.Manifold.sphere(float(r), n).translate(tuple(map(float, c)))
    ts = [sph(t, p["tip_r"], 24) for t in tips]
    bs = [sph((x, y, 0.0), r, 40) for x, y, r in zip(cx, cy, rr)]
    lost = []
    if missing is not None:
        edge = [-1] + ok + [len(tf)]
        for i, j in zip(edge[:-1], edge[1:]):
            lo, hi = tf[max(i, 0)], tf[min(j, len(tf) - 1)]
            if j - i > 2 and hi - lo >= 3.0 and under[i + 1:j].mean() > 0.5:
                lost.append((lo, hi)); missing.append(at_(np.linspace(lo, hi, max(2, int((hi - lo) / 0.4) + 1))))
    inside = lambda t: any(a <= t <= b for a, b in lost)
    hulls = [m3.Manifold.batch_hull([ts[i], ts[i + 1], bs[i], bs[i + 1]]) for i in range(len(td) - 1)
             if not inside((td[i] + td[i + 1]) / 2)]
    if not hulls:
        return None, []
    body = m3.Manifold.batch_boolean(hulls, m3.OpType.Add).trim_by_plane((0, 0, 1), 0.0)
    if cut:
        part = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)))
        body = body - part
    o = body.to_mesh()
    body = trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3], np.asarray(o.tri_verts), process=False)  # merging float32 duplicates breaks the volume
    info = [[[*tips[i], p["tip_r"]], [cx[i], cy[i], 0.0, rr[i]]] for i in range(len(td))]
    for z, r, ov, gap in log:
        print(f"  z {z}: base R {r}, reach {ov}, gap {gap}")
    return body, info


def grid_step(mesh, budget=80000, lo=0.25, hi=1.0, layer=0.2):
    """XY cell of the shrink model: as fine as the voxel budget allows (60k voxels ~ 30-50 s)."""
    ext = mesh.extents; fill = max(0.05, min(1.0, abs(mesh.volume) / max(np.prod(ext), 1e-9)))
    a = np.sqrt(ext[0] * ext[1] * (ext[2] / layer) * fill / budget)
    return float(np.clip(np.ceil(a / 0.05) * 0.05, lo, hi))


MAX_LINES = 1000   # anchor lines of one object above which it is taken for a lattice or a texture
                   # (projects: up to ~200; the desiccant core lattice: 6470, hours of fitting, 10+ GB)


def open_below(mesh, lines, n=5, drop=0.25):
    """For each line, whether its anchor can reach the bed: straight down from some point of the
    line (just under it) nothing of the part is hit above the bed. A ceiling of a hole or a ledge
    over a lower ledge has the part under it: an anchor there would stand on the part, not on the
    bed (in a lattice hundreds of such ceilings, each one fitted for seconds)."""
    pts, of = [np.zeros((0, 3))], [np.zeros(0, int)]
    for i, line in enumerate(lines):
        Q = np.asarray(line, float)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        # not the very ends: there the ray may run along the side of what is below
        t = L[-1] * (np.arange(n) + 0.5) / n if L[-1] > 0 else np.zeros(1)
        q = np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)]); q = q[q[:, 2] > drop + 0.05]
        pts.append(q); of.append(np.full(len(q), i))
    pts, of = np.concatenate(pts), np.concatenate(of); opened = np.ones(len(lines), bool)          # no point left: at the bed already
    opened[of] = False
    for k in range(0, len(pts), 20000):                                                            # all lines in a few queries
        opened[of[k:k + 20000][~np.isfinite(covered(mesh, pts[k:k + 20000], drop)[0])]] = True
    return opened


def build_object(mesh, p=P, a=None, log=print, threads=None, model=False, progress=None, keep=None, made=None, asked=None):
    """Everything for one part (bed at z=0): where the slicer's support detection sees overhangs
    (overhangs.py; model=True: the shrink model's lift instead, minutes) -> seams and intermediate
    lines -> the raw anchor shape. progress(share, text) is told how far it got. keep(line): only these lines, the others are not built.
    asked(line): the user asked for this one, a line at a small shelf (overhangs.small_shelves) is built for it only.
    made: a dict kept by the caller for one part and one p: what was found and built in it is not done again.
    Returns (body or None, [line Nx3], info dict); info["bodies"]: each line's own anchor or None."""
    note = progress or (lambda *_: None)
    note(0.0, "finding the edges that curl up")
    import time
    import trimesh
    from keels import keels as find_keels, rims as find_rims
    from seam_lines import seams as find_seams, anchors as find_lines
    t0 = time.time(); tri_tree.of(mesh)                 # from here on the mesh casts its rays through the box tree
    a = a or grid_step(mesh)
    made = {} if made is None else made
    import overhangs
    if model:
        from curl_sim3d import simulate
        r = simulate(mesh, a=a)
    elif "found" not in made:
        xyz, lift = overhangs.points(mesh)
        r = dict(xyz=xyz, lift=lift, nvox=0)
    if "found" not in made:
        s = find_seams(mesh, r["xyz"], r["lift"], a=a)
        an = find_lines(s, p["spacing"], mesh, r["xyz"], r["lift"], a=a)
        lines = [np.asarray(q["pts"], float) for q in s] + [np.asarray(q["pts"], float) for q in an]
        ke = [np.asarray(q["pts"], float) for q in find_keels(mesh, lines, min_h=p["min_h"])]
        ke += [np.asarray(q["pts"], float) for q in find_rims(mesh, lines + ke, min_h=p["min_h"])]
        lines += ke                                             # smooth undersides: no edge to run a seam along
        lines = [q for q in lines if len(q)]
        made["found"] = (lines, overhangs.small_shelves(mesh, lines, p["shelf"], near=1.2 * a), s, an, ke, r["nvox"])
    lines, small, s, an, ke, nvox = made["found"]
    every = len(lines); lines = [q for q, x in zip(lines, small) if not x or (asked is not None and asked(q))]
    small = every - len(lines)
    low = [q for q in lines if q[:, 2].max() <= p["min_h"]]     # 1 mm and lower: no anchor (user, 2026-12-06)
    lines = [q for q in lines if q[:, 2].max() > p["min_h"]]
    found = len(lines)
    if keep is not None:
        lines = [q for q in lines if keep(q)]
    held = found - len(lines)
    opened = open_below(mesh, lines)
    over = [q for q, o in zip(lines, opened) if not o]          # the part itself is below
    lines = [q for q, o in zip(lines, opened) if o]
    if len(lines) > MAX_LINES:              # a lattice or a texture: every cell is an overhang
        log(f"anchors: {len(lines)} overhang edges with a way to the bed (over {MAX_LINES}): "
            f"a lattice or a texture, no anchors built")
        return None, [], dict(grid=a, voxels=nvox, seams=len(s), lines=len(an), keels=len(ke), model_s=round(time.time() - t0, 1),
                              anchors_s=0.0, bodies=[], low=len(low), closed=len(over), stood=0, small=small,
                              too_many=len(lines))
    out = outline(mesh)
    t1 = time.time()
    note(0.4, f"{len(s) + len(ke)} edges, {len(lines)} anchors: building them")

    def one(q):
        k = q.tobytes()
        if k not in made:
            m = []
            made[k] = (anchor(mesh, q, p, cut=False, out=out, missing=m if p["on_part"] else None)[0], m)
        return made[k]
    if threads and len(lines) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex:
            done = list(ex.map(one, lines))
    else:
        done = []
        for k, q in enumerate(lines):
            note(0.4 + 0.55 * k / len(lines), f"building anchor {k + 1} of {len(lines)}")
            done.append(one(q))
    bodies = [b for b, _ in done]
    lost = [q for _, m in done for q in m]       # stretches of a line with the part below, not the bed
    stood = 0
    if p["on_part"]:
        if len(over) <= MAX_LINES:
            for k, q in enumerate(over):
                note(0.95 + 0.04 * k / len(over), f"anchors on the part: edge {k + 1} of {len(over)}")
                if not boxed(mesh, q, p):
                    lost.append(q)
        for q in lost:
            k = b"stand" + q.tobytes()
            if k not in made:
                made[k] = stand(mesh, q, p, out)
            for b, ln in made[k]:
                lines.append(ln); bodies.append(b); stood += 1
    each = bodies                                # one per line, None where no anchor fitted
    bodies = [b for b in bodies if b is not None]
    body = (trimesh.boolean.union(bodies, engine="manifold") if len(bodies) > 1 else bodies[0]) if bodies else None
    info = dict(grid=a, voxels=nvox, seams=len(s), lines=len(an), keels=len(ke), model_s=round(t1 - t0, 1),
                anchors_s=round(time.time() - t1, 1), bodies=each, low=len(low), closed=len(over), stood=stood, held=held, small=small)
    log(f"anchors: grid {a} mm, {nvox} voxels, seams {len(s)}, intermediate {len(an)}, lowest lines {len(ke)}, "
        f"model {info['model_s']} s, bodies {info['anchors_s']} s")
    return body, lines, info


# Every anchor the detector finds (all edge seams + all intermediate lines) on each live example
# (tests/fixtures/curl), plus a tall one.
KINDS = [
    ("calib_c3_45", "all", 1, "chamfer at the bed"),
    ("chamfer_box", "all", 1, "chamfered box"),
    ("bevel", "all", 1, "bevel"),
    ("round_end_band", "all", 1, "round end, band"),
    ("round_end_thick", "all", 1, "round end"),
    ("round_corner_chamfer", "all", 1, "rounded corner"),
    ("wing", "all", 1, "ledge"),
    ("cantilever", "all", 1, "cantilever"),
    ("cantilever_tilt", "all", 1, "tilted cantilever"),
    ("slope_cove", "all", 1, "cove"),
    ("slope_round", "all", 1, "round cove"),
    ("bevel", "all", 3, "tall anchor"),
]


def kind_case(fix, lines, scale, p=P, cut=False):
    """Part and the raw anchor shape (union over its lines; the part is cut out later, per layer)."""
    import sys
    from pathlib import Path
    import trimesh
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "research"))
    from seam_lines import seams, anchors
    F = root / "tests" / "fixtures" / "curl"
    d = np.load(F / f"{fix}.npz"); m = trimesh.load(F / f"{fix}.ply", process=False); a = float(d["a"])
    s = seams(m, d["xyz"], d["lift"], a=a)
    an = anchors(s, None, m, d["xyz"], d["lift"], a=a)
    if lines == "all":
        lines = [("seam", i) for i in range(len(s))] + [("line", i) for i in range(len(an))]
    pts = [np.asarray((s if k == "seam" else an)[i]["pts"], float) * scale for k, i in lines]
    if scale != 1:
        m = m.copy(); m.apply_scale(scale)
    bodies = [anchor(m, q, p, cut=cut)[0] for q in pts]
    bodies = [b for b in bodies if b is not None]
    body = trimesh.boolean.union(bodies, engine="manifold") if len(bodies) > 1 else (bodies[0] if bodies else None)
    return m, body, pts


if __name__ == "__main__":
    import argparse, json
    from pathlib import Path
    import trimesh
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    o = ap.parse_args(); out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    parts, bodies, info = [], [], []
    x = y = row_h = 0.0; row_w, gap = 300.0, 12.0
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:                  # one case per core: the tall one sets the time
        built = list(ex.map(kind_case, *zip(*[(f, l, s) for f, l, s, _ in KINDS])))
    for (fix, lines, sc, title), (m, body, pts) in zip(KINDS, built):
        n = len(pts)
        lo, hi = m.bounds
        if body is not None:
            lo = np.minimum(lo, body.bounds[0]); hi = np.maximum(hi, body.bounds[1])
        sx, sy = hi[0] - lo[0], hi[1] - lo[1]
        if x and x + sx > row_w:
            x = 0.0; y += row_h + gap; row_h = 0.0
        sh = np.array([x - lo[0], y - lo[1], -m.bounds[0][2]])
        m = m.copy(); m.apply_translation(sh); parts.append(m)
        if body is not None:
            b = body.copy(); b.apply_translation(sh); bodies.append(b)
        key = f"{fix}_" + (lines if isinstance(lines, str) else "_".join(f"{k}{i}" for k, i in lines)) + (f"_x{sc}" if sc != 1 else "")
        info.append(dict(name=key, title=title, pos=[round(x, 3), round(y, 3)], shift=sh.round(3).tolist(),
                         size=[round(float(sx), 1), round(float(sy), 1)], curtains=n,
                         lines=[(q + sh).round(3).tolist() for q in pts]))
        print(f"{title}: lines {n}, shape volume {0 if body is None else body.volume:.0f} mm3")
        x += sx + gap; row_h = max(row_h, sy)
    trimesh.util.concatenate(parts).export(out / "cases.stl")
    trimesh.util.concatenate(bodies).export(out / "anchors.stl")
    (out / "layout.json").write_text(json.dumps(info))
