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
    tip_r=0.25,         # one line at the weld: two (0.4, as in tree supports) bake on too hard to break off (user, 2026-12-31)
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
    wall=0.47,          # half width an anchor has at the least, but for the first half millimetre: there and back with one line
    draw_step=0.4,      # spacing of drawn drops along the line, mm
    shelf=1.5,          # an overhang narrower than this gets no anchors, mm (overhangs.SHELF)
    min_h=1.0,          # no tip lower than this, mm
    low_h=3.0,          # a line from the bed up to no more than this and shorter than free_line gets no anchor, mm
    free_line=5.0,      # the shortest stretch of a line left beside a forbidden zone that gets an anchor, mm
    bulb_max=5.0,       # bulb radius range, mm
    bulb_min=0.6,
    row=8.5,            # lines side by side nearer than this are ties in a row: each gets a body of its own, clear of the next (beside)
    max_side=40.0,      # far side of the drop from vertical, deg (branch angle)
    overhang=0.0,       # how far the bulb may stick out of the top-view outline, mm
    overhang_steps=(0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.5),
    gap_steps=(0.35, 0.2, 0.1),
    open=((60.0, 1.2, 0), (38.0, 1.2, -1), (60.0, 4.0, 0), (50.0, 1.2, 0), (50.0, 99, 0), (45.0, 99, 0), (38.0, 1.2, 0),
          (35.0, 99, 0), (60.0, 0, 1), (45.0, 99, 1), (30.0, 99, 1)),
                        # (deg between the side of an anchor and the nearer of the part's two faces at the weld, mm it may stand out past
                        # the part's outline, how it goes: 0 straight, -1 the same but only down from a level edge, as under a chamfer,
                        # 1 bent), in the order they are tried (user, 2026-12-31): in the part's shade where that leaves it steeply
                        # enough; else out past it, no more than it takes; bent only where nothing straight fits: a bent one holds
                        # worse. Flatter than the last is not built: an anchor along a face bakes on and does not come off (six heads
                        # spoiled by 8-22 deg). The finished body is up to 10 deg nearer to the part than asked for here
    shade=1.2,          # mm an anchor with no room beside the part may still stand out past its outline
    neck=3.0,           # mm down from the line that a bent anchor leaves the part in that direction, thin; then it bends to its foot
    apart=(1.5, 1.0, 0.6, 0.35),     # mm between the part and the anchor away from the weld: next to a wall and along it, it bends over and bakes on (user, 2026-12-31)
    neck_lean=40.0,     # deg from vertical, the most a neck leans
    neck_grow=0.12,     # half width per mm
    spacing=10.0,       # widest gap between neighbouring lines of an edge, mm (ABS; the plugin sets it by filament)
    fit_step=1.5,       # drops fitted every 1.5 mm along the line, mm
    meet=4.0,           # where two lines run together at less than meet_deg only one goes on, the other ends this far from it, mm: at the
    meet_deg=55.0,      # sharp tip of a prow three anchors had grown into one and baked on, the tip came out as a lump (printed 2027-01-01;
                        # they touch from 3.8 mm). Edges that meet at 97-123 deg (heads) and ribs across a shelf's edge printed well
    between=True,       # the lines between those at the edges and corners (user, 2027-01-01); False = not them. A surface with no edge at all
                        # keeps its lines: nothing else holds it
    on_part=True,       # where the part itself is below: an anchor from its top surface (stand)
    foot_r=0.42,        # half width of such an anchor's foot: two lines, as the weld of the tip, so it comes off
    belly=2.5,          # the most it widens to half way up, mm
    bend=1.0,           # an anchor that gives more than this at its weld, mm per N, gets fins (brace); 0 = none. Orca's branches, 5 deg
                        # thicker downwards, give 0.2-0.5 at 40-100 mm
    closed=40.0,        # a gap with walls on two opposite sides nearer than this: a hole, a window, a slot
    narrow=8.0,         # walls nearer than this, or a free edge with a wall in half of it: nothing gets in to break an anchor out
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


def beyond(lines, bodies, past):
    """[(the anchor seen from above, its line)] of the anchors that stand out past the part (build_object's info["past"]):
    these are printed there too."""
    return [(outline(b), np.asarray(q, float)) for q, b in zip(lines, bodies or []) if b is not None and np.asarray(q).tobytes() in (past or {})]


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
    """out.buffer(-d), cached per outline: the same few radii repeat for every tip of a line. The outline is kept with
    its cache: once it is freed another part's outline can get the same id, and its anchors were fitted into this one."""
    own = _SHRINK.pop(id(out), None) or (out, {})
    _SHRINK[id(out)] = own                       # the last used at the end
    while len(_SHRINK) > 8:
        del _SHRINK[next(iter(_SHRINK))]
    k = round(float(d), 4)
    if k not in own[1]:
        import shapely
        g = out.buffer(-d)
        shapely.prepare(g)
        own[1][k] = g
    return own[1][k]


def fit_tip(mesh, out, tip, p=P, along=None, levels=()):
    """Best drop for a tip (tries): no overhang past the outline first, then a smaller gap, then a longer
    weld, only then overhang (user, 2026-12-06: minimal or no overhang past the outline seen from above; what
    is past it is not printed, so an anchor fitted there comes out torn).
    Same choice as calling fit_drop over tries(), but the work they share is done once: the candidate grid, the shrunk
    outlines (cached per outline), the containment test, and the distances from the axis of a drop to the part, which do
    not depend on its radius. A candidate that no radius and no weld length can save is told by every fourth of them.
    along, levels: the line's direction at the tip and entries of p["open"]: the drop's side stands off the part by the first
    of these angles there is room for; which one it was comes fifth."""
    import shapely
    zt = tip[2]; r0 = p["tip_r"]
    lean_max = zt * np.tan(np.radians(p["max_side"]))
    rs = np.arange(min(p["bulb_max"], lean_max), p["bulb_min"] - 1e-9, -0.1)
    g = np.linspace(-lean_max, lean_max, 25)
    cand = np.array([[tip[0] + dx, tip[1] + dy] for dx in g for dy in g if np.hypot(dx, dy) <= lean_max])
    if not len(cand) or not len(rs):
        return None
    dist = np.linalg.norm(cand - tip[:2], axis=1)
    side = np.degrees(np.arctan2(dist + rs[:, None] - r0, zt)) <= p["max_side"]     # far side of the drop from vertical
    ts = np.linspace(0, 1, 24); rough = np.arange(24) % 4 == 3
    rr = r0 + (rs[:, None] - r0) * ts                          # radius along the axis, by R
    long = np.hypot(dist, zt)                                  # of the axis
    todo = tries(p); frees = sorted({f for _, f, _ in todo}); least = min(gp for _, _, gp in todo)
    sd = np.zeros((len(cand), 24)); known = np.zeros(len(cand), bool)      # > 0 inside the part
    table = {f: np.full((len(rs), len(cand)), -np.inf) for f in frees}     # smallest clearance past the weld, by R and candidate
    held, orders, best = {}, {}, {}
    if along is None:
        wide = [(None, todo)]
    else:
        axis = np.column_stack([cand - tip[:2], np.full(len(cand), -zt)]) / long[:, None]
        open_ = _opens(mesh, tip, along, axis) - np.degrees(np.arctan((rs[:, None] - r0) / long))      # it widens on its way down
        wide = [(open_ >= a, [t for t in todo if t[0] <= past]) for a, past, _ in levels]

    def margins(free, idx, at):
        """(R, candidate): clearance of the drop where it is farther than `free` from the tip."""
        far = long[idx, None] * ts[at] - rr[:, None, at] > free
        m = np.where(far, -sd[np.ix_(idx, np.flatnonzero(at))] - rr[:, None, at], np.inf).min(2)
        return np.where(np.isinf(m), -np.inf if at.all() else np.inf, m)

    def ask(idx):
        idx = np.asarray(idx, np.int64); idx = idx[~known[idx]]
        if not len(idx):
            return
        known[idx] = True
        for at in (rough, ~rough):
            if not len(idx):
                return
            t = ts[at][None, :, None]
            q = tip * (1 - t) + np.column_stack([cand[idx], np.zeros(len(idx))])[:, None] * t
            sd[np.ix_(idx, np.flatnonzero(at))] = tri_tree.signed_distance(mesh, q.reshape(-1, 3)).reshape(len(idx), -1)
            if at is rough and len(idx) > 6:
                idx = idx[np.any([margins(f, idx, at).max(0) >= least for f in frees], axis=0)]
        for f in frees:
            table[f][:, idx] = margins(f, idx, np.ones(24, bool))

    def order(ov, ri):
        """Candidates of this radius, the nearest first (same order as fit_drop)."""
        if (ov, ri) not in orders:
            R = rs[ri]; key = round(float(R - ov), 4)
            if key not in held:
                sh = _shrunk(out, R - ov)
                held[key] = np.zeros(len(cand), bool) if sh.is_empty else shapely.contains_xy(sh, cand[:, 0], cand[:, 1])
            idx = np.nonzero(held[key] & side[ri] & (True if now is None else now[ri]))[0]
            orders[ov, ri] = idx[np.argsort(dist[idx])][:60]
        return orders[ov, ri]

    for level, (now, todo) in enumerate(wide):
        if now is not None and not now.any():
            continue
        orders.clear(); best.clear()
        ov, free, gap = todo[0]                       # the nearest places are mostly good: the rest is not asked then
        ri = next((ri for ri in range(len(rs)) if len(order(ov, ri))), None)
        if ri is not None:
            idx = order(ov, ri)[:6]; ask(idx); ok = table[free][ri, idx] >= gap
            if ok.any():
                return (cand[idx[ok.argmax()]], rs[ri], ov, gap) + ((level,) if along is not None else ())
        for ov, free, gap in todo:
            if (ov, free) not in best:
                every = [order(ov, ri) for ri in range(len(rs))]
                more = every if ov <= 0 else [order(o, ri) for o in {o for o, _, _ in todo if o >= ov} for ri in range(len(rs))]
                ask(np.unique(np.concatenate(more)))           # past the outline few places are new at every step: all steps at once
                best[ov, free] = np.array([table[free][ri, idx].max() if len(idx) else -np.inf for ri, idx in enumerate(every)])
            ok = best[ov, free] >= gap
            if ok.any():
                ri = int(ok.argmax()); idx = order(ov, ri)
                return (cand[idx[(table[free][ri, idx] >= gap).argmax()]], rs[ri], ov, gap) + ((level,) if along is not None else ())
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
    """Whether the gap under this line has walls on two opposite sides, `closed` mm apart or nearer, and is the
    ceiling of a hole or a window (carried at both ends, it sags and does not curl) or a place nothing can be broken
    out of. The free edge of a shelf with a post or a wall across from it is neither: it curls, and there is a way in."""
    Q = np.asarray(line, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    q = np.column_stack([np.interp(L[-1] * np.linspace(0.2, 0.8, n), L, Q[:, k]) for k in range(3)])
    z0, q = covered(mesh, q, drop)
    q = q[np.isfinite(z0)]; z0 = z0[np.isfinite(z0)]
    if not len(q):
        return False
    roof = q[:, 2].copy(); q[:, 2] = (q[:, 2] + z0) / 2
    a = np.pi * np.arange(16) / 8; D = np.column_stack([np.cos(a), np.sin(a), 0 * a])
    hit, ray, _ = mesh.ray.intersects_location(np.repeat(q, 16, 0), np.tile(D, (len(q), 1)))
    d = np.full(16 * len(q), np.inf)
    if len(ray):                                            # nothing around it at all: an empty answer has no columns
        np.minimum.at(d, ray, np.linalg.norm(hit - np.repeat(q, 16, 0)[ray], axis=1))
    d = d.reshape(-1, 16)
    shut = np.zeros(len(q), bool); u = np.linspace(0.15, 0.95, 6)
    for i, (c, r) in enumerate(zip(q, d)):
        for j in np.flatnonzero(r[:8] + r[8:] <= p["closed"]):
            if r[j] + r[j + 8] <= p["narrow"]:
                shut[i] = True; break
            s = np.vstack([c + D[k] * (r[k] * u)[:, None] for k in (j, j + 8)]); s[:, 2] = roof[i]
            top, ray, _ = mesh.ray.intersects_location(s, np.tile([0.0, 0.0, 1.0], (len(s), 1)))
            up = np.full(len(s), np.inf)
            if len(ray):
                np.minimum.at(up, ray, top[:, 2] - s[ray, 2])
            free = (up.reshape(2, -1) > 3.0)                    # no ceiling there, on the way to either wall
            side = (free.mean(1) > 0.3) & (r[[j, j + 8]] >= p["narrow"] / 2)
            if not side.any() or (r.max() < p["closed"] and not np.isinf(up.reshape(2, -1)[side]).any()):
                shut[i] = True; break
    return bool(shut.mean() > 0.5)


def _opens(mesh, tip, along, d, reach=(1.0, 2.0)):
    """Degrees between a sheet that goes from the line at `tip` (running `along`) in the directions d (unit, Nx3) and the
    nearest face of the part, measured across the line, `reach` mm away from it."""
    d = np.asarray(d, float); across = np.maximum(np.linalg.norm(np.cross(d, along), axis=1), 0.2); got = np.full(len(d), 90.0)
    low = 0.9 * tip[2] / np.maximum(-d[:, 2], 1e-6)              # not into the bed
    for k in reach:
        k = np.minimum(k, low)
        c = -tri_tree.signed_distance(mesh, tip + k[:, None] * d)
        got = np.minimum(got, np.degrees(np.arcsin(np.clip(c / (k * across), -1, 1))))
    return got


def _tangents(Q):
    """Unit tangents of a polyline at its points."""
    Q = np.asarray(Q, float)
    if len(Q) < 2:
        return np.tile([1.0, 0.0, 0.0], (len(Q), 1))
    d = np.gradient(Q, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]


def _ways(p=P, each=8.0, turn=15):
    """Directions a neck may take: straight down first, then more and more leaning."""
    lean = np.arange(each, p["neck_lean"] + 1e-9, each); a = np.arange(0, 360, turn)
    l = np.radians(np.r_[0, np.repeat(lean, len(a))]); a = np.radians(np.r_[0, np.tile(a, len(lean))])
    return np.column_stack([np.sin(l) * np.cos(a), np.sin(l) * np.sin(a), -np.cos(l)])


def open_run(mesh, line, p=P, step=1.0):
    """The longest stretch of the line where an anchor can leave the part as p["open"] asks at the least, or None where it
    is shorter than free_line and than half of the line."""
    Q = np.asarray(line, float)
    if len(Q) < 2:
        return Q
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, L[-1], max(3, int(np.ceil(L[-1] / step)) + 1)); q = np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
    D = _ways(p, 10.0, 30); least = p["open"][-1][0]
    ok = np.array([x[2] < p["min_h"] or _opens(mesh, x, u, D).max() >= least for x, u in zip(q, _tangents(q))])
    if ok.all():
        return Q
    x = np.flatnonzero(np.diff(np.r_[False, ok, False].astype(int))); runs = [(t[j - 1] - t[i], t[i], t[j - 1]) for i, j in zip(x[::2], x[1::2])]
    if not runs or max(runs)[0] < min(p["free_line"], 0.5 * L[-1]):
        return None
    _, a, b = max(runs); k = (L > a + 1e-6) & (L < b - 1e-6); at_ = lambda t: [np.interp(t, L, Q[:, k]) for k in range(3)]
    return np.vstack([at_(a), Q[k], at_(b)])


def fit_neck(mesh, out, tip, along, p=P, first=0):
    """An anchor for one tip in two pieces: a thin neck that leaves the line as square to the part as there is room for
    (p["open"], from its `first` entry on), and the drop from the end of the neck to the bed (fit_tip). Returns (end of the
    neck, its half width, foot centre, foot radius, how far past the outline, gap, entry of open) or None."""
    import shapely
    zt = float(tip[2]); h = min(p["neck"], 0.5 * zt); r0 = p["tip_r"]; rk = r0 + p["neck_grow"] * h
    D = _ways(p); off_line = np.linalg.norm(np.cross(D, along), axis=1); D = D[off_line >= 0.95 * off_line[0]]      # not along the line under itself
    h = min(h / max(off_line[0], 0.5), 0.5 * zt)                    # under a steep line it gets away from it slower
    K = tip + D * (h / -D[:, 2:]); lean = -D[:, 2]
    wide = _opens(mesh, tip, along, D)
    room = -tri_tree.signed_distance(mesh, K) - rk; ok = room >= p["gap_steps"][-1]
    under = shapely.contains_xy(_shrunk(out, p["lw"] / 2 - 0.02), K[:, 0], K[:, 1])
    off = np.where(under, 0.0, shapely.distance(shapely.points(K[:, :2]), out))
    q = dict(p, tip_r=rk, free=0.0, free_steps=()); known = {}
    for level, (a, past, bent) in enumerate(p["open"]):
        if level < first or bent <= 0:
            continue
        i = np.flatnonzero(ok & (wide >= a) & (off <= past))
        for k in i[np.lexsort((-lean[i], off[i].round(1)))][:5]:
            if (k, past) not in known:
                g = tuple(dict.fromkeys(min(x, float(room[k]) - 0.02) for x in p["apart"]))       # no nearer than the neck's end is
                known[k, past] = fit_tip(mesh, out, K[k], dict(q, overhang_steps=tuple(o for o in p["overhang_steps"] if o <= past) or (0.0,), gap_steps=g))
            f = known[k, past]
            if f is not None:
                return K[k], rk, f[0], f[1], max(float(off[k]), f[2]), f[3], level
    return None


def fit_way(mesh, out, tip, along, p=P, first=0):
    """An anchor for one tip: the first entry of p["open"], from `first` on, that there is room for, as fit_neck gives it. A
    straight one is the drop from the line to the bed (fit_tip); its "neck" is a point on its axis."""
    import shapely
    zt = float(tip[2]); r0 = p["tip_r"]; straight = sum(e[2] <= 0 for e in p["open"])
    if first < straight:
        free = float(np.clip(0.4 * zt, p["free"], 2.0)); gaps = p["apart"] if zt > 3 else (*p["apart"], *p["gap_steps"][1:])
        q = dict(p, free=free, free_steps=(1.5 * free,), gap_steps=gaps); f = None
        while f is None and first < straight:            # one run of entries of a kind after another
            down = p["open"][first][2] < 0; end = next(i for i in range(first, straight + 1) if i == straight or (p["open"][i][2] < 0) != down)
            f = None if down and abs(along[2]) > 0.26 else fit_tip(mesh, out, tip, q, along, p["open"][first:end])
            if f is None:
                first = end
        if f is not None:
            u = min(p["neck"], 0.5 * zt) / zt; c = np.r_[f[0], 0.0]
            return tip + u * (c - tip), r0 + u * (f[1] - r0), f[0], f[1], f[2], f[3], first + f[4]
    return fit_neck(mesh, out, tip, along, p, first)


def fit_foot(mesh, out, tip, p=P, along=None):
    """Where the anchor of this tip stands on the part: (x, y, height, normal z of the surface, half width half
    way up) or None. The widest middle first, then the foot nearest to the plumb line.
    along: the line's direction at the tip: it leaves the edge as square as p["open"] has room for (under the part)."""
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
    if along is None:
        sets = [np.ones(len(C), bool)]
    else:
        d = np.column_stack([C - tip[:2], -h / 2]); l = np.linalg.norm(d, axis=1); reach = tuple(min(x, 0.4 * float(h.min())) for x in (1.0, 2.0))
        wide = _opens(mesh, tip, along, d / l[:, None], reach); sets = [wide >= a for a in sorted({e[0] for e in p["open"]}, reverse=True)]
    k = 10; u = np.linspace(0, 1, k)                             # tip -> middle -> foot
    zm = z0 + h / 2; r0, rf = p["tip_r"], p["foot_r"]
    up = np.stack([np.stack([tip[i] + (c - tip[i]) * u for c in cs]) for i, cs in enumerate((C[:, 0], C[:, 1], zm))], -1)
    dn = np.stack([np.repeat(C[:, :1], k, 1), np.repeat(C[:, 1:], k, 1), zm[:, None] + (z0 - zm)[:, None] * u], -1)
    sd = -tri_tree.signed_distance(mesh, np.concatenate([up, dn], 1).reshape(-1, 3)).reshape(len(C), 2 * k)
    far = np.linalg.norm(up - tip, axis=2)
    most = np.minimum(p["belly"], rf + h / 2 * np.tan(np.radians(20.0)))
    for square in sets:
        if not square.any():
            continue
        for R in np.r_[np.arange(p["belly"], rf, -0.3), rf]:
            ru = r0 + (R - r0) * u; rd = R + (rf - R) * u
            # near the tip and the foot it touches the part on purpose
            clear = np.where(far - ru > p["free"], sd[:, :k] - ru, np.inf).min(1)
            lift = dn[:, :, 2] - z0[:, None]
            clear = np.minimum(clear, np.where(lift > rd / nz[:, None] + p["free"], sd[:, k:] - rd, np.inf).min(1))
            good = square & (clear >= p["gap_steps"][-1]) & (R <= most + 1e-9)
            good &= shapely.contains_xy(_shrunk(out, R), C[:, 0], C[:, 1]) if R > rf else True
            if good.any():
                i = int(np.argmax(good))
                return float(C[i, 0]), float(C[i, 1]), float(z0[i]), float(nz[i]), float(R)
    return None


def stand(mesh, line, p=P, out=None, feet=None):
    """Anchors from the part's own top surface up to the line, for the stretches of it that have the part
    below: [(body, stretch of the line)]. The tip welds to the edge as on the bed; the foot welds to the
    surface below with the same narrow strip (a tie pulls both ends: no gap and no interface layers as under a
    support), and half way up it is wider, so that it stands stiff and breaks at both ends.
    feet: a dict that gets, by the bytes of each stretch, where it stands: [(x, y, height, normal z of the surface)]."""
    import manifold3d as m3
    import trimesh
    Q = np.asarray(line, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    at_ = lambda t: np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
    tf = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / p["fit_step"])) + 1))
    out = outline(mesh) if out is None else out
    fits = [fit_foot(mesh, out, t, p, u) for t, u in zip(at_(tf), _tangents(at_(tf)))]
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
        T = tf[r]; F = even_stands(mesh, out, at_(T), T, np.array([fits[i] for i in r]), _tangents(at_(tf))[r], p)
        td = np.linspace(T[0], T[-1], max(2, int(np.ceil((T[-1] - T[0]) / p["draw_step"])) + 1))
        x, y, z0, nz, R = (np.interp(td, T, F[:, k]) for k in range(5)); tips = at_(td); rf = p["foot_r"]
        if feet is not None:
            feet[tips.tobytes()] = np.column_stack([x, y, z0, nz])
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


def beside(line, others, near=P["row"]):
    """For each point of the line, the plan distance to the nearest line that runs alongside it there (within 30 deg),
    inf from `near` up. A line that crosses or meets it at its end does not count."""
    import shapely
    Q = np.asarray(line, float)[:, :2]; got = np.full(len(Q), np.inf)
    d = np.gradient(Q, axis=0) if len(Q) > 1 else np.zeros_like(Q)
    pts = shapely.points(Q)
    for o in others:
        o = np.asarray(o, float)[:, :2]
        if len(o) < 2 or (o.max(0) + near < Q.min(0)).any() or (o.min(0) - near > Q.max(0)).any():
            continue
        s = shapely.linestrings(np.stack([o[:-1], o[1:]], 1)); r = shapely.distance(pts[:, None], s[None])
        k = r.argmin(1); r = r[np.arange(len(Q)), k]; u = (o[1:] - o[:-1])[k]
        n = np.linalg.norm(u, axis=1) * np.linalg.norm(d, axis=1)
        along = np.abs((u * d).sum(1)) >= np.cos(np.radians(30)) * n
        got = np.where(along & (n > 1e-9) & (r > 0.5) & (r < near), np.minimum(got, r), got)
    return got


def _eased(X, T, ok, turns=60, rounds=8):
    """Points fitted one by one along a line (X: a row each, at T along it), smoothed as organic supports smooth their branches
    (organic_smooth_branches_avoid_collisions): every point goes toward the middle of its neighbours on its own, as far as
    ok(all of them) lets that one go. Where one cannot go further it stays and the others are laid out between such points;
    one that has no room must not leave the whole line rough."""
    n = len(T); X = np.asarray(X, float).copy()
    if n < 3:
        return X
    w = 1 / np.maximum(np.diff(T), 1e-6); a = (w[:-1] / (w[:-1] + w[1:]))[:, None]
    still = np.zeros(n, bool)
    for _ in range(rounds):
        Y = X.copy()
        for _ in range(turns):
            Z = 0.5 * Y + 0.5 * np.vstack([Y[1], a * Y[:-2] + (1 - a) * Y[2:], Y[-2]])
            Y = np.where(still[:, None], Y, Z)
        good = ok(Y) | still
        if good.all():
            return Y
        best = np.where(good[:, None], Y, X); left = ~good
        for part in (0.6, 0.3):
            Z = X + part * (Y - X); k = left & ok(np.where(left[:, None], Z, best))
            best[k] = Z[k]; left &= ~k
        X = best; still |= ~good
    return X


def _least(r):
    """Each with its neighbours' smallest: a radius that sticks out between two smaller ones only makes the wall wave."""
    return np.minimum(r, np.minimum(np.r_[r[1:], np.inf], np.r_[np.inf, r[:-1]]))


def even_feet(mesh, out, tips, T, C, R, p=P, along=None):
    """The fitted drops of one line smoothed along it: fitted one by one they step in and out, and the wall goes in waves. A
    place moves only as far as it stays clear of the part, inside its outline and no flatter than max_side."""
    import shapely
    n = len(T)
    if n < 3:
        return C, R
    X = np.column_stack([C - tips[:, :2], R]); ts = np.linspace(0, 1, 24); r0 = p["tip_r"]

    def clear(X):
        c = tips[:, :2] + X[:, :2]; ends = np.column_stack([c, np.zeros(n)])
        ax = tips[:, None] * (1 - ts[None, :, None]) + ends[:, None] * ts[None, :, None]; rr = r0 + (X[:, 2:3] - r0) * ts
        far = np.linalg.norm(ax - tips[:, None], axis=2) - rr > p["free"]
        sd = -tri_tree.signed_distance(mesh, ax.reshape(-1, 3)).reshape(n, -1) - rr
        gap = np.where(far, sd, np.inf).min(1)
        past = shapely.area(shapely.difference(shapely.buffer(shapely.points(c), np.maximum(X[:, 2], 0.05)), out))
        side = np.degrees(np.arctan2(np.linalg.norm(X[:, :2], axis=1) + X[:, 2] - r0, tips[:, 2]))
        if along is None:
            return gap, past, side, np.full(n, 90.0)
        d = ends - tips; l = np.linalg.norm(d, axis=1)
        wide = np.array([_opens(mesh, tips[i], along[i], d[i:i + 1] / l[i])[0] for i in range(n)]) - np.degrees(np.arctan((X[:, 2] - r0) / l))
        return gap, past, side, wide
    g0, p0, s0, w0 = clear(X); least = min(p["gap_steps"])

    def ok(X):
        g, q, side, wide = clear(X)
        return (g >= np.minimum(g0, least) - 1e-6) & (q <= p0 + 0.02) & (side <= np.maximum(s0, p["max_side"]) + 1e-6) & (wide >= w0 - 5)
    X = _eased(np.column_stack([X[:, :2], _least(X[:, 2])]), T, ok)
    return tips[:, :2] + X[:, :2], X[:, 2]


def even_necks(mesh, tips, ways, K, p=P):
    """The ends of the necks smoothed along the line, where they stay as open to the part as they were, or nearly."""
    n = len(K)
    if n < 3:
        return K
    X = K - tips

    def wide(X):
        d = X / np.linalg.norm(X, axis=1)[:, None]
        return np.array([_opens(mesh, tips[i], ways[i], d[i:i + 1])[0] for i in range(n)])
    w0 = wide(X); need = p["tip_r"] + p["neck_grow"] * -X[:, 2] + p["gap_steps"][-1]; Z = X[:, 2:]
    ok = lambda q: (wide(np.column_stack([q, Z])) >= w0 - 6) & (-tri_tree.signed_distance(mesh, tips + np.column_stack([q, Z])) >= need - 1e-6)
    T = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tips, axis=0), axis=1))]
    return tips + np.column_stack([_eased(X[:, :2], T, ok), Z])


def even_stands(mesh, out, tips, T, F, ways, p=P):
    """The feet of the anchors on the part (fit_foot: x, y, height, normal z, half width half way up), smoothed the same way.
    The height of the surface is taken anew under each foot that has moved."""
    import shapely
    n = len(F)
    if n < 3:
        return F
    k = 10; u = np.linspace(0, 1, k); r0, rf = p["tip_r"], p["foot_r"]; got = {}

    def at(X):
        key = X.tobytes()
        if key not in got:
            c = tips[:, :2] + X[:, :2]; z0, nz = _below(mesh, np.column_stack([c, tips[:, 2] - 0.05])); got[key] = (c, z0, nz)
        return got[key]

    def look(X):
        c, z0, nz = at(X); R = X[:, 2]; fine = np.isfinite(z0) & (nz >= STAND["flat"]); z0 = np.where(fine, z0, 0.0); nz = np.where(fine, nz, 1.0)
        h = tips[:, 2] - z0; mid = np.column_stack([c, z0 + h / 2])
        up = tips[:, None] + (mid - tips)[:, None] * u[None, :, None]; dn = mid[:, None] + (np.column_stack([c, z0]) - mid)[:, None] * u[None, :, None]
        sd = -tri_tree.signed_distance(mesh, np.concatenate([up, dn], 1).reshape(-1, 3)).reshape(n, 2 * k)
        ru = r0 + (R - r0)[:, None] * u; rd = R[:, None] + (rf - R)[:, None] * u
        clear = np.where(np.linalg.norm(up - tips[:, None], axis=2) - ru > p["free"], sd[:, :k] - ru, np.inf).min(1)
        clear = np.minimum(clear, np.where(dn[:, :, 2] - z0[:, None] > rd / nz[:, None] + p["free"], sd[:, k:] - rd, np.inf).min(1))
        past = shapely.area(shapely.difference(shapely.buffer(shapely.points(c), np.maximum(R, rf)), out))
        d = np.column_stack([X[:, :2], -h / 2]); l = np.linalg.norm(d, axis=1)
        wide = np.array([_opens(mesh, tips[i], ways[i], d[i:i + 1] / l[i], (min(1.0, 0.4 * h[i]), min(2.0, 0.4 * h[i])))[0] for i in range(n)])
        return np.where(fine, clear, -np.inf), past, wide, np.linalg.norm(X[:, :2], axis=1) / np.maximum(h, 1e-6)
    X0 = np.column_stack([F[:, :2] - tips[:, :2], F[:, 4]]); c0, p0, w0, l0 = look(X0); lean = np.tan(np.radians(STAND["lean"]))

    def ok(X):
        c, q, wide, l = look(X); z = at(X)[1]; stepped = np.abs(z - F[:, 2]) > 0.3 + np.hypot(*(X - X0)[:, :2].T)     # over the edge of what is below
        return (c >= np.minimum(c0, p["gap_steps"][-1]) - 1e-6) & (q <= p0 + 0.02) & (wide >= w0 - 5) & (l <= np.maximum(l0, lean) + 1e-6) & ~stepped
    X = _eased(np.column_stack([X0[:, :2], np.maximum(_least(X0[:, 2]), rf)]), T, ok); c, z0, nz = at(X)
    return np.column_stack([c, z0, nz, X[:, 2]])


KNOTS = np.linspace(0.0, 1.0, 9) ** 1.4          # of the way down, where a curtain may bend: closer together at the weld


def _run(T, v, up=None, turns=12, slope=0.3):
    """Widths along the line without waves: no wider than `slope` per mm more than any other place, then smoothed below that."""
    T = np.asarray(T, float); v = np.asarray(v, float); d = np.abs(T[:, None] - T[None]) * slope
    low = (v[None] + d[..., None] if v.ndim > 1 else v[None] + d).min(1); out = low.copy()
    for _ in range(turns if len(T) > 2 else 0):
        out = np.minimum(low, 0.5 * out + 0.25 * (np.concatenate([out[1:2], out[:-1]]) + np.concatenate([out[1:], out[-2:-1]])))
    return out


def curtain(mesh, out, tips, T, D, R, past, p=P):
    """_hang from two starts: one lean for the whole line, the middle one of those fitted (under an edge alike on both sides
    they go now left, now right), and each place as it was fitted. The first one wherever it finds as much room."""
    best = None
    for start in (np.repeat(np.median(D, 0)[None], len(T), 0), D):
        got = _hang(mesh, out, tips, T, start, R, past, p)
        if best is None or got[2] < best[2] - 0.05 * len(T):
            best = got
        if best[2] <= 0.02 * len(T):
            break
    return best[:2]


def _hang(mesh, out, tips, T, D, R, past, p=P, turns=90):
    """An anchor as a curtain that hangs from its line: at every place T of the line and every depth KNOTS of the way to the
    bed an offset from the plumb line and a half width. It starts as the anchors fitted one by one (D: offsets, R: half width
    at the bed) and is drawn out smooth both along the line and on its way down, as organic supports do with their branches:
    every point goes toward the middle of its neighbours, is pushed off the part where it comes too near, leans no more than
    `angle`, and stays within the outline but for `past` mm, place by place. The weld does not move: it is the line itself.
    Returns (offsets, half widths, mm in all it lacks to stand clear)."""
    import shapely
    n, K = len(T), len(KNOTS); h = tips[:, 2:3] * KNOTS; z = tips[:, 2:3] - h; r0 = p["tip_r"]
    D = np.array(D, float); R = _run(T, R)[:, None]; W = r0 + (R - r0) * KNOTS
    least = np.minimum(np.maximum(0.5 * h, 0.7 * h - 0.05), W + 0.8); lim = np.tan(np.radians(p["angle"]))
    allow = (past[None] - 0.5 * np.abs(T[:, None] - T[None])).max(1)[:, None] - W          # how far the axis may be outside the outline
    a = (1 / np.maximum(np.diff(T), 1e-6)) if n > 1 else np.zeros(0); tree = tri_tree.of(mesh)
    low, high = h[:, 1:-1] - h[:, :-2], h[:, 2:] - h[:, 1:-1]; b = (high / np.maximum(low + high, 1e-9))[..., None]

    def room(D):
        """Distance to the part (< 0 in it) and the way off it, seen from above."""
        P_ = np.dstack([tips[:, None, :2] + D, z]); q = P_[:, 1:].reshape(-1, 3); d = -tri_tree.signed_distance(mesh, q)
        c = tree.nearest(q)[1]; g = (q - c) * np.where(d < 0, -1.0, 1.0)[:, None]; g = g[:, :2] / np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]
        return d.reshape(n, K - 1), g.reshape(n, K - 1, 2)

    def shade(D):
        x = shapely.points((tips[:, None, :2] + D[:, 1:]).reshape(-1, 2)); s = shapely.distance(x, out.exterior if out.geom_type == "Polygon" else out.boundary)
        s = np.where(shapely.contains(out, x), -s, s); w = shapely.get_coordinates(shapely.shortest_line(x, out.boundary)).reshape(-1, 2, 2); v = (w[:, 1] - w[:, 0]) * np.where(s < 0, -1.0, 1.0)[:, None]
        return s.reshape(n, K - 1), (v / np.maximum(np.abs(s), 1e-9)[:, None]).reshape(n, K - 1, 2)
    shapely.prepare(out); first = room(D)[0]; must = least[:, 1:]; least = np.minimum(must, np.maximum(first, 0.0) + 0.3); s0 = shade(D)[0]; allow = allow[:, 1:]
    for turn in range(turns):
        if turn % 6 == 0:
            at = D.copy(); d, g = room(D); s, v = shade(D)
        if n > 1:
            w = a[:, None, None]; m = np.zeros_like(D); k = np.zeros((n, 1, 1)); m[1:] += w * D[:-1]; k[1:] += w; m[:-1] += w * D[1:]; k[:-1] += w
            D = 0.5 * D + 0.5 * m / k
        D[:, 1:-1] += 0.4 * (b * D[:, :-2] + (1 - b) * D[:, 2:] - D[:, 1:-1])
        D[:, -1] += 0.15 * (D[:, -2] + (D[:, -2] - D[:, -3]) * (h[:, -1] - h[:, -2])[:, None] / np.maximum(h[:, -2] - h[:, -3], 1e-9)[:, None] - D[:, -1])
        e = D[:, 1:] - at[:, 1:]; lack = least - (d + (e * g).sum(2)); D[:, 1:] += np.clip(lack, 0, 0.3)[..., None] * g
        e = D[:, 1:] - at[:, 1:]; over = s + np.einsum("ijk,ijk->ij", e, -v) - allow; D[:, 1:] += np.clip(over, 0, 0.3)[..., None] * v
        D[:, 0] = 0
        for k in range(1, K):
            e = D[:, k] - D[:, k - 1]; m = np.linalg.norm(e, axis=1); D[:, k] = D[:, k - 1] + e * np.minimum(1, lim * (h[:, k] - h[:, k - 1]) / np.maximum(m, 1e-9))[:, None]
    d = room(D)[0]; s = shade(D)[0]
    W[:, 1:] = np.minimum(W[:, 1:], np.maximum(np.minimum(d - np.minimum(0.35, 0.5 * h[:, 1:] * 0.5), (past[None] - 0.5 * np.abs(T[:, None] - T[None])).max(1)[:, None] + 0.3 - s), r0))
    W = np.maximum(_run(T, W), np.minimum(r0 + 0.5 * np.maximum(h - 0.35, 0), p["wall"]))           # a loop of two lines fits in from three layers under the weld on
    for k in range(K - 2, 0, -1):                # no thicker up than it is below it
        W[:, k] = np.minimum(W[:, k], np.maximum(W[:, k + 1], r0))
    return D, W, float(np.maximum(must - d, 0).max(1).sum() + np.maximum(s - np.maximum(allow, -0.3), 0).max(1).sum())


def _bends_at(D, h, near=0.05):
    """The knots a curtain needs: those between which it runs straight, in every place along the line, are left out."""
    K = D.shape[1]; keep = {0, K - 1}; todo = [(0, K - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        u = ((h[:, i + 1:j] - h[:, i:i + 1]) / np.maximum(h[:, j:j + 1] - h[:, i:i + 1], 1e-9))[..., None]
        e = np.abs(D[:, i + 1:j] - (D[:, i:i + 1] * (1 - u) + D[:, j:j + 1] * u)).max((0, 2)); k = int(e.argmax())
        if e[k] > near:
            keep.add(i + 1 + k); todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return sorted(keep)


def anchor(mesh, line, p=P, cut=True, out=None, missing=None, others=(), past=None):
    """Tie along the whole anchor line (user: the whole seam, no gaps, it is a tie, not a support).
    Drops are fitted every fit_step along the line, interpolated every draw_step; the body is the
    union of hulls of consecutive (tip, bulb) pairs, so the contact runs along the line without a
    break and every horizontal section is a drop with its point on the line.
    missing: a list that gets the stretches (points) with no way to the bed, 3 mm and longer; they are left out.
    others: the part's other lines. In a row of ties the bodies stay clear of each other all the way down: run together they
    are one hollow box, and higher up, where they part, their walls have nothing to start on.
    past: a list that gets how far this anchor stands out past the part's outline, if it does."""
    import manifold3d as m3
    import trimesh
    Q = np.asarray(line, float)
    if Q[0, 2] > Q[-1, 2]:
        Q = Q[::-1]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    at_ = lambda t: np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
    tf = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / p["fit_step"])) + 1))
    out = outline(mesh) if out is None else out
    fits = []; slims = []; ways = _tangents(at_(tf))
    row = beside(at_(tf), others, p["row"])
    for tip, r, way in zip(at_(tf), row, ways):
        slims.append(p if np.isinf(r) else dict(p, bulb_max=max(p["bulb_min"], min(p["bulb_max"], (r - 1.4) / 3))))   # one at an edge leans inwards by its width
        fits.append(fit_way(mesh, out, tip, way, slims[-1]) if tip[2] >= p["tip_r"] else None)
    level = [f[6] for f in fits if f is not None]
    if len(level) > 2:                       # one lean for the whole line, but for the few tips with less room
        level = int(np.percentile(level, 80, method="lower"))
        fits = [f if f is None or f[6] >= level else fit_way(mesh, out, tip, way, q, level) or f for f, tip, way, q in zip(fits, at_(tf), ways, slims)]
    if missing is not None:                  # with the part below, not around it over the edge of what is below
        under = np.isfinite(covered(mesh, at_(tf))[0])
        fits = [None if f is not None and u and f[4] > 0 else f for f, u in zip(fits, under)]
    ok = [i for i, f in enumerate(fits) if f is not None]
    if not ok:
        if missing is not None and under.mean() > 0.5:
            missing.append(at_(np.linspace(0, L[-1], max(2, int(L[-1] / 0.4) + 1))))
        return None, []
    T = tf[ok]; K, C, R = (np.array([fits[i][k] for i in ok]) for k in (0, 2, 3)); RK = np.array([fits[i][1] for i in ok])
    log = [(round(float(at_(tf[i:i + 1])[0, 2]), 1), round(float(fits[i][3]), 1), fits[i][4], fits[i][5]) for i in ok]
    if past is not None and max(f[2] for f in log) > 0:
        past.append(max(f[2] for f in log))
    tips = at_(T); h = tips[:, 2:3] * KNOTS; dk = K - tips; u = np.clip(h / np.maximum(-dk[:, 2:3], 1e-6), 0, None); D = np.empty((len(T), len(KNOTS), 2))
    for k in range(2):                       # as fitted: by the end of its neck to the bed
        D[..., k] = np.where(u <= 1, u * dk[:, k:k + 1], dk[:, k:k + 1] + (C[:, k:k + 1] - tips[:, k:k + 1] - dk[:, k:k + 1]) * (h + dk[:, 2:3]) / np.maximum(tips[:, 2:3] + dk[:, 2:3], 1e-6))
    cap = np.minimum(tips[:, 2] * np.tan(np.radians(p["max_side"])), [slims[i]["bulb_max"] for i in ok]); R = np.maximum(R, np.minimum(np.median(R), cap))
    D, W = curtain(mesh, out, tips, T, D, R, np.array([max(f[2], 0.0) for f in log]), p)
    td = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / p["draw_step"])) + 1)); tips = at_(td)
    at_d = lambda v: np.column_stack([np.interp(td, T, v[:, k]) for k in range(v.shape[1])])
    dx, dy, W = at_d(D[..., 0]), at_d(D[..., 1]), at_d(W); h = tips[:, 2:3] * KNOTS
    need = sorted({*_bends_at(np.dstack([dx, dy]), h), *_bends_at(W[..., None], h, 0.08)})
    X = np.dstack([tips[:, :1] + dx, tips[:, 1:2] + dy, tips[:, 2:3] - h])[:, need]; W = W[:, need]
    sph = lambda c, r, n: m3.Manifold.sphere(float(r), n).translate(tuple(map(float, c)))
    rows = [[sph(c, r, 24 if k < len(need) - 1 else 40) for c, r in zip(X[:, k], W[:, k])] for k in range(len(need))]
    lost = []
    if missing is not None:
        edge = [-1] + ok + [len(tf)]
        for i, j in zip(edge[:-1], edge[1:]):
            lo, hi = tf[max(i, 0)], tf[min(j, len(tf) - 1)]
            if j - i > 2 and hi - lo >= 3.0 and under[i + 1:j].mean() > 0.5:
                lost.append((lo, hi)); missing.append(at_(np.linspace(lo, hi, max(2, int((hi - lo) / 0.4) + 1))))
    inside = lambda t: any(a <= t <= b for a, b in lost)
    hulls = [m3.Manifold.batch_hull([a[i], a[i + 1], b[i], b[i + 1]]) for i in range(len(td) - 1)
             if not inside((td[i] + td[i + 1]) / 2) for a, b in zip(rows[:-1], rows[1:])]
    if not hulls:
        return None, []
    body = m3.Manifold.batch_boolean(hulls, m3.OpType.Add).trim_by_plane((0, 0, 1), 0.0)
    if cut:
        part = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)))
        body = body - part
    o = body.to_mesh()
    body = trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3], np.asarray(o.tri_verts), process=False)  # merging float32 duplicates breaks the volume
    info = [[[*c, r] for c, r in zip(X[i], W[i])] for i in range(len(td))]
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


BRACE = dict(e=2000.0, over=15.0, slope=0.15, half=0.42, step=0.5, times=4)       # MPa; mm of free height; fin: half width per mm down, half thickness


def _solid_of(mesh):
    """_solid of the part, built once (do not move the mesh after that); None if it is no closed body."""
    import manifold3d as m3
    if "_solid" not in mesh.__dict__:
        s = _solid(mesh); mesh.__dict__["_solid"] = s if s.status() == m3.Error.NoError and not s.is_empty() else None
    return mesh.__dict__["_solid"]


def _solid(mesh):
    import manifold3d as m3
    return m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)))


def _bends(solid, z0, z1, n=12, p_lw=P["lw"]):
    """How far the anchor (manifold) gives at height z1 under 1 N there, standing on z0: (mm, the plan direction it gives
    in most, points of its axis). Printed it is a shell one line thick. None where a section is missing."""
    import manifold3d as m3
    zs = z0 + (z1 - z0) * (np.arange(n) + 0.5) / n; C = np.zeros((2, 2)); mid = []
    for z in zs:
        A, S, M = 0.0, np.zeros(2), np.zeros((2, 2))
        c = solid.slice(float(z)).simplify(0.03); c = c - c.offset(-p_lw, m3.JoinType.Miter)
        for a in c.to_polygons():                               # holes go the other way round: they subtract
            b = np.roll(a, -1, 0); k = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]; m = a + b
            A += k.sum() / 2; S += (m * k[:, None]).sum(0) / 6
            M += (a * k[:, None]).T @ a / 24 + (b * k[:, None]).T @ b / 24 + (m * k[:, None]).T @ m / 24
        if A < 1e-3:
            return None
        c = S / A; mid.append(c)
        C += (z1 - z) ** 2 * np.linalg.inv(M - A * np.outer(c, c) + 1e-6 * np.eye(2)) / BRACE["e"] * (z1 - z0) / n
    w, v = np.linalg.eigh(C)
    return float(w[1]), v[:, 1], np.array(mid)


def _fin(mesh, at, way, z1, on_bed, out, others, p):
    """An upright fin two lines thick through the plan point `at` along `way`, as wide as 2 * slope * the distance from its
    top z1, down to the bed or to the part under it. It ends where it would come near the part or another anchor's
    line, leave the outline, or where the surface under it steps. None: no room."""
    import manifold3d as m3
    import shapely
    from shapely.geometry import Polygon
    st, half = BRACE["step"], BRACE["half"]; way = way / np.linalg.norm(way)
    reach = np.arange(0.0, BRACE["slope"] * z1 + 1e-9, st); u = np.r_[-reach[:0:-1], reach]
    xy = at + u[:, None] * way; top = z1 - np.abs(u) / BRACE["slope"]
    ok = shapely.contains_xy(_shrunk(out, half), xy[:, 0], xy[:, 1])
    if others:
        near = shapely.distance(shapely.points(xy)[:, None], np.array(others)[None]).min(1); ok &= near > 1.5
    floor, nz = _below(mesh, np.column_stack([xy, np.full(len(u), z1 - 0.05)]))
    if on_bed:
        ok &= ~np.isfinite(floor); floor = np.zeros(len(u))
    else:
        ok &= np.isfinite(floor) & (nz >= STAND["flat"]); floor = np.where(ok, floor, 0.0)
    ok &= top - floor > 1.0
    cols = [np.arange(f + (0.3 if on_bed else half + p["free"]), t, 1.0) if k else np.zeros(0) for f, t, k in zip(floor, top, ok)]
    pts = np.vstack([np.column_stack([np.repeat(q[None], len(c), 0), c]) for q, c in zip(xy, cols)] + [np.zeros((0, 3))])
    if not len(pts):
        return None
    sd = -tri_tree.signed_distance(mesh, pts); at_col = np.repeat(np.arange(len(u)), [len(c) for c in cols])
    ok[at_col[sd < half + p["gap_steps"][-1]]] = False
    c = len(reach) - 1; near = np.nonzero(ok[max(c - 2, 0):c + 3])[0] + max(c - 2, 0)     # the anchor is wide enough to meet it a mm off
    if not len(near):
        return None
    a = b = int(near[np.abs(near - c).argmin()])
    while a > 0 and ok[a - 1] and abs(floor[a - 1] - floor[a]) <= st + 1e-6:
        a -= 1
    while b < len(u) - 1 and ok[b + 1] and abs(floor[b + 1] - floor[b]) <= st + 1e-6:
        b += 1
    if b - a < 3:
        return None
    k = np.arange(a, b + 1); low = floor[k] - (0.0 if on_bed else 0.05)
    ring = np.vstack([np.column_stack([u[k], low]), np.column_stack([u[k], top[k]])[::-1]])
    P2 = Polygon(ring)
    if not P2.is_valid:
        return None
    ring = np.asarray(shapely.geometry.polygon.orient(P2).exterior.coords)[:-1]
    # drawn in the (along, up) plane, put upright: x along `way`, y up, z across
    f = m3.CrossSection([ring]).extrude(2 * half).translate((0, 0, -half))
    n = np.array([way[1], -way[0]])
    return f.transform(np.array([[way[0], 0, n[0], at[0]], [way[1], 0, n[1], at[1]], [0, 1, 0, 0]]))


def brace(mesh, body, line, out, others=(), p=P):
    """The anchor with fins where it is so tall and slim that the nozzle would push it aside before it reaches the edge.
    Returns (body, how far it gives per N before and after)."""
    import shapely
    import trimesh
    if body is None or not p["bend"]:
        return body, None
    z0, z1 = float(body.bounds[0][2]), float(np.min(np.asarray(line)[:, 2])) - 0.5; on_bed = z0 < 0.2
    if z1 - z0 < BRACE["over"]:
        return body, None
    solid = _solid(body); g = _bends(solid, z0 + 0.1, z1)
    if g is None:
        return body, None
    first = g[0]; seen = [shapely.linestrings(np.asarray(o, float)[:, :2]) for o in others if len(o) > 1 and np.max(np.asarray(o)[:, 2]) > z0 + 1]
    own = shapely.linestrings(np.asarray(line, float)[:, :2]) if len(line) > 1 else shapely.points(np.asarray(line, float)[0, :2])
    seen = [o for o in seen if o.distance(own) > 1.5]           # one that meets this line runs into it anyway
    for _ in range(BRACE["times"]):
        if g[0] <= p["bend"]:
            break
        best = None; mid = g[2]
        for near in ((seen, ()) if seen else ((),)):            # where it cannot stand alone it leans on the next ones
            for a in np.radians((0, 30, -30)):
                for c in (mid[0], mid[len(mid) // 3], mid[len(mid) // 2]):
                    if best is not None and best[1][0] <= p["bend"]:
                        continue
                    f = _fin(mesh, c, np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ g[1], z1, on_bed, out, near, p)
                    if f is None:
                        continue
                    b = solid + f; h = _bends(b, z0 + 0.1, z1)
                    if h is not None and (best is None or h[0] < best[1][0]):
                        best = (b, h)
            if best is not None and best[1][0] <= max(p["bend"], 0.5 * g[0]):
                break
        if best is None or best[1][0] > 0.9 * g[0]:
            break
        solid, g = best
    if g[0] < first:
        o = solid.to_mesh(); body = trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3], np.asarray(o.tri_verts), process=False)
    return body, (first, g[0])


def _limp(built, limp, body, p):
    """How many of the anchors found `limp` on their own stay so together with those they have grown into."""
    todo = [(np.asarray(q), b) for q, b in built if np.asarray(q).tobytes() in limp]
    if not todo:
        return 0
    parts = _solid(body).decompose(); at = [np.asarray(o.to_mesh().vert_properties)[:, :3] for o in parts]; left = 0
    for q, b in todo:
        tip = q[int(q[:, 2].argmin())]; z0 = float(b.bounds[0][2])
        own = parts[int(np.argmin([np.linalg.norm(v - tip, axis=1).min() for v in at]))]
        g = _bends(own, z0 + 0.1, float(tip[2]) - 0.5)
        left += g is None or g[0] > 3 * p["bend"]
    return left


def _past(body, mesh, out):
    """Is next to nothing of the anchor left beside the part and inside its outline? A single thin line leaning along the
    wall would be printed, which holds nothing."""
    from gcode_anchors import LW, _whole, polys, sections
    top = body.bounds[1][2]; inside = _shrunk(out, -0.05); part = _solid_of(mesh)
    for z in (max(0.03 * top, 0.1), 0.3 * top):
        sec = sections(body, [z])[0]
        if sec is None:
            continue
        own = sections(mesh, [z])[0] if part is None else _whole(part.slice(float(z)).to_polygons()) if not part.slice(float(z)).is_empty() else None
        left = sec.intersection(inside) if own is None else sec.intersection(inside).difference(own)
        if left.area > 0.25 * sec.area or any(not g.buffer(-LW / 2).is_empty for g in polys(left)):
            return False
    return True


HANG = 3.0         # mm of an intermediate line that has to hang itself, or half of it


def _hanging(lines, xyz, near=1.0):
    """The intermediate lines that run where the surface itself hangs. The faces of a surface are taken together, and one
    hanging edge or face of it would have lines put on the steep ones too (dodecahedron heads, 2026-12-31: lines up
    faces of 65-80 degrees)."""
    import overhangs
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz); out = []
    for q in lines:
        c = np.asarray(_resample(np.asarray(q["pts"], float), 0.3), float); hit = tree.query(c)[0] <= near
        if len(c) > 1:                                  # and is no steeper there than what hangs: it runs up the face
            d = np.gradient(c, axis=0); hit &= np.degrees(np.arctan2(np.abs(d[:, 2]), np.hypot(d[:, 0], d[:, 1]))) <= overhangs.DEFAULT_DEG + 0.5
        if hit.sum() * 0.3 >= min(HANG, 0.5 * 0.3 * len(c)):
            out.append(q)
    return out


def _clear(q, no, enters, build, least):
    """The longest stretch of the line q, `least` mm or more, that keeps itself and its anchor out of the forbidden zone
    `no` (enters(anchor): what of it is in the closed bodies of the zone, outside of the part), or None. One anchor to a
    line: stubs on both sides of a ring hold nothing."""
    size = lambda c: float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    todo = [(np.inf, 0, 0, np.asarray(q, float))]; n = 0
    while todo:
        k = max(range(len(todo)), key=lambda k: (todo[k][0], -todo[k][1])); _, _, depth, q = todo.pop(k)
        c = np.asarray(_resample(q, 0.3), float); c = np.vstack([q[:1], c, q[-1:]]) if len(c) > 1 else q
        bad = no.hits(c)
        if not bad.any():
            b, axis, _ = build(q); x = enters(b)
            if x is None:
                return q
            if depth >= 6:
                continue
            v = np.asarray(x.to_mesh().vert_properties)[:, :3]
            A = np.array([a[0][:3] for a in axis]); far = np.full((len(v), len(A)), np.inf)
            for k in range(len(axis[0]) - 1):                    # the anchor is the hull of these
                s = np.array([a[k][:3] for a in axis]); d = np.array([a[k + 1][:3] for a in axis]) - s
                u = np.clip(((v[:, None] - s) * d).sum(2) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
                far = np.minimum(far, np.linalg.norm(s + u[..., None] * d - v[:, None], axis=2))
            near = np.unique(far.argmin(1))
            bad = np.linalg.norm(c[:, None] - A[near], axis=2).min(1) <= 0.6
            if not bad.any():
                continue
        for free in np.split(np.arange(len(c)), np.flatnonzero(np.diff(bad)) + 1):
            if not bad[free[0]] and len(free) > 1 and size(c[free]) >= least:
                n += 1; todo.append((size(c[free]), n, depth + 1, c[free]))
    return None


def _hung(mesh, q, down=2.0, side=0.25, off=1.5, least=3.0):
    """The stretches of the line q that an anchor straight under them can hold. Not over a wall of the part: the end of a shelf
    flush with the wall that carries it is one edge, but over the wall it hangs on nothing. And not the last `off` mm before
    such a wall: the shelf is held there, and the anchor would run down along the wall or have to lean far out of its way."""
    import tri_tree
    q = np.asarray(q, float); c = np.asarray(_resample(q, 0.3), float)
    if len(c) > 3:                                          # with both ends of the line
        c = np.vstack([q[:1], c[np.linalg.norm(c - q[0], axis=1) > 0.05], q[-1:]]); c = c[np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > 0.05]]
    if len(c) < 4 or c[:, 2].min() < down + 0.5:
        return [q]
    inside = lambda P_: tri_tree.signed_distance(mesh, np.asarray(P_, float).reshape(-1, 3)) > 0.02
    a = np.radians(np.arange(0, 360, 45)); w = np.c_[np.cos(a), np.sin(a)] * side
    wall = inside(c[:, None] + np.c_[w, np.full(len(w), -down)]).reshape(len(c), -1).any(1)
    runs = [c]
    if wall.any() and not wall.all() and wall.sum() * 0.3 >= 1.0:
        runs = [c[r] for r in np.split(np.arange(len(c)), np.flatnonzero(np.diff(wall)) + 1) if not wall[r[0]] and len(r) > 3] or [c]
    out = []
    for r in runs:
        size = np.linalg.norm(np.diff(r, axis=0), axis=1).sum()
        if np.ptp(r[:, 2]) <= 0.26 * size:                  # a level one: does it end at a wall?
            for _ in range(2):
                r = r[::-1]; u = r[0, :2] - r[min(3, len(r) - 1), :2]; u = np.r_[u / max(np.linalg.norm(u), 1e-9), 0.0]
                deep = [d for d in (down, 2.5 * down) if d < r[0, 2] - 0.3]
                n = np.array([-u[1], u[0], 0.0]) * side; both = np.array([-n, 0 * n, n])        # it may run in the plane of the wall's face
                at_wall = lambda P_: inside(np.asarray(P_)[:, None] + both).reshape(-1, 3).any(1)
                if deep and at_wall([r[0] + u * off - [0, 0, d] for d in deep]).all():
                    at = np.arange(0.1, off + 0.05, 0.1); hit = at_wall(r[0] + u * at[:, None] - [0, 0, down]); gap = float(at[hit.argmax()]) if hit.any() else off
                    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; cut = off - gap
                    if cut > 0.05 and L[-1] - cut >= least:
                        r = np.vstack([[np.interp(cut, L, r[:, k]) for k in range(3)], r[L > cut + 1e-6]])
            deep = [d for d in (down, 2.5 * down) if d < r[:, 2].min() - 0.3]
            if deep and len(r) > 3:                         # nor the end that runs close by one
                by = np.all([inside(r[:, None] + 4 * np.c_[w, np.full(len(w), -d / 4)]).reshape(len(r), -1).any(1) for d in deep], axis=0)
                far = np.flatnonzero(~by)
                if len(far) and len(far) < len(r) and np.linalg.norm(np.diff(r[far[0]:far[-1] + 1], axis=0), axis=1).sum() >= least:
                    r = r[far[0]:far[-1] + 1]
        out.append(r)
    return [q] if len(out) == 1 and len(out[0]) == len(c) and np.allclose(out[0], c) else out


def _bitten(q, no, solid, b, mesh, p, share=0.4):
    """The anchor b of the whole line q less the forbidden zone where the zone only bites into it: a ring that comes near an
    edge takes the weld away there and nothing else (user, 2026-12-31: "why is it welded at the top only"). None where more than
    `share` of the weld would go, or the anchor would fall apart or lose its foot."""
    import trimesh
    if b is None or solid is None:
        return None
    c = np.asarray(_resample(np.asarray(q, float), 0.3), float)
    if len(c) < 4:
        return None
    cut = _solid(b) - solid; parts = sorted(cut.decompose(), key=lambda m: -m.volume())
    if not parts or parts[0].volume() < 0.75 * _solid(b).volume():
        return None
    m = parts[0].to_mesh(); r = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)     # merging float32 duplicates breaks the volume
    d = np.abs(trimesh.proximity.closest_point(r, c)[1]); gone = no.hits(c) | (d > 0.1) & (np.abs(trimesh.proximity.closest_point(b, c)[1]) <= 0.1)
    size = float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    if gone.mean() > share or size * (1 - gone.mean()) < p["free_line"] or r.bounds[0][2] > b.bounds[0][2] + 0.05 or r.bounds[1][2] < b.bounds[1][2] - 0.3:
        return None
    foot = lambda m: (lambda s: 0.0 if s is None else s.area)(__import__("gcode_anchors").sections(m, [b.bounds[0][2] + 0.1])[0])
    return r if foot(r) > 0.7 * foot(b) else None


def parted(lines, p=P, first=None, mid=()):
    """The lines with no two anchors run together in a sharp corner: [(line, the one it was cut from)]. Of those that meet at
    a small angle the one between the others goes on to the end (the keel of a prow), of two the longer; the rest end `meet` mm
    short of it, or are left out where less than `free_line` mm would stay. So is a line beside another all the way. Lines that
    run side by side further apart than that, as the ribs of a shelf, are left alone. A line
    between the edges (mid: their bytes) gives way to one at an edge, a stub to a line twice as long. first(line): such a one is cut last."""
    from scipy.spatial.distance import cdist
    size = lambda c: float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) if len(c) > 1 else 0.0
    R, n = p["meet"], len(lines); side = min(2.5, 0.6 * p["spacing"])
    if R <= 0 or n < 2:
        return [(q, q) for q in lines]
    fine = []
    for q in lines:
        q = np.asarray(q, float); c = np.asarray(_resample(q, 0.3), float)
        fine.append(np.vstack([q[:1], c[1:-1], q[-1:]]) if len(c) > 2 else q)
    lo, hi = np.array([c.min(0) for c in fine]), np.array([c.max(0) for c in fine])

    def away(c, k):                                         # the way the line goes on from its point k, over 4 mm
        d = np.linalg.norm(c - c[k], axis=1); e = c[np.abs(d - R).argmin()] - c[k]; return e / max(np.linalg.norm(e), 1e-9)

    def angle(a, b):
        """Degrees between two lines that meet, or None."""
        D = cdist(a, b); i, j = np.unravel_index(D.argmin(), D.shape); r = D[i, j]
        if r > R:
            return None
        if min(D.min(1).max(), D.min(0).max()) <= side:     # one beside the other all the way
            return 0.0
        at_end = min(np.linalg.norm(a[[0, -1]] - a[i], axis=1).min(), np.linalg.norm(b[[0, -1]] - b[j], axis=1).min()) <= 1.5
        if not at_end or D.min(1).max() < r + 1.0 or D.min(0).max() < r + 1.0:      # passing by, or side by side with room
            return None
        t = float(np.degrees(np.arccos(np.clip(away(a, i) @ away(b, j), -1, 1)))); return t if t <= p["meet_deg"] else None
    met = [{} for _ in lines]
    for i in range(n):
        for j in np.flatnonzero((lo[:i] - R < hi[i]).all(1) & (hi[:i] + R > lo[i]).all(1)):
            if (t := angle(fine[i], fine[j])) is not None:
                met[i][int(j)] = met[int(j)][i] = t
    if not any(met):
        return [(q, q) for q in lines]
    L = [float(np.linalg.norm(c[-1] - c[0])) for c in fine]               # end to end: the rim of a groove is long and holds little
    order = sorted(range(n), key=lambda i: (not (first is not None and first(lines[i])), 2 * L[i] < max((L[j] for j in met[i]), default=0), lines[i].tobytes() in mid, -len(met[i]), np.mean(list(met[i].values()) or [0]), -round(L[i], 1), i))
    kept = {}
    for i in order:
        c = fine[i]; by = [kept[j] for j in met[i] if kept.get(j) is not None]
        if not by:
            kept[i] = c if met[i] else np.asarray(lines[i]); continue
        free = cdist(c, np.vstack(by)).min(1) >= R
        if free.all():
            kept[i] = c; continue
        runs = [c[r] for r in np.split(np.arange(len(c)), np.flatnonzero(np.diff(free)) + 1) if free[r[0]]]
        best = max(runs, key=size, default=c[:0]); kept[i] = best if size(best) >= p["free_line"] else None
    return [(lines[i] if len(kept[i]) == len(fine[i]) else kept[i], lines[i]) for i in range(n) if kept[i] is not None]


def _low(q, p=P):
    """1 mm and lower: no anchor (user, 2026-12-06). Nor for a short edge that comes up from the bed and ends right over it: the
    bed holds that corner, the anchor would be a crumb beside it (user, 2026-12-31: "not needed", "horror")."""
    top = q[:, 2].max()
    return top <= p["min_h"] or (top <= p["low_h"] and q[:, 2].min() <= p["min_h"] and
                                 np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < p["free_line"])


def build_object(mesh, p=P, a=None, log=print, threads=None, model=False, progress=None, keep=None, made=None, asked=None, no=None, close=()):
    """Everything for one part (bed at z=0): where the slicer's support detection sees overhangs
    (overhangs.py; model=True: the shrink model's lift instead, minutes) -> seams and intermediate
    lines -> the raw anchor shape. progress(share, text) is told how far it got. keep(line): only these lines, the others are not built.
    asked(line): the user asked for this one, a line at a small shelf (overhangs.small_shelves) is built for it only.
    no: the forbidden places (zones.Zone): nothing in them asks for an anchor, and no anchor goes into them (user, 2026-12-31:
    "by definition there can be no anchors"); a line that runs into one keeps its free stretches.
    close: the bytes of lines whose anchor has no room beside the part (the end of the bed, a neighbour): built within its shade.
    made: a dict kept by the caller for one part and one p: what was found and built in it is not done again.
    Returns (body or None, [line Nx3], info dict); info["bodies"]: each line's own anchor or None; info["mid"]: the bytes of
    the lines on the even stretches between edges and corners, sharp or rounded; info["feet"]: where those on the part stand (stand())."""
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
    no = no if no else None; found_key = f"found{no.key() if no else ''}"
    if model:
        from curl_sim3d import simulate
        r = simulate(mesh, a=a)
    elif found_key not in made:
        xyz, lift = overhangs.points(mesh)
        r = dict(xyz=xyz, lift=lift, nvox=0)
    if found_key not in made:
        ledges = 0
        if not model and len(r["xyz"]):
            stay = np.ones(len(r["xyz"]), bool)
            if no:
                stay &= ~no.hits(r["xyz"])
            if asked is None:                               # the lip of a groove does not make the whole face hang
                wide, thin = overhangs.shelves(mesh, r["xyz"], p["shelf"], near=0.6, bed=True); ledges = int((thin & ~wide & stay).any()); stay &= wide | ~thin
            r = dict(xyz=r["xyz"][stay], lift=r["lift"][stay], nvox=0)
        s = find_seams(mesh, r["xyz"], r["lift"], a=a)
        an = _hanging(find_lines(s, p["spacing"], mesh, r["xyz"], r["lift"], a=a), r["xyz"]) if len(r["xyz"]) else []
        lines = [np.asarray(q["pts"], float) for q in s] + [np.asarray(q["pts"], float) for q in an]
        smooth = find_keels(mesh, lines, min_h=p["min_h"])
        ke = [np.asarray(q["pts"], float) for q in smooth]
        ke += [np.asarray(q["pts"], float) for q in find_rims(mesh, lines + ke, min_h=p["min_h"])]
        lines += ke                                             # smooth undersides: no edge to run a seam along
        lines = [q for q in lines if len(q)]
        made[found_key] = (lines, overhangs.small_shelves(mesh, lines, p["shelf"], near=1.2 * a), s, an, ke, r["nvox"], smooth, ledges)
    lines, small, s, an, ke, nvox, smooth, ledges = made[found_key]
    if not p["between"]:
        drop = {np.asarray(q["pts"], float).tobytes() for q in an if q["kind"] == "mid" and q["edged"]}
        stay = [q.tobytes() not in drop for q in lines]
        lines, small = [q for q, x in zip(lines, stay) if x], [y for y, x in zip(small, stay) if x]
        an = [q for q in an if np.asarray(q["pts"], float).tobytes() not in drop]
    everyone = lines; every = len(lines); lines = [q for q, x in zip(lines, small) if not x or (asked is not None and asked(q))]
    small = every - len(lines) + ledges
    is_low = [_low(q, p) for q in lines]
    low = [q for q, x in zip(lines, is_low) if x]; lines = [q for q, x in zip(lines, is_low) if not x]
    found = len(lines)
    if keep is not None:
        lines = [q for q in lines if keep(q)]
    held = found - len(lines)
    between = {np.asarray(q["pts"], float).tobytes() for q in an if q["kind"] == "mid"}
    pairs = parted(lines, p, asked, between) if len(lines) <= MAX_LINES else [(q, q) for q in lines]
    cut_short = {q.tobytes(): o.tobytes() for q, o in pairs if q is not o}; met = len(lines) - len(pairs) + len(cut_short); lines = [q for q, _ in pairs]
    opened = open_below(mesh, lines)
    over = [q for q, o in zip(lines, opened) if not o]          # the part itself is below
    lines = [q for q, o in zip(lines, opened) if o]
    if len(lines) <= MAX_LINES:
        if "hung" not in made:
            made["hung"] = {}
        for q in lines:
            if q.tobytes() not in made["hung"]:
                made["hung"][q.tobytes()] = _hung(mesh, q)
        lines = [t for q in lines for t in made["hung"][q.tobytes()]]
    if len(lines) > MAX_LINES:              # a lattice or a texture: every cell is an overhang
        log(f"anchors: {len(lines)} overhang edges with a way to the bed (over {MAX_LINES}): "
            f"a lattice or a texture, no anchors built")
        return None, [], dict(grid=a, voxels=nvox, seams=len(s), lines=len(an), keels=len(ke), model_s=round(time.time() - t0, 1),
                              anchors_s=0.0, bodies=[], low=len(low), closed=len(over), stood=0, small=small,
                              too_many=len(lines))
    out = outline(mesh)
    t1 = time.time()
    note(0.4, f"{len(s) + len(ke)} edges, {len(lines)} anchors: building them")

    beyond = made.setdefault("past", {})         # the anchors that stand out past the outline, and how far
    limp = made.setdefault("limp", set())        # tall and slim with no room for fins

    solid = no.solid() if no is not None else None; flat = made.setdefault("flat", set())       # no room to leave the part steeply enough

    def enters(b):
        """What of the anchor b is in the forbidden zone, or None."""
        x = None if solid is None or b is None else (_solid(b) ^ solid) - (_solid_of(mesh) or _solid(mesh))
        return x if x is not None and x.volume() >= 0.02 else None

    near = dict(p, open=tuple((a, min(o, p["shade"]), b) for a, o, b in p["open"]))

    def raw(q, others, p=p):
        k = (b"raw" if p is not near else b"near") + q.tobytes()
        if k not in made:
            m = []; past = []
            b, axis = anchor(mesh, q, p, cut=False, out=out, missing=m if p["on_part"] else None, others=others, past=past)
            made[k] = (None if b is not None and not past and _past(b, mesh, out) else b, axis, m)
            if past:
                beyond[k] = past[0]
        return made[k]

    def one(q):
        """(line, anchor, stretches over the part), or None where the line is in the forbidden zone."""
        k = q.tobytes() + (no.key().encode() if no is not None else b"")
        if k not in made:
            others = [o for o in everyone if o is not q]; ln = open_run(mesh, q, p)
            if ln is None or ln.tobytes() != q.tobytes() and ln[:, 2].max() <= p["min_h"]:
                made[k] = None; flat.add(k); return None
            if no is not None:
                if len(ln) > 1 and (b := raw(ln, others)[0]) is not None and (no.hits(np.asarray(_resample(ln, 0.3), float)).any() or enters(b) is not None):
                    if (r := _bitten(ln, no, solid, b, mesh, p)) is not None:
                        made[k] = (ln, r, raw(ln, others)[2]); return made[k] if ln.tobytes() not in close else one(q)
                ln = _clear(ln, no, enters, lambda c: raw(c, others), p["free_line"])
                if ln is None or ln.tobytes() != q.tobytes() and ln[:, 2].max() <= p["min_h"]:
                    made[k] = None; return None
            b, _, m = raw(ln, others)
            full, g = brace(mesh, b, ln, out, others, p)
            made[k] = (ln, b if enters(full) is not None else full, m)       # a fin does not go into it either
            if g is not None and g[1] > 3 * p["bend"]:
                limp.add(ln.tobytes())
        if made[k] is None or made[k][0].tobytes() not in close:
            return made[k]
        ln = made[k][0]; c = b"close" + k               # what has room beside the part stays as it is
        if c not in made:
            b, _, m = raw(ln, [o for o in everyone if o is not q], near)
            made[c] = (ln, None if enters(b) is not None else b, m)
        return made[c]
    if threads and len(lines) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex:
            done = list(ex.map(one, lines))
    else:
        done = []
        for k, q in enumerate(lines):
            note(0.4 + 0.55 * k / len(lines), f"building anchor {k + 1} of {len(lines)}")
            done.append(one(q))
    mid = {np.asarray(q["pts"], float).tobytes() for q in an + smooth if q["kind"] != "corner"}
    mid |= {k for k, o in cut_short.items() if o in mid}
    mid |= {t.tobytes() for k, v in made.get("hung", {}).items() if k in mid for t in v}
    mid |= {d[0].tobytes() for q, d in zip(lines, done) if d is not None and q.tobytes() in mid}
    held += sum(d is None for d in done)
    done = [d for d in done if d is not None]; lines = [d[0] for d in done]; done = [d[1:] for d in done]
    bodies = [b for b, _ in done]
    lost = [(q, ln.tobytes() in mid) for ln, (_, m) in zip(lines, done) for q in m]       # stretches of a line with the part below, not the bed
    stood = 0; feet = {}
    if p["on_part"]:
        if len(over) <= MAX_LINES:
            for k, q in enumerate(over):
                note(0.95 + 0.04 * k / len(over), f"anchors on the part: edge {k + 1} of {len(over)}")
                if not boxed(mesh, q, p):
                    lost.append((q, q.tobytes() in mid))
        for q, across in lost:
            k = b"stand" + q.tobytes()
            if k not in made:
                at = {}; away = [o for o in everyone if o is not q]
                res = []
                for b, ln in stand(mesh, q, p, out, at):
                    b, g = brace(mesh, b, ln, out, away, p); res.append((b, ln))
                    if g is not None and g[1] > 3 * p["bend"]:
                        limp.add(np.asarray(ln).tobytes())
                made[k] = (res, at)
            feet.update(made[k][1])
            for b, ln in made[k][0]:
                if no is not None and (no.hits(np.asarray(ln, float)).any() or enters(b) is not None):
                    held += 1; continue
                lines.append(ln); bodies.append(b); stood += 1
                if across:
                    mid.add(np.asarray(ln).tobytes())
    each = bodies                                # one per line, None where no anchor fitted
    bodies = [b for b in bodies if b is not None]
    body = (trimesh.boolean.union(bodies, engine="manifold") if len(bodies) > 1 else bodies[0]) if bodies else None
    info = dict(grid=a, voxels=nvox, seams=len(s), lines=len(an), keels=len(ke), model_s=round(t1 - t0, 1),
                anchors_s=round(time.time() - t1, 1), bodies=each, low=len(low), closed=len(over), stood=stood, held=held, small=small, met=met, mid=mid, feet=feet, past={q.tobytes(): beyond[k] for q, b in zip(lines, each) for k in [(b"near" if q.tobytes() in close else b"raw") + q.tobytes()] if b is not None and k in beyond},
                limp=_limp([(ln, b) for ln, b in zip(lines, each) if b is not None], limp, body, p))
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
