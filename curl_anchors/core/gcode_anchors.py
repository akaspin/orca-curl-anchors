#!/usr/bin/env python3
"""Anchors written straight into the sliced g-code (the part is sliced alone, anchors are not a
mesh part of the model).

Per layer: anchor section = section of the anchor shape (anchor_trees: drops along the line, raw)
minus the part slice, plus a disk lw/2+weld on the points where the anchor line crosses this layer
(the loop tip runs into the part corner = weld), clipped by the part outline seen from above
(the anchor never sticks out past the part). Toolpath: one loop at lw/2 inside
the section; a section narrower than two lines becomes one stroke along its long axis; the first
layer is filled with concentric loops (adhesion) and gets a brim. Each instance of an object gets
its block right after its exclude-object start marker on the layer (its own nozzle and filament;
no markers: the start of the layer). A block leaves the machine as it found it: position, Z,
retraction, E mode, feedrate, acceleration. Both dialects Orca writes (Bambu `; FEATURE:`,
others `;TYPE:`); the anchors are tagged `Anchor` in the file's own one.

  gcode_anchors.py <base.gcode.3mf> <part.stl> <anchors.stl> <out.gcode.3mf> --shift x y
"""
import functools
import sys, re, io, zipfile, hashlib, argparse, warnings, collections
warnings.filterwarnings("ignore")
import numpy as np
import shapely
import shapely.ops
import trimesh
from shapely.geometry import Polygon, MultiPolygon, LineString, Point
from shapely.ops import substring, linemerge, unary_union

LW = 0.42; H = 0.2; WELD = 0.15; GAP = 0.25; APART = 1.2; GAP_MAX = 3.0; DASH = 2.0; EDGE = 2.2; HOLDS = 14.0; RETRACT = 0.4; LEAST = 1.2; MOST = 2.0; NECK = 0.5; SHARP = 0.25; CLEAR = 0.15; HOP = 0.4; TWIN = 0.2; AHEAD = 0.35; SHORT = 0.4
LINE = 0.42         # mm, the line of a 0.4 mm nozzle: the sizes of a nose are given for it and grow with the line, _size
CUT_GAP = 0.1       # mm between the anchor and a support line that was cut
BLOCK_VOL = 1.0     # mm3 of an anchor inside another object that leaves the anchor out
F_PRINT = 2400; F_FIRST = 1800; F_TRAVEL = 30000; F_Z = 3000; F_RETRACT = 1800


def _whole(loops):
    """The section from its closed outlines, one that touches or crosses itself mended: a loop within a loop is a hole."""
    from shapely import make_valid
    g = Polygon()
    for q in loops:
        if len(q) > 2:
            g = g.symmetric_difference(unary_union(polys(make_valid(Polygon(np.asarray(q)[:, :2]))) or [Polygon()]))
    return unary_union(polys(g)) if polys(g) else None


def sections(mesh, zs, off=0.05):
    """trimesh loses an outline that touches itself, or leaves it open, now and then: a layer goes missing and all of the
    anchor above it with it, or cracks an outline in two. So every section is checked against manifold's, by area, and taken from there if it is off by more than off mm2.
    On a thread whose thin triangles cross trimesh fills the hole in, or gives up (a printed nut, 2027-01-02)."""
    import manifold3d as m3
    out = []
    zs = list(zs); secs = mesh.section_multiplane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=zs)
    solid = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32), tri_verts=np.asarray(mesh.faces, np.uint32)))
    whole = solid.status() == m3.Error.NoError and not solid.is_empty()
    for z, s in zip(zs, secs):
        g = None
        if s is not None:
            try:
                polys_ = [Polygon(p.exterior.coords, [h.coords for h in p.interiors]) for p in s.polygons_full]
                g = unary_union(polys_).buffer(0) if polys_ else None
            except ValueError:                              # "unable to recover polygon!"
                g = None if whole else _whole(s.discrete)
        if whole:
            c = solid.slice(float(z)); a = c.area()
            # at the height of a level face the two may take either side of it: only an outline trimesh has trouble with counts
            if abs(a - (0.0 if g is None else g.area)) > min(0.02 * a, off) and (        # a crack a hair wide across one anchor of many is that little
                    s is not None or min(solid.slice(float(z) + d).area() for d in (-0.02, 0.02)) > 0.5 * a):
                g = _whole(c.to_polygons())
        elif s is not None and any(p is None for p in s.polygons_closed):
            g = _whole(s.discrete)
        out.append(g if g is not None and not g.is_empty else None)
    return out


@functools.lru_cache(maxsize=64)
def _fat(g, d, n=16):
    """g grown by d: on one layer the same outline is grown by the same width for every nose, corner and line."""
    return g.buffer(d, n)


def polys(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for q in getattr(g, "geoms", []) for p in polys(q)]            # a mended outline is a collection with a multipolygon in it


def _stroke(p):
    """Single stroke along the long axis of the polygon's minimum rotated rectangle, or None."""
    r = p.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return None
    c = np.array(r.exterior.coords)[:4]
    e = [c[1] - c[0], c[2] - c[1]]
    k = int(np.argmax([np.linalg.norm(v) for v in e]))
    a = (c[0] + c[3]) / 2 if k == 0 else (c[0] + c[1]) / 2
    b = a + e[k]
    return None if np.linalg.norm(b - a) < 0.05 else (a, b)


def _strokes(p, depth=0):
    """Strokes that stay on the polygon: one along its long axis if that lies on it, else the
    polygon is halved across the long axis and each half gets its own (a curved sliver along an
    overhang edge has a bounding rectangle across the whole part)."""
    st = _stroke(p)
    if st is None:
        return []
    ln = LineString(st)
    if depth >= 7 or ln.intersection(p.buffer(0.05)).length >= 0.9 * ln.length:
        return [st]
    a, b = st; m = (a + b) / 2; d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]) * 1e3
    cut = LineString([m - n, m + n]).buffer(1e-4)
    out = []
    for q in polys(p.difference(cut)):
        if q.area > 1e-3:
            out += _strokes(q, depth + 1)
    return out


def paths_for(sec, first, region=None, free=None):
    """Toolpaths (list of Nx2 polylines) for one anchor section; region: where bead centres may go;
    free: the same less the part itself (a thin stretch takes its line there: next to the wall the anchor keeps a gap
    and its section is narrower than the room it has)."""
    out = []
    for p in polys(sec):
        if p.area < 0.02:
            continue
        p = p.simplify(0.02)
        inner = p.buffer(-LW / 2, join_style=2)
        if not first:                            # narrower than 1.6 lines a loop would lie on itself: one stroke there (_tails)
            wide = p.buffer(-0.8 * LW, join_style=2).buffer(0.8 * LW + 0.01, join_style=2)
            inner = inner.intersection(wide.buffer(-LW / 2, join_style=2)) if not wide.is_empty else Polygon()
        if inner.is_empty or inner.length < 1.0:         # too small for a loop: one stroke
            st = _along(p, region if free is None else free)           # inside the allowed band,
            if sum(np.linalg.norm(b - a) for a, b in st) < 0.3:         # else along the sliver itself
                st = _strokes(p)
            out += [np.array([a, b]) for a, b in st]
            continue
        ring = inner; k = 0
        while not ring.is_empty:
            for q in polys(ring):
                if k and (q.area < LW * LW or q.length < 1.0):
                    continue                     # scraps of inner rings on the first layer
                out.append(np.array(q.exterior.coords))
                out += [np.array(i.coords) for i in q.interiors]
            if not first:
                break
            ring = ring.buffer(-LW, join_style=2); k += 1
        out += _tails(p, inner, region if free is None else free)
    return out


def lined(sec, over, region, free=None, loops=None, tied=()):
    """paths_for a section under a level line: loops where it is wide, elsewhere one stroke along the line itself. Cut out of
    the section by its shape the strokes jumped from side to side, and at a crossing of two lines went missing.
    over: the lines seen from above, those little higher than this layer; tied: where other lines are welded on this layer: the loop has
    their noses, so it is laid whole."""
    out = []; R = region if free is None else free; R = R.buffer(-0.005)     # clip drops what lies right on its border
    for p in polys(sec):
        if p.area < 0.02:
            continue
        mine = [t for q in over for t in _onto(q, R, p)]; laid = []
        if loops is not None:                                   # where the top is no wider than two lines, its weld line alone
            wide = any(q.length > 4 and not q.buffer(-1.1 * LW).is_empty for q in polys(p.buffer(-LW, 8).buffer(LW + 0.01, 8).intersection(p)))
            laid = loops(p) if wide or not mine or any(p.distance(w) < 0.05 for w in tied) else []
        if not mine and not laid:
            out += paths_for(p, False, region, free)
            continue
        if loops is None:
            wide = p.buffer(-0.8 * LW, 8).buffer(0.8 * LW + 0.01, 8).intersection(p)
            rings = [g for q in polys(wide) if not q.buffer(-LW).is_empty for g in polys(q.buffer(-LW / 2, join_style=2)) if g.length >= 1.8]
            laid = [np.array(c.coords) for g in rings for c in (g.exterior, *g.interiors)]
        else:
            rings = [Polygon(q).buffer(0) for q in laid if len(q) > 3 and np.hypot(*(q[0] - q[-1])) < 1e-6]
        full = unary_union([Polygon(g.exterior) for q in rings for g in polys(q)]); busy = Polygon() if loops is None or not laid else unary_union([LineString(q).buffer(0.7 * LW, 8) for q in laid])
        for t in sorted(mine, key=lambda t: -t.length):     # a crossing one ends at the side of the first
            q = t.difference(full).difference(busy)
            q = [g for g in getattr(q, "geoms", [q]) if g.length > 0.3 or (g.length > 0.05 and g.distance(full) < 0.05)]
            laid += [np.array(g.coords) for g in q]; busy = unary_union([busy] + [g.buffer(0.6 * LW, 8) for g in q])
        if loops is not None:
            laid = _taken_in(laid, p.intersection(R))
        for _ in range(4):                                  # a neck between a line's end and a loop: straight across
            bits = [[t for t in laid if LineString(t).intersects(b)] for b in polys(unary_union([LineString(q).buffer(0.3, 4) for q in laid]))]
            if len(bits) < 2:
                break
            bits = [unary_union([LineString(t) for t in b]) for b in bits]
            q = min((LineString(shapely.ops.nearest_points(a, b)) for k, a in enumerate(bits) for b in bits[:k]), key=lambda t: t.length if t.difference(p.buffer(0.05)).length < 0.1 else 99)
            if q.length > 2.5 or q.difference(p.buffer(0.05)).length >= 0.1:
                break
            laid.append(np.array(q.coords))
        rest = p.difference(unary_union([LineString(q).buffer(0.8 * LW, 4) for q in laid] + [full])) if laid else p
        for q in polys(rest.buffer(-0.08).buffer(0.08)):    # thin places the line does not pass
            if q.area >= 0.1 and q.length >= 3 * LW:
                laid += [np.array(t) for t in _along(q, R) if LineString(t).difference(q.buffer(0.2)).length < 0.2]
        out += laid
    return out


def _taken_in(laid, room, short=3.0, far=1.5):
    """The short strokes beside a loop made a part of it: the loop goes out along the stroke and back, one path and no scrap with a
    start and a stop of its own on every layer."""
    shut = [q for q in laid if len(q) > 3 and np.hypot(*(q[0] - q[-1])) < 1e-6]; rest = [q for q in laid if not any(q is t for t in shut)]
    for t in sorted((q for q in rest if LineString(q).length <= short), key=lambda q: -LineString(q).length):
        g = LineString(t); k = min(range(len(shut)), key=lambda i: LineString(shut[i]).distance(g), default=None)
        if k is None or LineString(shut[k]).distance(g) > far:
            continue
        ring = Polygon(shut[k]).buffer(0); way = unary_union([g, LineString(shapely.ops.nearest_points(g, ring))])
        new = ring.union(way.buffer(TWIN / 2, cap_style=2, join_style=2)); new = max(polys(new.union(new.buffer(0.3, 8).buffer(-0.3, 8)).intersection(ring.union(room))), key=lambda q: q.area, default=Polygon())
        if new.is_empty or way.difference(room.buffer(0.05)).length > 0.1:
            continue
        c = np.array(new.exterior.simplify(0.01).coords)[:-1]; c = np.roll(c, -int(shapely.distance(shapely.points(c), g).argmax()), axis=0)
        shut[k] = np.vstack([c, c[:1]]); rest = [q for q in rest if q is not t]
    while True:                                             # two strokes that end side by side are one, where either is short
        g = [(np.hypot(*(a[i] - b[j])), m, n, i, j) for m, a in enumerate(rest) for n, b in enumerate(rest[:m]) for i in (0, -1) for j in (0, -1) if min(LineString(a).length, LineString(b).length) <= short]
        g = [t for t in g if t[0] <= 1.2 * LW]
        if not g:
            return shut + rest
        _, m, n, i, j = min(g); a, b = rest[m], rest[n]
        rest = [q for k, q in enumerate(rest) if k not in (m, n)] + [np.vstack([a if i else a[::-1], b[::-1] if j else b])]


def _onto(q, region, p):
    """The stretches of the line q over the section p, moved to where a bead may go, not farther than its own width."""
    g = LineString(q[:, :2]).intersection(_fat(p, 0.1)) if len(q) > 1 else Polygon(); out = []
    for t in getattr(shapely.line_merge(g) if g.geom_type == "MultiLineString" else g, "geoms", [g]):
        if t.geom_type != "LineString" or t.length < 0.3 or region.is_empty:
            continue
        x = shapely.points(shapely.get_coordinates(shapely.segmentize(t, 0.2))); w = shapely.shortest_line(region, x); near = shapely.length(w) <= LW
        c = shapely.get_coordinates(w).reshape(-1, 2, 2)[:, 0]
        for r in np.split(np.arange(len(x)), np.flatnonzero(np.diff(near)) + 1):
            if near[r[0]] and len(r) > 1:
                k = LineString(c[r]).simplify(0.02)
                out += [k] if k.length > 0.3 else []
    return out


def over_of(lines, z, high=2.0):
    """The lines of an anchor from the layer z to `high` mm above it, but for the steep stretches."""
    out = []
    for q in lines:
        q = np.asarray(q, float)
        if len(q) < 2 or q[:, 2].max() < z - H or q[:, 2].min() > z + high:
            continue
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.unique(np.r_[L, np.linspace(0, L[-1], int(L[-1] / 0.2) + 2)])
        c = np.column_stack([np.interp(t, L, q[:, k]) for k in range(3)]); on = (c[:, 2] >= z - H) & (c[:, 2] <= z + high)
        for r in np.split(np.arange(len(c)), np.flatnonzero(np.diff(on)) + 1):
            if on[r[0]] and len(r) > 1 and np.hypot(*(c[r[-1], :2] - c[r[0], :2])) > max(0.5, 0.6 * np.ptp(c[r, 2])):
                out.append(c[r])
    return out


def _core(p, part=None, keep=GAP, least=1.8):
    """Where the bead centres of an anchor's loop run on a layer: half a line inside its section and `keep` mm clear of the part
    beside it, without the slivers and barbs that are left where the one cuts into the other."""
    c = p.buffer(-LW / 2, 8)
    if part is not None:
        c = c.difference(_fat(part, LW / 2 + keep, 8))
    c = c.buffer(-0.12, 8).buffer(0.12, 8)
    return [q for q in polys(c) if q.length >= least]


def _way(a, n, core, near, part, far=4.0):
    """The way of a nose: from the point a off the part, square to it (n) for AHEAD mm and on into the loop (core); turned aside
    only as much as it takes to get there clear of the part. None where there is no loop within `far` mm."""
    best = None; ahead = _size(AHEAD); stay = None if part is None else _fat(part, LW / 2 + CLEAR, 8)
    at = Point(*(a - n * (LW / 2 - WELD))); inner = 180.0 if part is None else np.degrees(part.intersection(at.buffer(0.5, 16)).area / 0.125)
    fan = 0.5 * float(np.clip((180 - inner) / 2, 0, 60))              # at a corner every way between the normals of its two sides is square off it: half of that
    for turn in (0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60, 80, -80):
        t = np.radians(turn); d = np.array([n[0] * np.cos(t) - n[1] * np.sin(t), n[0] * np.sin(t) + n[1] * np.cos(t)]); e = a + d * ahead
        c = np.array(shapely.ops.nearest_points(Point(*e), core)[1].coords[0]); v = c - e; m = np.hypot(*v)
        if m > far:
            continue
        bend = 0.0 if m < 0.05 else np.degrees(np.arccos(np.clip(v @ d / m, -1, 1)))
        q = LineString([a, e, c] if m > 0.02 else [a, e])
        bad = 0.0 if stay is None or q.length <= ahead else shapely.ops.substring(q, ahead, q.length).intersection(stay).length
        cost = abs(turn) / 90 + max(abs(turn) - fan, 0) / 15 + m + bend / 90 + 4 * bad + (0 if near is None else near(q))
        if best is None or cost < best[0] - 1e-6:
            best = (cost, q)
    return None if best is None else best[1]


def nosed(p, welds, part, below=None, space=None, tip=0.0, one=False, deep=None, keep=GAP):
    """The lines of an anchor on a layer whose welds are spots, built and not cut out: the loop inside its section, clear of the
    part (_core), and from every weld a nose into it. Where the nose touches is set by the part's own outline on this layer: the
    point of it nearest to the anchor's line, the bead WELD mm deep into the part there, always; from there it runs square off the
    part, sharp, and opens into the loop. All of it is one closed line that starts on the far side, so that the plastic flows
    by the time it gets to the part. one: a single line for the first SHORT mm; tip: mm between the two lines at the part;
    deep, below, space: as in one_pass, for the last of an anchor, which has no loop: a nose alone, no shorter than its load needs."""
    core = _core(p, part, keep); body = unary_union(core) if core else Polygon(); wide = _size(TWIN); add = []; lone = []; ends = []
    bed = None if below is None or below.is_empty else below.buffer(LW / 4)
    for w in welds:
        a = np.array([w.x, w.y]); n = _normal(part, a) if part is not None else None
        if part is not None:
            e = np.array(shapely.ops.nearest_points(part.boundary, w)[0].coords[0]); a = e if np.hypot(*(e - a)) < LW else a
        if n is None:
            n = _axis(p, w, part)
        a = a + n * (LW / 2 - WELD); ends.append(a)
        q = None if body.is_empty else _way(a, n, body, None, part)
        if q is None:                                       # the last of it
            need = LEAST if deep is None or not len(deep) else float(np.clip(1.2 * deep[np.hypot(*(deep[:, :2] - a).T).argmin(), 2], LEAST, MOST)); best = None
            for m in (need, 0.85 * need, 0.7 * need, 0.5 * need):
                for turn in (0, 12, -12, 24, -24, 36, -36, 48, -48, 60, -60, 75, -75):
                    if best is not None and abs(turn) / 90 + (need - m) >= best[0] - 1e-6:       # cannot get better
                        break
                    t = np.radians(turn); d = np.array([n[0] * np.cos(t) - n[1] * np.sin(t), n[0] * np.sin(t) + n[1] * np.cos(t)])
                    f = a + n * 0.3 * min(1.0, np.cos(t)); g = LineString([a, f, f + d * (m - 0.3)])
                    off = 0.0 if bed is None else g.difference(bed).length; out = 0.0 if space is None else g.buffer(wide / 2, 2, cap_style=2).difference(space.buffer(0.02)).area / wide
                    hit = 0.0 if part is None else shapely.ops.substring(g, min(0.6, m), m).intersection(part.buffer(LW / 2 + 0.05)).length
                    cost = 6 * max(off - 0.1, 0) + 6 * out + 6 * hit + abs(turn) / 90 + (need - m)
                    if best is None or cost < best[0] - 1e-6:
                        best = (cost, g)
            q = best[1]
        else:                                               # into the loop, not only up to it
            c, b = np.array(q.coords[-1]), np.array(q.coords[-2]); d = (c - b) / max(np.hypot(*(c - b)), 1e-9); q = LineString(np.vstack([np.array(q.coords), c + d * 0.15]))
        if one:
            s = min(_size(SHORT), 0.5 * q.length); lone.append(np.array(shapely.ops.substring(q, 0, s).coords)); add.append(shapely.ops.substring(q, s, q.length).buffer(wide / 2, cap_style=2, join_style=1))
        else:
            add.append(_wedge(q, tip, max(wide, tip), part))
            e = Point(q.interpolate(min(_size(AHEAD), q.length))); near = body.intersection(e.buffer(1.0, 16)) if not body.is_empty else body
            if not near.is_empty and near.distance(e) < 0.6:                # narrowing toward the nose, no shoulders
                f = unary_union([near, e]).convex_hull; add.append(f if part is None else unary_union(polys(f.difference(_fat(part, LW / 2 + CLEAR, 8)))))
    g = unary_union([body] + add)
    if add and not body.is_empty:                           # the corners where a nose runs into the loop filled
        r = 0.4; f = g.buffer(r, 12).buffer(-r, 12).difference(g)
        if part is not None:
            f = f.difference(_fat(part, LW / 2 + keep, 8))
        g = unary_union([g] + [q.buffer(0.01) for q in polys(f) if q.area > 0.002])
    if space is not None:
        g = g.intersection(space.buffer(0.02))
    g = [q for q in polys(g) if not ends or min(q.distance(Point(*e)) for e in ends) < 0.05 or any(q.intersects(t) for t in core)]
    out = []
    for q in g:
        r = np.array(q.exterior.simplify(0.01).coords)[:-1]
        if len(r) < 3:
            continue
        if ends:
            r = np.roll(r, -int(np.min([np.hypot(*(r - e).T) for e in ends], 0).argmax()), axis=0)
        out.append(np.vstack([r, r[:1]])); out += [np.array(h.simplify(0.01).coords) for h in q.interiors if h.length >= 1.0]
    return lone + out


def _gathered(sec, welds, part, far=1.3):
    """The section with the welds that stand as spots of their own beside an anchor tied to it: a nose of its loop. Left alone each
    gets a loop, long enough to print, that lies across the anchor's."""
    each = polys(sec); body = None if part is None else part.buffer(LW / 2, 8); big = [p for p in each if p.area >= 1.5]; small = [p for p in each if p.area < 1.5]; out = sec
    for p in small if big else ():
        g = min(big, key=p.distance); w = [w for w in welds if p.distance(w) < 0.05]; g = g if body is None else g.difference(body)       # not through the part
        if not w or g.is_empty or w[0].distance(g) > far:
            continue
        a = w[0]; b = shapely.ops.nearest_points(a, g)[1]; way = LineString([a, b, (b.x + 0.3 * (b.x - a.x) / max(a.distance(b), 1e-6), b.y + 0.3 * (b.y - a.y) / max(a.distance(b), 1e-6))])
        if part is None or LineString([shapely.line_interpolate_point(way, LW / 2), b]).intersection(part).length < 0.1:
            out = out.union(way.buffer(LW / 2 + 0.02, 8) if part is None else way.buffer(LW / 2 + 0.02, 8).difference(part.buffer(-WELD)))
    return out


def one_pass(sec, cp, region, free, near=NECK, spots=None, part=None, cut=None, away=None, soon=(), barred=None, over=(), deep=None, below=None, space=None, tip=0.0, one=False):
    """paths_for a section whose weld is a spot (a steep line crosses the layer): one stroke goes to it from a loop that
    starts `near` mm away. A loop there touches the part twice, beside the stroke (user, 2026-12-31: do not overdo the weld).
    The stroke runs along the anchor's axis and the loop has a round nose on that axis; where the section is too thin for a
    loop the stroke is all of it. So every layer is laid like the one below (user, 2026-12-31: "ragged").
    spots: where the lines cross the layer, welded here (in cp) or not; cut: what the gaps between dashes take off the other
    sections, away: where no bead goes at a spot in a gap; part: the part's section; soon: where a line starts a little higher;
    barred: the forbidden zone on this layer, the anchor comes short of the weld there; over: as in lined;
    deep: [x, y, mm below the upper end of its line] of the spots, the anchor carries more the deeper it is; below: the beads under this layer; space: where bead centres may go under the end of a line: _long, _doubled; tip: the length of the nose."""
    def places(lines):
        g = [q for pts in lines if len(pts) for q in polys(unary_union([Point(*q).buffer(0.15, 4) for q in np.asarray(pts)[:, :2]]))]
        small = [np.hypot(q.bounds[2] - q.bounds[0], q.bounds[3] - q.bounds[1]) <= 1.9 for q in g]; at = []
        for w in [q.centroid for q, k in zip(g, small) if k]:
            if all(w.distance(t) > 0.15 for t in at):
                at.append(w)
        return at, [q for q, k in zip(g, small) if not k]
    every, runs = places([cp] if spots is None else spots); out = []; soon = [Point(*q) for q in soon]
    tied = shapely.points(cp[:, :2]) if len(cp) else np.array([])
    flat = [q for q in over if (n := np.hypot(*(q[-1, :2] - q[0, :2]))) >= 2.0 and n > 1.4 * np.ptp(q[:, 2])]
    for p in polys(_gathered(sec, every, part)):
        own = [w for w in every if p.distance(w) < 0.05]
        own += [w for w in every if barred is not None and 0.05 <= p.distance(w) < 1.5 and barred.distance(w) < 0.6 and all(w.distance(t) > 1.0 for t in own)]
        own += [w for w in soon if p.distance(w) < 1.0 and all(w.distance(t) > 1.0 for t in own)]
        if not own or any(p.distance(q) < 0.05 for q in runs) or any(LineString(q[:, :2]).intersection(p).length > 1.5 for q in flat):
            for g in [p] if cut is None else polys(p.difference(cut)):
                if cut is not None and g.area < min(1.2, 0.5 * p.area) and not any(g.distance(w) < 0.05 and len(tied) and shapely.distance(tied, w).min() < 0.3 for w in own):
                    continue                                # what the gap leaves at the part of a nose that is not laid here
                tie = [w for w in own if g.distance(w) < 0.05 and len(tied) and shapely.distance(tied, w).min() < 0.3]
                got = lined(g, over, region, free, None if part is None else lambda t: nosed(t, [w for w in tie if t.distance(w) < 0.05], part, below, space, tip, one, deep) if _core(t, part) else [], tied=tie); out += got
                for w in own if got else ():                # a steep line that ends there: a stroke to it from the nearest, no farther
                    all_ = unary_union([LineString(q) for q in got])
                    if g.distance(w) < 0.05 and 0.3 < all_.distance(w) < 4.0:
                        q = LineString([w, shapely.ops.nearest_points(w, all_)[1]]); q = q if q.difference(g.buffer(0.1)).length < 0.2 else _spine(g.intersection(w.buffer(2.5)), w, _axis(g, w, part), part)
                        q = q if Point(q.coords[0]).distance(w) <= Point(q.coords[-1]).distance(w) else q.reverse(); hit = q.intersection(all_)
                        if not hit.is_empty:
                            q = shapely.ops.substring(q, 0, min(q.project(Point(*c)) for c in shapely.get_coordinates(hit)))
                        if q.length > 0.05:
                            n_ = len(got); got = _taken_in(got + [np.array(q.coords)], g.intersection(free)); del out[len(out) - n_:]; out += got
            continue
        near = [w for w in own if len(tied) and shapely.distance(tied, w).min() < 0.3]
        out += nosed(p, near, part, below, space, tip, one, deep)
    return out


def _long(q, a, u, need, part, below=None, space=None):
    """The only stroke of an anchor on a layer, from the weld a, made `need` mm long at its far end: a dot between two retractions
    is not a bead, and one line of plastic has to carry what the weld above it hands over (user, 2026-12-31: will it hold?).
    It goes on as it ran, or along u when it is too short to tell, turned to lie on the bead `below`, and not to another face of the part."""
    if q.geom_type != "LineString" or q.length >= need:
        return q
    c = np.array(q.coords); c = c if np.hypot(*(c[0] - a)) <= np.hypot(*(c[-1] - a)) else c[::-1]; v = c[-1] - c[0]
    v = v / np.hypot(*v) if np.hypot(*v) > 0.8 else u; bed = None if below is None or below.is_empty else below.buffer(LW / 4)
    for more in np.arange(need - q.length, 0.05, -0.2):
        for t in np.radians((0, 12, -12, 24, -24, 36, -36, 48, -48, 60, -60, 75, -75) if bed is not None else (0,)):
            e = c[-1] + more * np.array([v[0] * np.cos(t) - v[1] * np.sin(t), v[0] * np.sin(t) + v[1] * np.cos(t)])
            if part is not None and part.distance(Point(*e)) < min(LW / 2 + GAP, 0.7 * np.hypot(*(e - c[0]))):
                continue
            way = LineString([c[-1], e])
            if (bed is None or way.difference(bed).length < 0.1) and (space is None or way.difference(space).length < 0.05):
                return LineString(np.vstack([c, e]))
    return q


def _square(q, a, part, ring=None):
    """The ways of the stroke q to the weld a, best first: its last AHEAD mm square to the part (user, 2026-12-31: "practically
    perpendicular, this is very important"), then turned towards the way it had, then as it was."""
    if part is None or q.geom_type != "LineString":
        return [q]
    c = np.array(q.coords); c = c if np.hypot(*(c[0] - a)) <= np.hypot(*(c[-1] - a)) else c[::-1]; n = _normal(part, a)
    if n is None or q.length < 1.2 * (ahead := _size(AHEAD)):
        return [q]
    q = LineString(c); u = np.array(q.interpolate(ahead).coords[0]) - a; u /= max(np.hypot(*u), 1e-9); out = []
    if n @ u > 0.985:
        return [q]
    for k in (0, 0.25, 0.5, 0.75):
        v = (1 - k) * n + k * u
        if np.hypot(*v) < 0.2:
            continue
        v /= np.hypot(*v); e = a + ahead * v; hit = None if ring is None else LineString([a, a + v * 1.5]).intersection(ring.exterior)
        if hit is not None and not hit.is_empty:            # straight on into the loop
            h = np.vstack([np.array(t.coords) for t in getattr(hit, "geoms", [hit])]); out.append(LineString([a, h[np.hypot(*(h - a).T).argmin()]]))
        elif ring is not None:
            out.append(LineString([a, e, shapely.ops.nearest_points(Point(*e), ring.exterior)[1].coords[0]]))
        else:
            far = np.array(shapely.ops.substring(q, min(2 * ahead, 0.8 * q.length), q.length).coords); out.append(LineString(np.vstack([a, e, far])))
    return [t for t in out if t.length > ahead] + [q]


def _normal(part, a, r=0.8):
    """The way straight off the part at the point a of its side; at a corner the middle one."""
    near = part.intersection(Point(*a).buffer(r, 16))
    if near.is_empty or near.area < 1e-3:
        return None
    n = np.asarray(a) - np.array(near.centroid.coords[0]); m = np.hypot(*n)
    return n / m if m > 0.02 else None


def _pointed(q, a, ring, part, free, tip=SHARP):
    """The neck q from the weld a cut short and the loop drawn out into a point at its end (user, 2026-12-31: a very short thin line,
    and what comes together there sharp, not round): (neck, loop) or None."""
    if Point(q.coords[0]).distance(Point(*a)) > Point(q.coords[-1]).distance(Point(*a)):
        q = q.reverse()
    if q.length < tip + 0.05 or Point(q.coords[0]).distance(Point(*a)) > 0.05:
        return None
    if shapely.ops.substring(q, 0, tip).difference(free.buffer(0.08)).length > 0.05:          # no weld here: a forbidden zone
        return None
    nose = ring.intersection(Point(q.coords[-1]).buffer(1.0, 16))
    for s in np.arange(tip, q.length - 0.04, 0.05):
        new = polys(unary_union([ring, unary_union([nose, Point(q.interpolate(s))]).convex_hull]))
        if len(new) != 1 or len(new[0].interiors) != len(ring.interiors):
            continue
        neck = shapely.ops.substring(q, 0, s); more = new[0].exterior.difference(ring.buffer(0.01))
        if more.difference(free.buffer(0.01)).length < 0.01 and (part is None or more.buffer(LW / 2, 4).difference(neck.buffer(LW / 2 + 0.02, 8)).buffer(-0.01).distance(part) >= CLEAR):
            return np.array(neck.coords), new[0]
    return None


def _doubled(q, a, part, free, below):
    """The stroke q as a neck to the weld a and behind it a loop, there and back side by side: one line touches the part, two carry
    (user, 2026-12-31: a wall of one line at the tip, what if it does not hold?). None where there is no room for the second one."""
    if q.geom_type != "LineString" or q.length < 0.9:
        return None
    if Point(q.coords[0]).distance(Point(*a)) > Point(q.coords[-1]).distance(Point(*a)):
        q = q.reverse()
    bed = None if below is None or below.is_empty else below.buffer(LW / 4)
    room = free.buffer(0.01); clear = None if part is None else part.buffer(LW / 2 + GAP - 0.01, 8)
    for end in np.arange(q.length, 0.79, -0.2):             # as long as it may be, on the beads below it
        for s in np.arange(0.4, min(1.25, end - 0.4) + 1e-6, 0.1):
            ring = shapely.ops.substring(q, s, end).buffer((LW - H * (1 - np.pi / 4)) / 2, cap_style=2, join_style=2)
            if ring.geom_type != "Polygon" or len(ring.interiors):
                return None
            ring = ring.exterior
            if (clear is None or not ring.intersects(clear)) and ring.difference(room).length < 0.01 and (bed is None or ring.difference(bed).length < 0.25):
                return [np.array(shapely.ops.substring(q, 0, s).coords), np.array(ring.coords)]
    return None


def _size(v):
    return v * LW / LINE


def _ends(L, tip, part=None):
    """The middle and the two ends of the start of a nose `tip` mm wide. A blunt one goes round the corner of the part it stands on:
    square across it only its middle would touch."""
    a, b = np.array(L.coords[0]), np.array(L.interpolate(min(_size(AHEAD), L.length)).coords[0]); d = (b - a) / max(np.hypot(*(b - a)), 1e-9); n = np.array([-d[1], d[0]])
    ends = [a + n * tip / 2, a - n * tip / 2]
    if part is not None and tip > 0.02:
        off = part.distance(Point(*a)); on = np.arange(0, tip, 0.02)
        ends = [next((e - d * t for t in on if part.distance(Point(*(e - d * t))) <= off + 0.01), e) for e in ends]
    return [a, *ends]


def _wedge(L, tip, wide, part=None):
    """The ground between two lines along L: `tip` mm apart at its start, `wide` from AHEAD mm on."""
    s = sorted({0.0, min(_size(AHEAD), L.length), L.length} | {L.project(Point(c)) for c in L.coords[1:-1]}); w = np.interp(s, [0, _size(AHEAD)], [tip, wide])
    p = np.array([L.interpolate(t).coords[0] for t in s]); out = []
    for a, b, u, v in zip(p[:-1], p[1:], w[:-1], w[1:]):
        d = b - a; m = np.hypot(*d)
        if m > 1e-6:
            n = np.array([-d[1], d[0]]) / m; _, e, f = (a, a + n * u / 2, a - n * u / 2) if out else _ends(L, tip, part)
            out.append(Polygon([a, e, b + n * v / 2, b - n * v / 2, f]).buffer(0))
    out += [Point(*q).buffer(v / 2, 3) for q, v in zip(p[1:-1], w[1:-1])]
    return unary_union(out)


def _behind(body, e, wide, far=6.0, step=0.5):
    """The way from the end e of a nose into its loop as far as the loop is narrower than `wide`, drawn that wide: else the anchor
    breaks there, behind a wide weld, and leaves a stub on the part."""
    at = np.asarray(e, float); way = [at]
    while len(way) * step < far:
        c = body.intersection(Point(*at).buffer(step, 16).exterior.buffer(0.02)); c = [g for g in polys(c) if len(way) < 2 or Point(*way[-2]).distance(g) > step]
        if not c:
            break
        g = max(c, key=lambda g: g.area); at = np.array(g.centroid.coords[0]); way.append(at)
        if g.area / 0.04 >= wide:
            break
    return LineString(way).buffer(wide / 2, 6) if len(way) > 1 else Polygon()


def _nose(q, ring=None, wide=TWIN, tip=0.0, part=None):
    """The stroke q to the part as two lines, there and back, with its loop in one go, from the far side: at the part the plastic flows
    already. Started there it came out bare (print of 2026-12-31: gaps between every anchor and the part; user: two lines, a thin nose).
    The two run out into a point at the part, so that they touch it as one line does, or stay `tip` mm apart there (user, 2026-12-31:
    "the tip must be sharp")."""
    L = LineString(q[:, :2]); slim = _wedge(L, tip, max(wide, tip), part)
    if ring is not None:
        body = Polygon(ring[:, :2]); d = q[-1, :2] - q[-2, :2]; d = d / max(np.hypot(*d), 1e-9)
        body = body if body.is_valid else body.buffer(0)
        slim = unary_union([body, slim, LineString([q[-1, :2] - 0.01 * d, q[-1, :2] + 0.1 * d]).buffer(max(wide, tip) / 2, 3)] + ([_behind(body, shapely.ops.nearest_points(Point(*q[-1, :2]), body)[1].coords[0], tip)] if tip > 0.02 else []))
        fill = _size(0.1); slim = slim.buffer(fill, join_style=2, mitre_limit=10).buffer(-fill, join_style=2, mitre_limit=10)       # no barbs where the nose runs into the loop
        if tip > 0.02:
            e = _ends(L, tip, part); slim = slim.difference(Polygon([e[1], e[0], e[2]]))
    slim = max(polys(slim), key=lambda g: g.area, default=None)
    if slim is None or slim.distance(Point(*q[0, :2])) > 0.02:
        return None
    r = np.array(slim.exterior.coords)[:-1]
    if ring is None:                                        # from the middle of its far end
        k = np.hypot(*(r - q[-1, :2]).T); m = min(range(len(r)), key=lambda t: k[t] + k[(t + 1) % len(r)]); e = q[-1:, :2]
        return np.vstack([e, np.roll(r, -m - 1, axis=0), e])
    m = int(np.hypot(*(r - q[0, :2]).T).argmax()); r = np.roll(r, -m, axis=0)
    return np.vstack([r, r[:1]])


def thin(P):
    """The share of the flow for each move of a path: where it comes back along itself closer than a line, two make about one."""
    d = np.diff(P[:, :2], axis=0); n = np.hypot(*d.T); f = np.ones(len(d))
    if len(P) < 4 or np.hypot(*(P[0] - P[-1])[:2]) > 0.02:
        return f
    m = shapely.points((P[1:, :2] + P[:-1, :2]) / 2); u = d / np.maximum(n, 1e-9)[:, None]; g = shapely.linestrings(np.stack([P[:-1, :2], P[1:, :2]], 1))
    for k in np.flatnonzero(n > _size(TWIN) + 0.02):
        back = (u @ u[k] < -0.7) & (n > 0.05)
        if back.any() and (w := float(shapely.distance(g[back], m[k]).min())) < 0.3:
            f[k] = max(0.6, (w + LW) / (2 * LW))
    return f


def joined(paths, near=0.1, part=None, off=None, tip=0.0, built=None):
    """A stroke that ends on a loop and the loop in one go: no lift, no retraction between them. From the stroke's free end, but one
    that touches the part is laid there and back: _nose, closer together beside a forbidden zone (off)."""
    def nose(*q):
        had = 0 if off is None else sum(LineString(t[:, :2]).intersection(off).length for t in q)
        return next((t for w, v in ((_size(TWIN), tip), (_size(TWIN), 0.0), (_size(TWIN) / 2, 0.0), (0.03, 0.0)) if (t := _nose(*q, wide=w, tip=v, part=part)) is not None and (off is None or LineString(t).intersection(off).length < had + 0.01)), None)
    at = lambda e: part is not None and part.distance(Point(*e[:2])) < LW / 2 and not (built is not None and built.distance(Point(*e[:2])) < 0.02)      # a nose as nosed() laid it stays
    paths = [np.asarray(q, float) for q in paths]; shut = [len(q) > 3 and np.hypot(*(q[0] - q[-1])[:2]) < 0.02 for q in paths]; used = set(); out = []
    loops = {k: LineString(q[:, :2]) for k, (q, c) in enumerate(zip(paths, shut)) if c}
    for k, q in enumerate(paths):
        if shut[k]:
            continue
        for e in (q, q[::-1]):
            hit = next((m for m, g in loops.items() if m not in used and g.distance(Point(*e[-1, :2])) < near), None)
            if hit is not None:
                if at(e[0]) and (two := nose(e, paths[hit])) is not None:
                    q = two; used.add(hit)
                    break
                g = loops[hit]; t = g.project(Point(*e[-1, :2])); r = paths[hit][:, :2]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(r, axis=0).T))]
                m = int(np.searchsorted(L, t)); x = np.array(g.interpolate(t).coords)
                ring = np.vstack([x, r[m:-1], r[:m], x]); ring = ring[np.r_[True, np.hypot(*np.diff(ring, axis=0).T) > 1e-3]]
                q = np.vstack([e[:, :2], ring[1:] if np.hypot(*(ring[0] - e[-1, :2])) < 1e-3 else ring]); used.add(hit)
                break
        else:                                               # all there is of an anchor on this layer
            if (at(q[0]) or at(q[-1])) and LineString(q[:, :2]).length < MOST + LW:
                e = q if at(q[0]) and (not at(q[-1]) or part.distance(Point(*q[0, :2])) <= part.distance(Point(*q[-1, :2]))) else q[::-1]
                two = nose(e); q = q if two is None else two
            elif at(q[0]) or at(q[-1]):                         # a long one comes from its far end and turns at the part
                e = q if at(q[0]) else q[::-1]; L = LineString(e[:, :2]); others = [LineString(t[:, :2]) for m, t in enumerate(paths) if m != k and len(t) > 1]
                for s in (MOST, 1.0, 0.8, 0.6):
                    two = nose(np.array(shapely.ops.substring(L, 0, s).coords)); g = None if two is None else LineString(two)
                    if g is not None and min((g.distance(t) for t in [shapely.ops.substring(L, s + LW, L.length), *others]), default=1.0) > 0.7 * LW:
                        q = np.vstack([np.array(shapely.ops.substring(L, L.length, s).coords), two[1:]]); break
        out.append(q)
    return out + [q for k, q in enumerate(paths) if shut[k] and k not in used]


def _axis(p, w, part=None):
    """The way from the weld w into the section p: to the middle of what lies around, or away from the part at the round tip."""
    a = np.array([w.x, w.y]); c = p.intersection(w.buffer(2.5, 16)).centroid
    u = np.zeros(2) if c.is_empty else np.array([c.x, c.y]) - a; far = np.linalg.norm(u)
    if far < 0.25 and part is not None:
        near = part.intersection(w.buffer(1.0))
        if not near.is_empty:                               # turning from the one to the other, no jump
            n = a - np.array(near.centroid.coords[0]); n /= max(np.linalg.norm(n), 1e-9); k = far / 0.25
            v = k * u / max(far, 1e-9) + (1 - k) * n; u = v if np.linalg.norm(v) > 0.2 else n
    return u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([1.0, 0.0])


def _spine(p, w, u, part=None):
    """One stroke from the spot w through the thin section p along its axis u to the far end."""
    a = np.array([w.x, w.y]); V = np.vstack([np.array(g.exterior.coords) for g in polys(p)] or [[a]]); far = float(((V - a) @ u).max())
    out_at = 0.0                                            # where the bead comes out of the part: the least of it counts from there
    if part is not None:
        q = LineString([a, a + u * 2 * LW]).intersection(part.buffer(LW / 2 - WELD, 4)); out_at = min(q.length, 1.5 * LW)
    end = a + u * max(far - LW / 2, out_at + 0.36); way = [a, end]
    if far > 4 * LW:                                        # a bent one: through the middle of its width half way
        m = (a + end) / 2; n = np.array([-u[1], u[0]]) * 5; c = LineString([m - n, m + n]).intersection(p)
        if not c.is_empty and p.distance(Point(*m)) > 0:
            way = [a, np.array(c.centroid.coords[0]), end]
    return LineString(way)


def solid_paths(sec, region=None, free=None):
    """Toolpaths that fill a section: loops, then strokes along what is left between them."""
    out = []
    for p in polys(sec):
        got = paths_for(p, False, region, free)
        rest = p.difference(unary_union([LineString(q).buffer(LW / 2 + 0.01, 4) for q in got])) if got else Polygon()
        for q in polys(rest.buffer(-0.1).buffer(0.1)):
            if q.area >= LW * LW / 2:
                got = got + (solid_paths(q, region, free) if q.buffer(-LW * 0.45, join_style=2).length > 1 else [np.array(t) for t in _strokes(q)])
        out += got
    return out


def _tails(p, inner, region=None):
    """Strokes for the stretches of a section too narrow for its loop (a curtain under a steep wall thins out between
    its thick places): left out, they tear the anchor apart and what is above them hangs in the air."""
    out = []
    for q in polys(p.difference(inner.buffer(LW / 2 + 0.02))):
        if q.area >= 0.02 and q.length >= 2 * LW:
            out += [np.array(t) for t in _along(q, region)]
    return out


def _along(q, region=None):
    """Strokes along a thin piece q, their centres inside the region up to half a line beside it."""
    near = q if region is None else q.buffer(LW / 2).intersection(region)
    return [t for g in polys(near) if g.area > 1e-3 for t in _strokes(g)]


def ordered(paths):
    """The pieces one after another along the line they were cut from, each from its nearer end."""
    left = list(paths); out = [left.pop(0)] if left else []
    if out and len(left):                # from an end of the row, not from its middle
        ends = np.array([p for q in paths for p in (q[0], q[-1])]); far = ends[np.linalg.norm(ends - ends.mean(0), axis=1).argmax()]
        left = list(paths); k = min(range(len(left)), key=lambda i: min(np.linalg.norm(left[i][0] - far), np.linalg.norm(left[i][-1] - far)))
        q = left.pop(k); out = [q if np.linalg.norm(q[0] - far) <= np.linalg.norm(q[-1] - far) else q[::-1]]
    while left:
        e = out[-1][-1]
        k = min(range(len(left)), key=lambda i: min(np.linalg.norm(left[i][0] - e), np.linalg.norm(left[i][-1] - e)))
        q = left.pop(k); out.append(q if np.linalg.norm(q[0] - e) <= np.linalg.norm(q[-1] - e) else q[::-1])
    return out


def held(paths, base, hop=2.0):
    """The stretches of the paths that lie on `base` (what is printed below). A hop of up to `hop` mm from one to the next is
    printed over: it is held at both ends, and cut there a loop comes in pieces."""
    out = []
    for P in paths:
        P = np.asarray(P, float); L = LineString(P); on = L.intersection(base)
        if on.length >= L.length - LW:
            out.append(P)
            continue
        bits = [q for q in getattr(on, "geoms", [on]) if q.geom_type == "LineString" and q.length > 0.05]
        if not bits:
            continue
        D = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; end = D[-1]; runs = []
        for q in bits:
            c = np.array(q.coords); m = L.project(Point(*c[len(c) // 2])) if len(c) > 2 else L.project(q.interpolate(0.5, normalized=True))
            runs.append([max(m - q.length, 0.0), min(m + q.length, end)] if L.is_simple is False else sorted((L.project(Point(*c[0])), L.project(Point(*c[-1])))))
            if L.is_closed and not runs[-1][0] - 1e-6 <= m <= runs[-1][1] + 1e-6:      # it ends where the loop starts
                runs[-1] = [runs[-1][1], end] if m > runs[-1][1] else [0.0, runs[-1][0]]
        runs.sort(); got = [runs[0]]
        for u, v in runs[1:]:
            if u - got[-1][1] <= hop:
                got[-1][1] = max(v, got[-1][1])
            else:
                got.append([u, v])
        if L.is_closed and got[0][0] + end - got[-1][1] <= hop:
            if len(got) == 1:
                out.append(P)
                continue
            u, v = got.pop(), got.pop(0); w = [np.array(substring(L, u[0], end).coords), np.array(substring(L, 0, v[1]).coords)[1:]]
            out.append(np.vstack(w))
        out += [np.array(substring(L, u, v).coords) for u, v in got if v - u >= 0.3]
    return out


def _no_crumbs(paths, below, ahead):
    """Without the dabs of weld past the tip of an anchor: they lie on the part only, and no anchor goes on up from them."""
    if not paths:
        return paths
    beads = [LineString(q).buffer(LW / 2, 4) for q in paths]; out = []
    for c in polys(unary_union(beads)):
        if (below is None or c.intersection(below).area < 0.1 * c.area) and not (len(ahead) > 3 and all(q is not None and q.intersects(c) for q in ahead)):
            continue
        out += [k for k, b in enumerate(beads) if b.representative_point().within(c.buffer(1e-6)) or b.intersection(c).area > 0.5 * b.area]
    return [paths[k] for k in sorted(set(out))]


def rounded(A, P, steps=(0.5, 1.0, 1.5, 2.0), depth=0.6, clear=0.35):
    """The sections with the inner corners rounded, where anchors meet each other: the nozzle runs through them without
    braking to a corner, as in tree supports. As wide a radius as the gap between the anchors takes, so a gap ends in a
    half circle and stays open. Under the part the radius goes down to none (`depth` mm per step): no more of the anchor
    touches the part, and each layer lies on the one below."""
    zs = sorted(z for z, s in A.items() if s is not None); zp = np.array(sorted(z for z, q in P.items() if q is not None and not q.is_empty))
    slim = {z: P[z].simplify(0.05) for z in zp}; out = dict(A)
    for z in zs:
        s = A[z]; base = s.simplify(0.02); each = polys(base); got = []; near = None; lo = z - 0.21
        for k, r in enumerate(steps):
            hi = z + depth * (k + 1); more = [slim[q] for q in zp[(zp > lo) & (zp <= hi + 1e-6)]]; lo = hi
            if more:
                near = unary_union(more + ([near] if near is not None else []))
            add = unary_union([e.buffer(r, 16).buffer(-r, 16) for e in each]).difference(base.buffer(0.005))      # each on its own: two that stand near grow spurs towards each other
            if near is not None and not add.is_empty:
                add = add.difference(near.buffer(clear))
            for q in polys(add):                # a corner, or a slit too thin to print around; not a gap filled up, not a bridge between two pieces
                if q.area > 0.005 and sum(q.distance(e) < 0.02 for e in each) == 1 and (q.buffer(-0.2).is_empty or q.buffer(-0.3 * r).is_empty) and (r <= 1 or q.length < 16 * r or not q.buffer(-0.2).is_empty) and not _spur(q, base) and not _slit(q, base):
                    got.append(q)
        if got:
            g = unary_union([s] + [q.buffer(0.04) for q in got]).buffer(0.05).buffer(-0.25).buffer(0.2).union(s)
            out[z] = g if P.get(z) is None else g.difference(P[z].difference(s))
    return out


def _slit(q, base, least=0.1):
    """Whether q fills a long gap that two beads go along side by side well enough: filled where it is narrow, it would end
    a millimetre farther on each layer, with a prop under every end. A gap is free at its ends alone, a corner along its arc."""
    return q.length > 6 and 2 * q.area / q.length > least and q.exterior.difference(_fat(base, 0.012)).length < 0.25 * q.length


def _spur(q, base):
    """Whether q, grown on `base` by rounding, is no corner filled up but one side of a mouth that stays open: its free side
    comes to a point there, in a corner it is one arc. Nor is a wall across a mouth, free on two sides, a bump on a straight
    wall, or the end of a gap filled higher than its floor: the next layer, a hair wider there, would drop back to it."""
    f = q.exterior.difference(_fat(base, 0.012)); f = linemerge(f) if f.geom_type == "MultiLineString" else f
    if sum(g.length > 0.4 for g in getattr(f, "geoms", [f])) > 1:
        return True
    w = q.exterior.intersection(_fat(base, 0.012)); w = shapely.get_coordinates(w)
    if q.area > 0.02 and len(w) > 1:
        c = w - w.mean(0); n = np.linalg.svd(c, full_matrices=False)[2][-1]
        if np.ptp(c @ n) < 0.06:
            return True
    for g in getattr(f, "geoms", [f]):
        if g.geom_type == "LineString" and g.length > 0.8:
            c = np.array(g.simplify(0.01).coords); d = np.diff(shapely.get_coordinates(shapely.line_interpolate_point(LineString(c), np.linspace(0, LineString(c).length, max(int(LineString(c).length / 0.1), 3)))), axis=0)
            a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); k = 2
            if len(a) > k and np.abs(a[k:] - a[:-k]).max() > np.radians(70):
                return True
            if abs(a[-1] - a[0]) > np.radians(125) and LineString(c).interpolate(0.5, normalized=True).distance(base) > 0.15:
                return True
    return False


def props(A, P, out_in, lines=()):
    """{z: walls inside the anchors under whatever would start on nothing}. Wide bodies run together into a hollow box;
    where they part higher up, their walls hang over it. From the top down: each stretch with nothing below it goes on
    straight down until it meets a wall, the part or the bed. The same for the lines the anchors are welded along: where one
    runs through the inside of anchors grown together, there is a wall under it."""
    zs = sorted(z for z, s in A.items() if s is not None); got = {}; hang = above = None; must = LineString(); along = unary_union([LineString(np.asarray(q)[:, :2]).buffer(0.5) for q in lines]) if len(lines) else Polygon(); low_z = dict(zip(zs[1:], zs[:-1]))
    for z in reversed(zs):
        sec = A[z] if P.get(z) is None else A[z].difference(P[z])
        loops = lambda t, part=P.get(z): nosed(t, [], part) if _core(t, part) else []           # as one_pass lays them
        own = [LineString(q) for q in clip(lined(sec.intersection(out_in.buffer(LW / 2)), over_of(lines, z), out_in, None, loops), out_in)]
        own = unary_union(own) if own else LineString()
        if above is not None:
            low = [own.buffer(LW * 0.95)] + ([P[z].buffer(LW / 2)] if P.get(z) is not None else [])
            left = above.difference(unary_union(low)).intersection(sec.buffer(0.01))
            hang = [np.array(q.coords) for q in getattr(left, "geoms", [left]) if isinstance(q, LineString)
                    and (q.length >= 1.9 or q.length >= 0.5 and q.intersection(along).length > 0.6 * q.length)]    # others that short grow in from their ends
            if hang:
                got[z] = [np.array(LineString(q).simplify(0.02).coords) for q in hang]
                own = unary_union([own] + [LineString(q) for q in hang])
        must = unary_union([must] + [_between(q, low_z.get(z, 0.0), z) for q in lines])
        if not must.is_empty:
            low = unary_union([own.buffer(LW * 0.95)] + ([P[z].buffer(LW / 2)] if P.get(z) is not None else []))
            left = must.difference(low).intersection(sec.buffer(-LW / 2))
            under = [np.array(q.coords) for q in getattr(left, "geoms", [left]) if isinstance(q, LineString) and q.length >= 0.3]
            must = unary_union([LineString(q) for q in under]) if under else LineString()
            if under:
                must = linemerge(must) if must.geom_type == "MultiLineString" else must
                got.setdefault(z, []).extend(_reaching(np.array(q.coords), own, sec) for q in getattr(must, "geoms", [must]))
        above = own
    return got


def _reaching(q, walls, sec, far=6.0):
    """The short wall q drawn out at both ends to the walls around it: on its own inside a hollow anchor it is a column of dabs."""
    d = q[-1] - q[0]; m = np.hypot(*d)
    if m < 0.05 or walls.is_empty:
        return q
    d = d / m; ends = []
    for e, u in ((q[0], -d), (q[-1], d)):
        best = None
        for t in np.radians((0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90)):
            v = np.array([u[0] * np.cos(t) - u[1] * np.sin(t), u[0] * np.sin(t) + u[1] * np.cos(t)]); hit = LineString([e, e + v * far]).intersection(walls)
            if not hit.is_empty and (k := Point(*e).distance(hit)) * (1 + abs(t) / 2) < (9e9 if best is None else best[0]):
                best = (k * (1 + abs(t) / 2), e + v * max(k - LW / 2, 0))
        ends.append(None if best is None else best[1])
    p = np.vstack([t for t in (ends[0], q, ends[1]) if t is not None])
    return p if LineString(p).difference(sec.buffer(0.05)).length < 0.05 else q


def _between(q, lo, hi):
    """The stretch of a 3D line between two heights, seen from above."""
    q = np.asarray(q, float); out = []
    for a, b in zip(q[:-1], q[1:]):
        d = b[2] - a[2]
        t = (0.0, 1.0) if abs(d) < 1e-9 else sorted(((lo - a[2]) / d, (hi - a[2]) / d))
        if abs(d) < 1e-9 and not lo < a[2] <= hi:
            continue
        u, v = max(t[0], 0.0), min(t[1], 1.0)
        if v > u:
            out.append(LineString([(a + (b - a) * u)[:2], (a + (b - a) * v)[:2]]))
    return unary_union(out) if out else LineString()


def clip(paths, region, necks=False):
    """Keep only the parts of the polylines whose bead centre lies inside region; necks: a short path that comes through is
    kept, it ties a loop to the part."""
    out = []
    for P in paths:
        L = LineString(P)
        if len(P) > 3 and L.is_closed and L.difference(region.buffer(0.03)).length < 0.05:       # by a hair at the point of a nose
            out.append(np.asarray(P, float))
            continue
        g = L.intersection(region); least = 0.1 if necks and L.length < 0.5 else 0.3
        for q in ([g] if isinstance(g, LineString) else getattr(g, "geoms", [])):
            if isinstance(q, LineString) and q.length >= least:
                out.append(np.array(q.coords))
    if necks:                                               # one that lost its loop is a dab
        way = [LineString(q) for q in out]; out = [q for k, q in enumerate(out) if way[k].length >= 0.3 or any(t is not way[k] and t.length >= 0.3 and t.distance(way[k]) < 0.05 for t in way)]
    return out

def pull(d, t, pitch=5.0, shrink=0.7, edge=False):
    """MPa an anchor's weld takes d mm in from the end of its line, under t mm of part, the next anchor pitch mm away:
    fit to the layer by layer shrinkage model (weld_dash_sim.py, memory/design/weld-dash.md). The very end takes more,
    dashes() welds it whole. edge: at a corner or an edge of the part, sharp or rounded, a corner lifts EDGE times as much
    as the middle of a side (memory/design/curl-detection.md)."""
    t = np.clip(t, 0.6, 8.0)
    return 6.7 * np.sqrt(t) * np.exp(-np.maximum(0.0, np.asarray(d) - 3.0) / (4.6 * t ** 0.45)) \
        * np.clip(pitch / 5.0, 0.6, 2.0) ** 0.35 * max(shrink, 0.0) / 0.7 * (EDGE if edge else 1.0)


def dashes(s, layer, thick, pitch=5.0, shrink=0.7, gap=1.0, length=1.0, edge=False, held=(False, False)):
    """Welded stretches [(from, to)] along an anchor line. s: places along it (mm, ascending), layer: the layer that
    carries each (int), thick: mm of part above each. An even row from the middle of the line to its ends, which are
    welded 2 to 3 mm: they carry the most, whole line or not. Counted in layers: 1 welded and 2 left out where it pulls least, then 1 and 1, 2 and 1, 3 and
    1 where it pulls most: in the model that lifts no more than a whole line does, at any thickness. Only what lies in one layer for more than GAP_MAX (a level edge) is cut along the layer, GAP_MAX left out at most.
    held: whether the part itself holds the line's start and end (the root of a shelf): the pull grows from there to the
    free end, so the row goes from the free end in and thins out to the root, which gets no weld of its own. gap, length: factors on both; gap 0 = welded all along."""
    s = np.asarray(s, float); L = s[-1]
    if gap <= 0 or L <= 0:
        return [(0.0, L)]
    cut = np.r_[0, np.flatnonzero(np.diff(layer)) + 1, len(s)]
    atoms = []                                  # what is welded or left out as one: a layer's piece, or a bit of a level edge
    for a, b in zip(cut[:-1], cut[1:]):
        lo = 0.0 if a == 0 else (s[a - 1] + s[a]) / 2
        hi = L if b == len(s) else (s[b - 1] + s[b]) / 2
        n = 1 if hi - lo <= GAP_MAX + 1e-6 else int(np.ceil((hi - lo) / 0.1))
        e = np.linspace(lo, hi, n + 1); atoms += [(p, r, n == 1) for p, r in zip(e[:-1], e[1:])]
    A = np.array(atoms)[:, :2]; layerwise = np.array([a[2] for a in atoms]); mid = A.mean(axis=1); size = A[:, 1] - A[:, 0]
    t = np.interp(mid, s, thick)
    d = mid if held[1] and not held[0] else L - mid if held[0] and not held[1] else np.minimum(mid, L - mid)
    share = pull(d, t, pitch, shrink, edge) / HOLDS
    row = np.searchsorted((0.42, 0.6, 0.72), share)                             # which of the rhythms
    length = max(length, 0.1)
    end = lambda k: 0.0 if held[k] and not held[k + 1] else max(DASH * length, 0.5 * min(float(t[k]), 6.0) * min(1.0, shrink / 0.7))
    on = (A[:, 0] < end(0) - 0.05) | (A[:, 1] > L - end(-1) + 0.05)
    free = np.flatnonzero(~on)
    if not len(free):
        return [(0.0, L)]

    def weld(k):                                # (in layers, in mm)
        return max(1, int(round((1, 1, 2, 3)[row[k]] * length))), DASH * length * (1.5 if row[k] == 3 else 1.0)

    def skip(k):
        w = weld(k)[1]
        return max(1, int(round((2, 1, 1, 1)[row[k]] * gap))), float(np.clip(gap * w * (1 / np.clip(1.1 * share[k], 0.33, 0.75) - 1), 0.7, GAP_MAX))

    def take(k, step, much):
        """The pieces of one weld or one gap, from k on."""
        n, mm = much; got = []; w = 0.0
        while free[0] <= k <= free[-1]:
            if got and (len(got) >= n or w + size[k] > max(GAP_MAX, mm) + 0.01 if layerwise[k] else w >= mm - 0.05):
                break
            got.append(k); w += size[k]; k += step
        return got, k
    if held[0] != held[1]:                      # from the dense free end in to the root, thinner all the way
        starts = ((free[-1], -1),) if held[0] else ((free[0], 1),)
    else:                                       # the weld in the middle, then out to both ends
        c = int(np.argmin(np.abs(mid - (A[free[0], 0] + A[free[-1], 1]) / 2))); n, mm = weld(c)
        b = c
        while (b - c + 1 < n) if layerwise[c] else (b < free[-1] and A[b, 1] - mid[c] < mm / 2):
            if b >= free[-1]:
                break
            b += 1
        a = c
        while not layerwise[c] and a > free[0] and mid[c] - A[a, 0] < mm / 2:
            a -= 1
        on[a:b + 1] = True
        starts = ((a - 1, -1), (b + 1, 1))
    for k, step in starts:
        while free[0] <= k <= free[-1]:
            off, k = take(k, step, skip(k))
            if not free[0] <= k <= free[-1]:    # up to the welded end
                if not layerwise[off[-1]] and size[off].sum() < 0.5:                # too short to be one
                    on[off] = True
                break
            w, k = take(k, step, weld(k)); on[w] = True
    x = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
    return [(float(A[i, 0]), float(A[j - 1, 1])) for i, j in zip(x[::2], x[1::2])]


def welds_of(lines, tops, P, spacing=10.0, shrink=0.7, gap=1.0, length=1.0, mid=None, edges=True, feet=None, mids=True):
    """dashes() for every anchor line of an object: tops = its layers (top z), P = the part's section on each.
    mid: the bytes of the lines between edges and corners, None = all of them; edges=False: the others are welded whole; mids=False: these are.
    feet: {bytes of a line: where it stands on the part, [(x, y, height, normal z)]}: returns (welds, what is left out
    under the feet: [(lowest, highest z of the layers it takes, polygon the anchor keeps off the part in)]) instead. A
    foot takes the pull its weld above takes; it is dashed even where the weld above is whole."""
    from scipy.spatial import cKDTree
    tops = np.asarray(sorted(tops)); tab = []; to_ = np.r_[(tops[:-1] + tops[1:]) / 2, tops[-1:] + H / 2]        # a layer carries half a layer each way, as in contacts()
    for Q in lines:
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        s = np.linspace(0, l[-1], max(2, int(l[-1] / 0.02) + 2))
        tab.append((s, np.column_stack([np.interp(s, l, Q[:, k]) for k in range(3)])))
    every = [(s[::50], X[::50]) for s, X in tab]
    own = np.concatenate([np.full(len(s), n) for n, (s, _) in enumerate(every)]) if every else np.zeros(0)
    pts = np.concatenate([X for _, X in every]) if every else np.zeros((0, 3))
    deep = np.zeros(len(pts)); go = np.ones(len(pts), bool); at = shapely.points(pts[:, :2]) if len(pts) else None
    if len(pts):                                 # how much of the part lies on each place, up to the first layer without it
        for z in tops:
            on = np.flatnonzero(go & (z > pts[:, 2] + 0.1) & (z <= pts[:, 2] + 8.3))
            if not len(on):
                continue
            g = P.get(z)
            hit = shapely.dwithin(at[on], g, 0.6) if g is not None and not g.is_empty else np.zeros(len(on), bool)
            deep[on[hit]] = z - pts[on[hit], 2]; go[on[~hit]] = False
    def rooted(X, step):
        """Whether the part, or the bed, is right behind this end of a line."""
        e = X[0] if step > 0 else X[-1]
        if e[2] < 0.6:
            return True
        far = X[np.argmax(np.linalg.norm(X[:, :2] - e[:2], axis=1) >= 1.0) if step > 0 else
                len(X) - 1 - np.argmax(np.linalg.norm(X[::-1, :2] - e[:2], axis=1) >= 1.0)]
        u = e[:2] - far[:2]; n = np.linalg.norm(u); k = np.searchsorted(tops, e[2] - 1e-6) - 1
        g = P.get(tops[k]) if k >= 0 else None
        return bool(n > 0.5 and g is not None and not g.is_empty and shapely.dwithin(g, Point(*(e[:2] + u / n * 0.8)), 0.3))
    out = []; off = []
    for n, (s, X) in enumerate(tab):
        mine = own == n; near = spacing
        if (~mine).any():
            near = float(np.median(cKDTree(pts[~mine]).query(pts[mine])[0]))
        t = np.interp(s, every[n][0], deep[mine]); edge = mid is not None and np.asarray(lines[n]).tobytes() not in mid
        near = float(np.clip(near, 3.0, 10.0)); ends = (rooted(X, 1), rooted(X, -1))
        out.append([(0.0, s[-1])] if not (edges if edge else mids) else
                   dashes(s, np.searchsorted(to_, X[:, 2] - 1e-6), t, near, shrink, gap, length, edge, ends))
        F = (feet or {}).get(np.asarray(lines[n]).tobytes())
        if F is None:
            continue
        lt = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lines[n], axis=0), axis=1))]
        lf = np.r_[0, np.cumsum(np.linalg.norm(np.diff(F[:, :3], axis=0), axis=1))]
        sf = np.linspace(0, lf[-1], max(2, int(lf[-1] / 0.02) + 2)); at_ = lambda q: np.column_stack([np.interp(q, lf, F[:, k]) for k in range(4)])
        mids_ = tops - np.diff(np.r_[0.0, tops]) / 2                                  # the first layer over the surface
        w = dashes(sf, np.searchsorted(mids_, at_(sf)[:, 2]), np.interp(np.interp(sf, lf, lt), s, t), near, shrink, gap, length, edge, ends)
        for (_, a), (b, _) in zip(w[:-1], w[1:]):
            q = at_(np.linspace(a, b, max(2, int((b - a) / 0.1) + 1)))
            rise = 0.6 * np.sqrt(max(0.0, 1 - q[:, 3].min() ** 2)) / max(q[:, 3].min(), 0.5)      # across a slope it leans on it higher up
            if np.linalg.norm(q[-1, :2] - q[0, :2]) > 1e-3:
                off.append((q[:, 2].min(), q[:, 2].max() + rise, LineString(q[:, :2]).buffer(APART, cap_style=2, join_style=2)))
    return out if feet is None else (out, off)


def contacts(lines, z, h=H, welds=None):
    """Points of the anchor lines that this layer (top z) prints against: the line crossing the
    layer band, or a line lying in it (horizontal edge: its layer just under it).
    welds = the welded stretches of each line (dashes()): (welded points, zones of the gaps, where the anchor keeps off
    the part) instead."""
    out = []; gaps = []
    for m, Q in enumerate(lines):
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        t = np.linspace(0, L[-1], max(2, int(L[-1] / 0.1) + 2))
        P_ = np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
        sel = (P_[:, 2] > z - h - 1e-6) & (P_[:, 2] <= z + h + 1e-6)
        if not welds or len(welds[m]) < 2 or not sel.any():
            out += [q[:2] for q in P_[sel]]
            continue
        on = np.zeros(len(t), bool)
        for a, b in welds[m]:
            on |= (t >= a - 1e-9) & (t <= b + 1e-9)
        idx = np.flatnonzero(sel)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            own = run[(P_[run, 2] > z - h / 2 - 1e-6) & (P_[run, 2] <= z + h / 2 + 1e-6)]   # what this layer carries
            if not len(own):
                out += [q[:2] for q in P_[run]]
                continue
            whole = t[own[-1]] - t[own[0]] <= GAP_MAX
            weld = np.full(len(run), on[own[len(own) // 2]]) if whole else on[run]
            out += [q[:2] for q in P_[run[weld]]]
            no = own if whole and not weld[0] else own[:0] if whole else own[~on[own]]
            for r in np.split(no, np.flatnonzero(np.diff(no) > 1) + 1) if len(no) else ():
                i, j = (r[0], r[-1]) if whole else (max(r[0] - 1, run[0]), min(r[-1] + 1, run[-1]))
                q = P_[i:j + 1, :2]; n = np.linalg.norm(q[-1] - q[0])
                if n < 0.05:                                # straight up
                    gaps.append(Point(*q[0]).buffer(LW / 2 + GAP, 12)); continue
                e = (q[-1] - q[0]) / n * GAP                # past the end where the line leaves the layer, not into a dash
                a = [q[:1] - e] if whole or i == run[0] else []
                b = [q[-1:] + e] if whole or j == run[-1] else []
                gaps.append(LineString(np.vstack(a + [q] + b)).buffer(APART, cap_style=2, join_style=2))
    return (np.array(out), gaps) if welds else np.array(out)



class Dialect:
    """Comment tags of the two G-code dialects OrcaSlicer writes: Bambu printers (`; CHANGE_LAYER`,
    `; Z_HEIGHT:`, `; FEATURE:`, `; LINE_WIDTH:`) and every other printer (`;LAYER_CHANGE`, `;Z:`,
    `;TYPE:`, `;WIDTH:`). The anchor tags are written in the file's own dialect."""

    def __init__(self, lines):
        self.bbl = True
        for ln in lines:
            if ln.startswith("; CHANGE_LAYER"):
                break
            if ln.startswith(";LAYER_CHANGE"):
                self.bbl = False
                break
        if self.bbl:
            self.layer, self.z, self.feat, self.width = "; CHANGE_LAYER", "; Z_HEIGHT:", "; FEATURE:", "; LINE_WIDTH:"
            self.height = "; LAYER_HEIGHT:"
        else:
            self.layer, self.z, self.feat, self.width = ";LAYER_CHANGE", ";Z:", ";TYPE:", ";WIDTH:"
            self.height = ";HEIGHT:"

    def zval(self, ln):
        return float(ln[len(self.z):].strip())

    def tag(self, name):
        return f"; FEATURE: {name}" if self.bbl else f";TYPE:{name}"

    def wtag(self, w):
        return f"; LINE_WIDTH: {w:g}" if self.bbl else f";WIDTH:{w:g}"


_ARG = re.compile(r"([XYZEFIJ])([-+]?[\d.]+)")


class Machine:
    """What the slicer believes about the machine at each line: position, feedrate, E mode,
    retraction left in the nozzle (relative to the last extruding move), current tool and
    acceleration line. An anchor block leaves all of it as it found it."""

    def __init__(self):
        self.x = self.y = self.z = 0.0
        self.f = None
        self.abs_e = False
        self.e = 0.0
        self.retr = 0.0
        self.tool = 0
        self.accel = None

    def snap(self):
        return dict(x=self.x, y=self.y, z=self.z, f=self.f, abs_e=self.abs_e, e=self.e,
                    retr=self.retr, tool=self.tool, accel=self.accel)

    def feed(self, ln):
        """Apply one line; returns (x0, y0, x1, y1, de) for an extruding XY move, else None."""
        c = ln.split(";", 1)[0].strip()
        if not c:
            return None
        head = c.split(None, 1)[0]
        if head in ("G0", "G1", "G2", "G3"):
            v = dict(_ARG.findall(c))
            x0, y0 = self.x, self.y
            if "X" in v: self.x = float(v["X"])
            if "Y" in v: self.y = float(v["Y"])
            if "Z" in v: self.z = float(v["Z"])
            if "F" in v: self.f = float(v["F"])
            if "E" in v:
                e = float(v["E"])
                de = e - self.e if self.abs_e else e
                if self.abs_e:
                    self.e = e
                xy = (self.x, self.y) != (x0, y0)
                if de > 0 and xy:
                    self.retr = 0.0
                    return x0, y0, self.x, self.y, de
                self.retr = max(0.0, self.retr - de)
            return None
        if head == "G92":
            v = dict(_ARG.findall(c))
            if "E" in v:
                self.e = float(v["E"])
        elif head == "M82":
            self.abs_e = True
        elif head == "M83":
            self.abs_e = False
        elif head == "M204":
            self.accel = c
        elif re.match(r"^T\d+$", head):
            self.tool = int(head[1:])
        return None


def _cfg_list(lines, key):
    """Values of `; key = a,b,c` (or `; key: ...`) from the G-code's config block, last wins."""
    pat = re.compile(r"^; %s\s*[=:]\s*(.*)$" % re.escape(key))
    for ln in reversed(lines):
        m = pat.match(ln)
        if m:
            out = []
            for s in m.group(1).split(","):
                try:
                    out.append(float(s.strip().rstrip("%")))
                except ValueError:
                    out.append(None)
            return out
    return []


def fuzz(lines):
    """mm a fuzzy skin may move a wall out or in: fuzzy_skin_thickness, 0 when it is off."""
    on = next((ln.split("=", 1)[1].strip() for ln in reversed(lines) if ln.startswith("; fuzzy_skin = ")), "none")
    return 0.0 if on in ("none", "disabled_fuzzy") else _pick(_cfg_list(lines, "fuzzy_skin_thickness"), 0, 0.0)


def _pick(vals, i, default):
    v = vals[i] if 0 <= i < len(vals) else (vals[0] if vals else None)
    return default if v is None else v


def brim_setting(lines):
    """Anchor brim from the slicer's config block: (width, gap to the object) = brim_width and
    brim_object_gap; width 0 when brims are off."""
    cfg = {}
    for ln in lines[::-1]:
        m = re.match(r"^; (brim_type|brim_width|brim_object_gap) = (.*)$", ln)
        if m:
            cfg.setdefault(m.group(1), m.group(2).strip())
        if len(cfg) == 3:
            break

    def num(k):
        try:
            return max(0.0, float(cfg.get(k, "0").split(",")[0]))
        except ValueError:
            return 0.0
    return (0.0 if cfg.get("brim_type") == "no_brim" else num("brim_width")), num("brim_object_gap")


def _plate(lines):
    """The bed the nozzle reaches, from the slicer's config block, or None."""
    for q in _cfg_strings(lines, "printable_area"):
        try:
            at = [tuple(map(float, c.split("x"))) for c in q.split(",")]
            return Polygon(at).buffer(0) if len(at) > 2 else None
        except ValueError:
            return None
    return None


def _cfg_strings(lines, key):
    k = f"; {key} = "
    return [ln[len(k):].strip() for ln in lines if ln.startswith(k)][-1:]


def _arc(x, y, nx, ny, v, cw):
    cx, cy = x + float(v.get("I", 0)), y + float(v.get("J", 0))
    a0, a1 = np.arctan2(y - cy, x - cx), np.arctan2(ny - cy, nx - cx)
    d = (a0 - a1) % (2 * np.pi) if cw else (a1 - a0) % (2 * np.pi)
    r = np.hypot(x - cx, y - cy); n = max(2, int(r * d / 0.3) + 1)
    t = a0 - np.linspace(0, d, n) if cw else a0 + np.linspace(0, d, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def brim_paths(F, busy, part, w, gap, keep=None, laid=None):
    """Rings around the anchor footprint F (layer 1) out to w, close by it and by each other, so that they fuse and the brim
    holds the anchor down (user, 2026-12-31); gap: mm to leave there instead. A line's width at least from the part's first layer (squashed onto the bed they bake together:
    user, 2026-12-31), bead centres where the bed is free;
    a ring may touch other beads of the slicer (its own brim: they fuse)."""
    if F.is_empty or w <= 0:
        return []
    step = LW - H * (1 - np.pi / 4)                         # beads with round sides side by side, no gap between them
    free = F.buffer(gap + w, 8).difference(F.buffer(gap + step - LW / 2 - 0.01, 8))
    if part is not None and not part.is_empty:
        free = free.difference(part.buffer(max(gap, LW) + LW / 2, 8))
    if busy is not None and not busy.is_empty:
        free = free.difference(busy.buffer(step - LW / 2 - 0.01, 4))
    out = []
    for k in range(1, int(round(w / step)) + 1):
        for q in polys(F.buffer(gap + step * k - LW / 2, 8)):
            for c in [q.exterior] + list(q.interiors):
                out.append(np.array(c.coords))
    out = clip(out, free)
    if gap > 0:
        return out
    # slots too narrow for one more ring get a line along each: between the beads laid, also inside the footprint
    own = unary_union(([F] if laid is None else [LineString(q).buffer(LW / 2, 4) for q in laid if len(q) > 1]) + [LineString(q).buffer(LW / 2, 4) for q in out])
    slots = own.buffer(0.3, 8).buffer(-0.3, 8).difference(own if busy is None else own.union(busy.difference(F))).buffer(-0.14)
    if part is not None and not part.is_empty:
        slots = slots.difference(part.buffer(1.5 * LW, 8))
    if keep is not None and not keep.is_empty:                                   # a forbidden zone stays clear of the bead itself
        slots = slots.difference(keep.buffer(LW / 2, 4))
    return out + [np.array(t) for g in polys(slots) if g.length > 2.5 for t in _strokes(g) if np.hypot(*(t[1] - t[0])) >= 1.0]


_START = re.compile(r"^(; start printing object, unique label id:\s*(\S+)|EXCLUDE_OBJECT_START NAME=(\S+)|M486 S(\d+))")
_STOP = re.compile(r"^(; stop printing object, unique label id:|EXCLUDE_OBJECT_END|M486 S-1)")
_NOT_PART = ("Support", "Brim", "Skirt", "Prime tower", "Wipe tower", "Custom")
_NAMED = re.compile(r"^; printing object (.*) id:(\d+) copy (\d+)\s*$")


def scan(lines, d):
    """One pass over the slicer's G-code. Returns
      layers: [(z, line index of the layer's first move = fallback insertion point, machine there)]
      occ:    [(z, line index right after an object's start marker, label, machine there)]
      keys:   label -> (object index, copy, name) from the `; printing object` comments
      walls:  (label, z) -> bbox of the outer and overhang walls [x0, y0, x1, y1] (label None = whole layer)
      epm:    label -> [E/mm of outer walls on layer 1, on the rest]
      tools:  label -> {tool: outer wall length}
      beads:  first-layer extrusions (Nx2 polylines)
      own:    label -> the layers the object itself is printed on (supports may have layers of their own)"""
    st = Machine()
    layers, occ, keys, walls, epm, tools, beads = [], [], {}, {}, {}, {}, []
    short = {}                                 # E and length of the outer walls in pieces up to 2 mm: a round part has no other
    own = collections.defaultdict(set)
    z = None; z1 = None; feat = ""; wipe = False; stage = 0; label = None; named = None
    for i, ln in enumerate(lines):
        if ln.startswith(d.feat):
            feat = ln[len(d.feat):].strip()
        elif ln.startswith("; WIPE_START"):
            wipe = True
        elif ln.startswith("; WIPE_END"):
            wipe = False
        if ln.startswith(d.layer):
            stage = 1
        elif stage == 1 and ln.startswith(d.z):
            z = d.zval(ln); stage = 2
            z1 = z if z1 is None else z1
        elif stage == 2 and (ln.startswith("; start printing object") or ln.startswith("M624")
                             or _START.match(ln) or (not wipe and re.match(r"^(G17|G[0-3] .*[XYZ])", ln))):
            # Orca writes the layer mark before the wipe of the layer below: skip it, and stay
            # outside the object's skip block (M624/M625)
            stage = 0
            layers.append((z, i, st.snap()))
        m = _NAMED.match(ln)
        if m:
            named = (int(m.group(2)), int(m.group(3)), m.group(1))
        m = _START.match(ln)
        if m:
            label = next(g for g in m.groups()[1:] if g)
            if named is not None:
                keys.setdefault(label, named)
            named = None
            k = i + 1
            if m.group(2) and k < len(lines) and lines[k].startswith("M624"):
                k += 1
            if z is not None:              # markers and M624 move nothing: the state here holds at k
                occ.append((z, k, label, st.snap()))
        elif _STOP.match(ln):
            label = None
        seg = st.feed(ln)
        if seg is None or z is None:
            continue
        x0, y0, x1, y1, de = seg
        if not feat.startswith(_NOT_PART):
            own[label].add(z); own[None].add(z)
        if z <= z1 + 1e-6:
            if ln.startswith("G2") or ln.startswith("G3"):
                beads.append(_arc(x0, y0, x1, y1, dict(_ARG.findall(ln.split(";")[0])), ln.startswith("G2")))
            else:
                beads.append(np.array([[x0, y0], [x1, y1]]))
        if feat not in ("Outer wall", "Overhang wall"):
            continue
        # the outline is the outer walls plus the overhang walls: where a part overhangs (the
        # parts that need anchors) part of its outer contour is printed as overhang wall
        if ln.startswith("G2") or ln.startswith("G3"):    # an arc bulges past its end points
            q = _arc(x0, y0, x1, y1, dict(_ARG.findall(ln.split(";")[0])), ln.startswith("G2"))
            ex = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
        else:
            ex = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        for lab in (label, None):
            b = walls.setdefault((lab, round(z, 4)), [np.inf, np.inf, -np.inf, -np.inf])
            b[0] = min(b[0], ex[0]); b[1] = min(b[1], ex[1]); b[2] = max(b[2], ex[2]); b[3] = max(b[3], ex[3])
        if feat != "Outer wall":
            continue
        L = float(np.hypot(x1 - x0, y1 - y0)); k = 0 if z <= z1 + 1e-6 else 1
        if L > 2:
            epm.setdefault(label, ([], []))[k].append(de / L)
        arc = L if ln[1] in "01" else float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        s = short.setdefault(label, np.zeros((2, 2))); s[k] += (de, arc)
        t = tools.setdefault(label, {}); t[st.tool] = t.get(st.tool, 0.0) + L
    for k, s in short.items():
        a, b = epm.setdefault(k, ([], []))
        if not a and not b:
            a.extend(s[0, :1] / s[0, 1] if s[0, 1] > 1 else []); b.extend(s[1, :1] / s[1, 1] if s[1, 1] > 1 else [])
    med = {k: (float(np.median(a or b)) if (a or b) else None, float(np.median(b or a)) if (a or b) else None)
           for k, (a, b) in epm.items()}
    return layers, occ, keys, walls, med, tools, beads, z1, own


def block(z, paths, epm, first, st, cfg, tags, back):
    """G-code for one anchor block: from the machine state st back to the same state."""
    R = max(cfg["retract"], st["retr"])
    z += cfg.get("z_offset", 0.0)                 # the layer marks do not count it, the moves do
    zt = max(st["z"], z + cfg["hop"])
    g = ["; ANCHOR_START"]
    if st["abs_e"]:
        g.append("M83")
    if cfg.get("accel"):
        g.append(f"M204 S{cfg['accel'][1 if first else 0]:g}")
    if R - st["retr"] > 1e-6:
        g.append(f"G1 E-{R - st['retr']:.5f} F{F_RETRACT}")
    f = F_FIRST if first else F_PRINT
    near = cfg.get("near", 0.0)                   # from dash to dash the nozzle goes straight, without a retraction
    hop = lambda k: not 0 < k < len(paths) or float(np.hypot(*(paths[k][0] - paths[k - 1][-1]))) > near
    for k, P in enumerate(paths):
        if hop(k):
            g += [f"G1 Z{zt:.3f} F{F_Z}", f"G1 X{P[0, 0]:.3f} Y{P[0, 1]:.3f} F{cfg['travel']:g}", f"G1 Z{z:.3f} F{F_Z}",
                  f"G1 E{R:.5f} F{F_RETRACT}", *tags, f"G1 F{f}"]
        else:
            g += [f"G1 X{P[0, 0]:.3f} Y{P[0, 1]:.3f} F{cfg['travel']:g}", f"G1 F{f}"]
        for a, b, w in zip(P[:-1], P[1:], thin(P)):
            L = float(np.hypot(*(b - a)))
            if L > 1e-4:
                g.append(f"G1 X{b[0]:.3f} Y{b[1]:.3f} E{L * epm * w:.5f}")
        if hop(k + 1):
            g.append(f"G1 E-{R:.5f} F{F_RETRACT}")
    g += [f"G1 Z{zt:.3f} F{F_Z}", f"G1 X{st['x']:.3f} Y{st['y']:.3f} F{cfg['travel']:g}", f"G1 Z{st['z']:.3f} F{F_Z}"]
    if R - st["retr"] > 1e-6:
        g.append(f"G1 E{R - st['retr']:.5f} F{F_RETRACT}")
    if st["abs_e"]:
        g += ["M82", f"G92 E{st['e']:.5f}"]
    if cfg.get("accel") and st["accel"]:
        g.append(st["accel"])
    if st["f"]:
        g.append(f"G1 F{st['f']:g}")
    g += [*back, "; ANCHOR_END"]          # the slicer does not repeat its tags after our block
    return g


class Cancelled(Exception):
    pass


def anchor_gcode(lines, items, log=print, brim=None, progress=None, cancelled=None, dash=None, interface=0.0, dash_edges=True, dash_feet=True, one_line=False, width=-1.0, dash_mids=True):
    """Write the anchors into the G-code lines (list of str, no newlines) of a sliced plate.

    items: one per sliced object, dict(part, body, lines[, ref, index, name]): the part and the
    raw anchor shape (trimesh) and the anchor lines (Nx3) in the frame of the object's slices;
    ref = dict(z, center, size) of the slice island bbox on the layer z (none: the meshes already
    sit in the G-code frame); index, name = the object's index in the print and its name (the
    `; printing object <name> id:<index>` comments). Each instance of the object in the
    G-code (start marker of the exclude-object labels) gets its anchors right after its start
    marker on every layer, so they print with its nozzle and filament; without markers the anchors
    of all objects go at the start of the layer. brim: (width, gap) of the anchor brim, width 0 =
    none; None = the slicer's brim_width / brim_object_gap. item["instead"] = dict(lines, zone, reach): anchor lines that
    stand in for the slicer's supports there (support_swap.py). dash: (factor on the gaps, factor on the welds):
    the weld along the anchor lines comes in dashes worked out from the pull of the shrinkage at each place (dashes()),
    between them the anchor ends a layer below the part; item["shrink"] = %, item["spacing"] = mm, item["mid"]: the lines
    between edges and corners (anchor_trees.build_object), the others are welded closer, or whole with dash_edges=False; dash_mids=False: the lines between whole.
    item["past"]: {bytes of a line: mm} of the anchors that stand out past the part's outline and are printed there
    (anchor_trees.build_object); the others are printed under the part only.
    item["closer"]: a function that builds the item's anchors anew with those of some lines (their bytes) kept in the part's
    shade, (body, bodies, past): for the ones that have no room beside the part on this plate. Without it they are left out.
    item["feet"]: where anchors stand on the part (the same): dashed too, or whole with dash_feet=False.
    interface: mm, width of the weld printed with the slicer's support interface filament (it holds less than the part's
    own, so the weld is wider and has no dashes) on the layers where the slicer has it loaded for this object; no change
    of filament is added. 0 = the weld is printed with the part's filament.

    width: mm, how wide an anchor touches the part under a steep edge, -1 = one line of the slicer; one to two lines wide.

    Returns (new lines, stats dict)."""
    global LW
    from anchor_trees import outline, beyond
    from shapely.affinity import translate
    stats = dict(weld=0, bare=0, bare_at=[], objects=0, instances=0, anchors=0, left_out=0, blocks=0, length=0.0, brim=0.0, filament=0.0,
                 grams=0.0, cut=0.0, cut_brim=0.0, instead=0.0, soft=0.0)
    if any(ln.startswith("; ANCHOR_START") for ln in lines):
        log("the G-code already holds anchors: left as it is")
        return lines, stats
    d = Dialect(lines)
    lw = next((float(ln[len(d.width):].strip()) for i, ln in enumerate(lines) if ln.startswith(d.width)
               and i and lines[i - 1].startswith(d.tag("Outer wall"))), None)
    if lw:
        LW = lw
    layers, occ, keys, walls, epm, tools, beads, z1, printed = scan(lines, d)
    if not layers:
        log(f"no '{d.z}' layer marks: anchors not written")
        return lines, stats
    ztops = sorted({z for z, _, _ in layers})
    hs = dict(zip(ztops, np.diff([0.0] + ztops)))
    bw, bgap = brim_setting(lines) if brim is None else (max(0.0, float(brim[0])), max(0.0, float(brim[1])))
    dens = _cfg_list(lines, "filament_density"); diam = _cfg_list(lines, "filament_diameter")
    cfg = dict(retract=_pick(_cfg_list(lines, "retraction_length"), 0, RETRACT),
               hop=max(_pick(_cfg_list(lines, "z_hop"), 0, HOP), 0.2), z_offset=_pick(_cfg_list(lines, "z_offset"), 0, 0.0),
               travel=min(_pick(_cfg_list(lines, "travel_speed"), 0, F_TRAVEL / 60) * 60, F_TRAVEL))
    if dash and dash[0] <= 0:
        dash = None
    if dash:
        cfg["near"] = GAP_MAX + 2 * LW + 1.0
    acc = (_pick(_cfg_list(lines, "outer_wall_acceleration"), 0, None),
           _pick(_cfg_list(lines, "initial_layer_acceleration"), 0, None))
    if acc[0] and acc[1]:
        cfg["accel"] = acc
    labels = sorted({o[2] for o in occ}, key=str)
    marked = bool(labels)

    own_z = collections.defaultdict(list)       # the layers each label prints walls on
    for lab_, z_ in walls:
        own_z[lab_].append(z_)

    def bbox(lab, z):
        # objects may have layers of their own (variable layer height): the label's own layer
        # nearest to z, within half a layer
        zs = own_z.get(lab)
        if zs:
            zn = min(zs, key=lambda q: abs(q - z))
            if abs(zn - z) <= 0.5 * max(hs.get(min(ztops, key=lambda q: abs(q - z)), 0.2), 0.1):
                z = zn
        b = walls.get((lab, round(z, 4)))
        if b is None or not np.isfinite(b[0]):
            return None
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), np.array([b[2] - b[0], b[3] - b[1]])

    # where each object prints: (label, shift) per instance. The object's index and name (the
    # `; printing object` comments) pick its instances, its size checks them: an index from a
    # slice before an object was deleted points at another object
    loose = 2 * fuzz(lines)                  # both sides of the outline wander
    inst, room = [], []                      # room: every instance with its part, anchored or not
    for n, it in enumerate(items):
        if it.get("part") is None:
            continue
        ref = it.get("ref") or _ref_of(it["part"], ztops, hs)
        if ref is None:
            continue
        ref = dict(ref, z=min(ztops, key=lambda z: abs(z - ref["z"])))
        want = np.array(ref["size"]) - LW            # walls sit lw/2 inside the slice

        def fits(lab):
            bb = bbox(lab, ref["z"])
            return bb is not None and np.all(np.abs(bb[1] - want) < max(0.3, 0.02 * want.max()) + loose)
        pool = labels if marked else [None]
        if keys and it.get("name") is not None:
            pool = [lab for lab in pool if keys.get(lab, (None, None, None))[2] == it["name"]]
        hit = [lab for lab in pool if fits(lab)]
        if it.get("index") is not None and keys:
            by_index = [lab for lab in hit if keys.get(lab, (None,))[0] == it["index"]]
            hit = by_index or hit
        here = [(n, lab, np.r_[bbox(lab, ref["z"])[0] - np.array(ref["center"]), 0.0]) for lab in hit]
        room += here
        if it.get("body") is not None:
            stats["objects"] += bool(hit)
            inst += here
    if not inst:
        log("no object of the G-code matched the slices")
        return lines, stats
    stats["instances"] = len(inst)

    # an anchor that would go through another object (a part resting on or in another one: its
    # overhang is carried by that object, not by air) is left out on that instance
    def mids(top, bottom=0.0):
        zt = [z for z in ztops if z - hs[z] < top and z > bottom]
        return zt, [z - hs[z] / 2 for z in zt]
    psec = {}

    def part_at(m, z):
        if m not in psec:
            zt, zm = mids(items[m]["part"].bounds[1][2])
            psec[m] = dict(zip(zt, sections(items[m]["part"], zm)))
        return psec[m].get(z)
    plate = _plate(lines); items = list(items)

    def crowded(skip):
        """The anchors beside their part (item["past"]) that have no room there on some instance: off the bed, at another object
        or in its anchors. {item: the bytes of their lines}"""
        from anchor_trees import _solid
        solid = {}

        def of(n, k, sh):
            if (n, k) not in solid:
                solid[n, k] = _solid(items[n]["part"] if k is None else items[n]["bodies"][k])
            return solid[n, k].translate(tuple(map(float, sh)))
        bad = {}; far = []; near = []
        for n, lab, sh in inst:
            it = items[n]
            for k, (q, b) in enumerate(zip(it["lines"], it.get("bodies") or [])):
                if b is not None:
                    q = np.asarray(q).tobytes(); far += [(n, lab, sh, k, q, b.bounds + sh, q in (it.get("past") or {}))]
        near = [(n, lab, sh, None, None, items[n]["part"].bounds + sh, False) for n, lab, sh in room] + far
        for i, (n, lab, sh, k, q, box, out) in enumerate(far):
            if not out or q in skip.get(n, ()):
                continue
            if plate is not None and not plate.contains(shapely.box(*box[0][:2], *box[1][:2])):
                bad.setdefault(n, set()).add(q); continue
            for n2, lab2, sh2, k2, q2, box2, out2 in near:
                if (n2, lab2) == (n, lab) or q2 in bad.get(n2, ()) or np.any(box2[0] > box[1] + 2 * LW) or np.any(box[0] > box2[1] + 2 * LW):
                    continue                             # of two anchors in each other's way one gives way
                if of(n, k, sh).min_gap(of(n2, k2, sh2), 2 * LW) < 2 * LW - 1e-3:
                    bad.setdefault(n, set()).add(q); break
        return bad
    close = {}
    for _ in range(3):                                   # built anew within the part's shade, if the caller can do that
        more = {n: q for n, q in crowded(close).items() if items[n].get("closer")}
        if not more:
            break
        for n, q in more.items():
            close[n] = close.get(n, set()) | q; body, bodies, past = items[n]["closer"](close[n])
            items[n] = dict(items[n], bodies=bodies, past=past, body=items[n]["body"] if body is None else body)
        stats["closer"] = sum(map(len, close.values()))
    if close:
        log(f"{stats['closer']} anchor(s) kept under the part: no room beside it")
    blocked = {}
    for n, lab, sh in inst:
        it = items[n]
        each = it.get("bodies") or [it["body"]]
        lo_hi = [None if b is None else (b.bounds + sh) for b in each]
        out = set()
        for m, lab2, sh2 in room:
            if (m, lab2) == (n, lab):
                continue
            pb = items[m]["part"].bounds + sh2
            for k, b in enumerate(each):
                if b is None or k in out:
                    continue
                lo, hi = lo_hi[k]
                if np.any(hi[:2] <= pb[0][:2] + 0.05) or np.any(lo[:2] >= pb[1][:2] - 0.05):
                    continue
                zt, zm = mids(min(hi[2], pb[1][2]), max(lo[2], pb[0][2]))
                vol = 0.0
                for z, s in zip(zt, sections(b, zm)):
                    o = part_at(m, z)
                    if s is not None and o is not None:
                        vol += translate(s, sh[0], sh[1]).intersection(translate(o, sh2[0], sh2[1])).area * hs[z]
                if vol > BLOCK_VOL:
                    out.add(k)
        if plate is not None and it.get("bodies"):
            for k, (q, b) in enumerate(zip(it["lines"], each)):
                if b is not None and np.asarray(q).tobytes() in (it.get("past") or {}) and not plate.contains(shapely.box(*lo_hi[k][0][:2], *lo_hi[k][1][:2])):
                    out.add(k)
        if out:
            blocked[(n, lab)] = out
    if blocked:
        log(f"{sum(map(len, blocked.values()))} anchor(s) left out: they would go through another object or off the bed")

    # an object prints on its own layers: supports (independent layer height) and other objects add
    # layers in between, which are no layers of its anchors
    def own_layers(lab):
        zt = sorted(printed.get(lab) or printed.get(None) or ztops)
        return zt, dict(zip(zt, np.diff([0.0] + zt)))

    def own_mids(lab, top):
        zt, h = own_layers(lab)
        zt = [z for z in zt if z - h[z] < top]
        return zt, [z - h[z] / 2 for z in zt], h

    # per object (and per instance with anchors left out): sections of the anchor shape and the
    # part on every layer, in its own frame
    geo = {}
    for n, lab, _ in inst:
        it = items[n]
        drop = blocked.get((n, lab))
        key = (n, lab) if drop else (n, None)
        if key in geo:
            continue
        if drop:
            each = it.get("bodies") or [it["body"]]
            keep = [k for k, b in enumerate(each) if b is not None and k not in drop]
            if not keep:
                geo[key] = None
                continue
            top = max(each[k].bounds[1][2] for k in keep)
            zt, zm, h = own_mids(lab, top)
            per = [sections(each[k], zm) for k in keep]
            A = {z: unary_union([s for s in col if s is not None]) for z, col in zip(zt, zip(*per))}
            A = {z: (g if g is not None and not g.is_empty else None) for z, g in A.items()}
            lns = [it["lines"][k] for k in keep] if it.get("bodies") else it["lines"]
        else:
            zt, zm, h = own_mids(lab, it["body"].bounds[1][2])
            A = dict(zip(zt, sections(it["body"], zm)))
            lns = it["lines"]                   # an edge no anchor fitted on gets no weld either
            if it.get("bodies") and len(it["bodies"]) == len(lns):
                lns = [q for q, b in zip(lns, it["bodies"]) if b is not None]
        if (n, None) in geo and geo[(n, None)] is not None:
            P, out = geo[(n, None)]["P"], geo[(n, None)]["out"]
        else:
            zp, zpm, _ = own_mids(lab, it["body"].bounds[1][2])
            P, out = dict(zip(zp, sections(it["part"], zpm))), outline(it["part"])
        A = rounded(A, P)
        kept = keep if drop else [k for k, b in enumerate(it.get("bodies") or []) if b is not None]
        far = beyond([it["lines"][k] for k in kept], [it["bodies"][k] for k in kept], it.get("past")) if it.get("past") and it.get("bodies") else []
        w = welds_of(lns, sorted(set(P)), P, it.get("spacing") or 10.0, it.get("shrink") or 0.7, *dash,
                     mid=it.get("mid"), edges=dash_edges, feet=(it.get("feet") or {}) if dash_feet else {}, mids=dash_mids) if dash else (None, [])
        geo[key] = dict(A=A, P=P, out=out, far=far, lines=lns, h=h, welds=w[0], off=w[1], stands=any(np.asarray(q).tobytes() in (it.get("feet") or {}) for q in lns))
    inst = [(n, lab, sh) for n, lab, sh in inst if geo[(n, lab) if (n, lab) in blocked else (n, None)] is not None]
    stats["instances"] = len(inst)
    stats["anchors"] = sum(len(geo[(n, lab) if (n, lab) in blocked else (n, None)]["lines"]) for n, lab, _ in inst)
    stats["left_out"] = sum(map(len, blocked.values()))
    if not inst:
        log("every anchor would go through another object: none written")
        return lines, stats
    lent = {}

    def taken(n, lab, sh):
        """Where the end of an anchor does not reach past the outline: near another object, off the bed; and the
        half of the gap to another object that is the other's, where not even its last stroke comes."""
        if (n, lab) not in lent:
            seen = lambda m, k, s: translate(outline(items[m]["part"]), s[0], s[1])
            own = seen(n, lab, sh); bad, half = [], []; a = np.array(own.bounds)
            for m, lab2, sh2 in room:
                b = (items[m]["part"].bounds + sh2)[:, :2].ravel()
                if (m, lab2) == (n, lab) or a[0] - 2 * MOST > b[2] or b[0] > a[2] + 2 * MOST or a[1] - 2 * MOST > b[3] or b[1] > a[3] + 2 * MOST:
                    continue
                q = seen(m, lab2, sh2); gap = own.distance(q); bad.append(q.buffer(max(1.5 * LW, gap / 2 + LW), 8))
                if gap > 0.1:
                    half.append(q.buffer(gap / 2 + LW / 2 + 0.05, 8))
            if plate is not None:
                bad.append(own.buffer(2 * MOST).difference(plate.buffer(-LW / 2)))
            lent[(n, lab)] = unary_union(bad), unary_union(half)
        return lent[(n, lab)]

    # where each anchor block goes: the instance's first block on the layer printed with the
    # tool of its outer walls (else its first block); without markers the start of the layer
    at = {}
    if marked:
        first_occ = {}
        for z, i, lab, st in occ:
            key = (lab, round(z, 4))
            main = max(tools.get(lab, {0: 1.0}).items(), key=lambda kv: kv[1])[0]
            if key not in first_occ or (first_occ[key][2]["tool"] != main and st["tool"] == main):
                first_occ[key] = (z, i, st)
    # where the slicer prints this object's support interface with a filament of its own: the place for the weld
    itool = int((_cfg_list(lines, "support_interface_filament") or [0])[0] or 0) - 1
    soft = {}
    if interface and marked and itool >= 0:
        for z, i, lab, st in occ:
            main = max(tools.get(lab, {0: 1.0}).items(), key=lambda kv: kv[1])[0]
            if st["tool"] == itool != main and z > z1 + 1e-6:
                soft.setdefault((lab, round(z, 4)), (i, st, main))
    flow = _cfg_list(lines, "filament_flow_ratio")
    busy = unary_union([LineString(q).buffer(LW / 2, 4) for q in beads]) if beads and bw else Polygon()
    jobs = []
    gkey = {(n, lab): ((n, lab) if (n, lab) in blocked else (n, None)) for n, lab, _ in inst}
    for n, lab, sh in inst:
        for z in sorted(geo[gkey[(n, lab)]]["A"]):
            if marked:
                o = first_occ.get((lab, round(z, 4)))
                if o is None:
                    continue
                jobs.append((o[1], z, n, lab, sh, o[2]))
            else:
                L = next(((i, st) for zz, i, st in layers if abs(zz - z) < 1e-6), None)
                if L is not None:
                    jobs.append((L[0], z, n, lab, sh, L[1]))
    jobs.sort(key=lambda j: (j[0], j[2]))
    blocks = {}; bands = []
    nz = len({j[1] for j in jobs}) or 1
    seen_z = set(); over = {}; bead = {}; side = {}; under = {}                  # per instance: its anchors on the layer below
    feet = []                                   # first layer: every anchor stands before any brim is laid

    def write(i, z, n, lab, st, paths, nb, main=None):
        lm = epm.get(lab) or epm.get(None) or next(iter(epm.values()), None)
        if lm is None or lm[0] is None:
            return False
        first = z <= z1 + 1e-6
        e = lm[0] if first else lm[1]
        if main is not None:             # the flow was measured on the part's filament
            e *= _pick(flow, st["tool"], 1.0) / _pick(flow, main, 1.0) * (_pick(diam, main, 1.75) / _pick(diam, st["tool"], 1.75)) ** 2
        tags = [d.tag("Anchor"), d.wtag(LW)]
        back = [t for t in (_tag_at(lines, i, d.feat), _tag_at(lines, i, d.width)) if t]
        blocks.setdefault(i, []).extend(block(z, paths, e, first, st, cfg, tags, back))
        L = sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P in paths)
        stats["blocks"] += 1; stats["length"] += L; stats["brim"] += nb; stats["filament"] += L * e
        r = _pick(diam, st["tool"], 1.75) / 2
        stats["grams"] += L * e * np.pi * r * r * _pick(dens, st["tool"], 1.24) / 1000
        return True

    for i, z, n, lab, sh, st in jobs:
        if cancelled and cancelled():
            raise Cancelled()
        if z not in seen_z:
            seen_z.add(z)
            if progress:
                progress(len(seen_z) / nz, f"writing anchors: layer {len(seen_z)} of {nz}")
        it, g = items[n], geo[gkey[(n, lab)]]
        sec = g["A"].get(z)
        if sec is None:
            continue
        sec = translate(sec, sh[0], sh[1])
        ps = g["P"].get(z)
        ps = translate(ps, sh[0], sh[1]) if ps is not None else None
        if "shade" not in g:                 # where an anchor that stands out meets the outline there is a notch: it cut the loop open
            g["shade"] = unary_union([g["out"]] + [q for q, _ in g["far"]]).buffer(0.6, 8).buffer(-0.6, 8).union(g["out"]) if g["far"] else g["out"]
            g["shade_in"] = g["shade"].buffer(-LW / 2 + 0.01, join_style=2)
        out_, out_in = (translate(g[k], sh[0], sh[1]) for k in ("shade", "shade_in"))
        first = z <= z1 + 1e-6
        if ps is not None:
            sec = sec.difference(ps.buffer(LW) if first else ps)          # on the bed a line's width off, as its brim
        si = soft.get((lab, round(z, 4)))
        cp, no = contacts([q + sh for q in g["lines"]], z, g["h"][z], g["welds"]) if g["welds"] and not si else (contacts([q + sh for q in g["lines"]], z, g["h"][z]), [])
        barred = None
        if it.get("no") is not None and not first:       # the forbidden zone, half a line around: no weld there, no bead
            if "barred" not in g:
                zs_ = sorted(g["P"]); g["barred"] = dict(zip(zs_, it["no"].slices([(q - g["h"][q], q) for q in zs_])))
            barred = g["barred"].get(z)
            if barred is not None:
                barred = translate(barred, sh[0], sh[1]).buffer(LW / 2, 8)
                if len(cp):
                    cp = cp[~shapely.contains_xy(barred, cp[:, 0], cp[:, 1])]
        top = None
        if len(cp) and not first:        # weld: disk on the line point, into the part at most WELD; on the bed the bed holds the edge
            wd = unary_union([Point(*q).buffer(max(interface, LW) / 2 if si else LW / 2 + 0.02, 24) for q in cp])
            if ps is not None:
                wd = wd.difference(ps.buffer(-WELD, join_style=2))
            if si:
                zn = min((q for q in g["P"] if q > z + 1e-6), default=None); pn = g["P"].get(zn)
                if pn is not None:       # all of the anchor that the next layer of the part lies on
                    wd = wd.union(sec.intersection(translate(pn, sh[0], sh[1])).buffer(-0.05).buffer(0.05))
                sec, top = sec.difference(wd), wd.intersection(out_)
            else:
                sec = unary_union([sec, wd])
        whole_ = sec
        if barred is not None:
            out_in = out_in.difference(barred); top = None if top is None else top.difference(barred)
        if no:                           # between the dashes nothing touches the part, from the side or from below
            no = unary_union(no); sec = sec.difference(no)
        zl = max((q for q in g["P"] if q < z - 1e-6), default=None); pl = g["P"].get(zl); hz = g["h"][z]; left = None
        if g["stands"] and si and pl is not None:       # a foot on the part, in the interface filament: wider, whole
            ft = sec.intersection(translate(pl, sh[0], sh[1])).buffer(-0.05).buffer(0.05)
            if not ft.is_empty:
                ft = ft.buffer(max(0.0, interface / 2 - 0.42), join_style=2)
                ft = ft if ps is None else ft.difference(ps)
                sec = sec.difference(ft); top = (ft if top is None else unary_union([top, ft])).intersection(out_)
        elif g["off"]:                   # between the dashes of a foot: nothing on the part below nor against its side
            zone = [q for lo, hi, q in g["off"] if z - hz / 2 > lo - 1e-6 and z - 1.5 * hz <= hi + 1e-6]
            solid_ = [q for q in (pl, None if ps is None else translate(ps, -sh[0], -sh[1]).buffer(GAP)) if q is not None]
            if zone and solid_:
                left = sec.intersection(translate(unary_union(zone).intersection(unary_union(solid_)), sh[0], sh[1]))
                sec = sec.difference(left)
        sec = sec.intersection(out_)     # nothing past the part seen from above (user, 2026-12-06)
        spot = not first and not si and ps is not None and left is None
        if spot:
            up = next((q for q in sorted(g["P"]) if q > z + 1e-6), None); up = None if up is None else g["P"].get(up)
            by = [ps] if up is None else [ps, translate(up, sh[0], sh[1])]
            whole_ = whole_.intersection(out_); away = unary_union([q.buffer(LW / 2 + GAP, 8) for q in by] + ([] if barred is None else [barred]))
        free = out_in if ps is None else out_in.difference(ps.buffer(1.5 * LW - 0.01 if first else LW / 2 - WELD, 4))
        if spot:                         # the last of an anchor under the end of its line comes out a hair past the outline
            at_ = contacts([q + sh for q in g["lines"]], z, g["h"][z]); rising = [t if t[0, 2] <= t[-1, 2] else t[::-1] for t in map(np.asarray, g["lines"]) if len(t) > 1]
            rising = [t for t in rising if t[-1, 2] - t[0, 2] > 0.3 * np.linalg.norm(t[-1] - t[0])]
            tip = unary_union([unary_union([Point(*q).buffer(MOST + 0.05, 8) for q in at_]).difference(taken(n, lab, sh)[0]), unary_union([Point(*q).buffer(0.55, 8) for q in at_]).difference(taken(n, lab, sh)[1])]).difference(ps.buffer(LW / 2 - WELD, 4)) if len(at_) else Polygon()
            deep = [np.c_[c[:, :2], np.full(len(c), float(q[:, 2].max()) - z)] for q in map(np.asarray, g["lines"]) if len(c := contacts([q + sh], z, g["h"][z]))]
            space = unary_union([free, tip if barred is None else tip.difference(barred)])
            grow = unary_union([whole_.buffer(0.02), space.difference(taken(n, lab, sh)[1])])           # a stroke is not made longer into another object
            paths = clip(one_pass(whole_, cp, out_in, free, space=grow, tip=min(max(width - LW, 0.0), LW), one=one_line, deep=np.vstack(deep) if deep else None, below=under.get((n, lab)), spots=[contacts([q + sh], z, g["h"][z]) for q in g["lines"]], part=ps, cut=no or None, away=away,
                                  soon=[q[0, :2] + sh[:2] for q in rising if z < q[0, 2] <= z + 1.5], barred=barred, over=over_of([q + sh for q in g["lines"]], z)), space, necks=True)
        else:
            paths = clip(paths_for(sec, first, out_in, free) if first or si else lined(sec, over_of([q + sh for q in g["lines"]], z), out_in, free) if ps is None else
                         one_pass(sec, cp, out_in, free, over=over_of([q + sh for q in g["lines"]], z)), out_in if ps is None else free)
        if not first and not g["stands"]:
            if "props" not in g:
                g["props"] = props(g["A"], g["P"], unary_union([g["out"]] + [q for q, _ in g["far"]]).buffer(-LW / 2 + 0.01, join_style=2), g["lines"])
            walls_ = unary_union([LineString(q).buffer(0.6 * LW, 4) for q in paths]) if paths else Polygon()
            more = clip([q + sh[:2] for q in g["props"].get(z, ())], sec.buffer(0.01) if barred is None else sec.buffer(0.01).difference(barred))
            more = [LineString(q).difference(walls_) for q in more]
            paths += [np.array(t.coords) for q in more for t in getattr(q, "geoms", [q]) if t.length >= 0.3]      # not once more over a wall that is there
        if not first:                    # what starts on nothing is not printed: a weld ahead of its anchor, a ring inside a hollow one
            base = [q for q in (under.get((n, lab)), translate(pl, sh[0], sh[1]) if pl is not None else None) if q is not None]
            built = [LineString(q) for q in paths if len(q) > 3 and np.hypot(*(q[0] - q[-1])[:2]) < 0.02]; built = unary_union(built) if built else None
            if over.get((n, lab)) is not None:       # from dash to dash of a foot
                base.append(over[(n, lab)])
            base = unary_union(base).buffer(LW / 4 if zl is not None and zl > z1 + 1e-6 else LW / 2 + 0.01) if base else Polygon()      # the first layer keeps off the part
            paths = held(paths, base)
            if not g["stands"]:
                paths = _no_crumbs(paths, under.get((n, lab)), [translate(q, sh[0], sh[1]) if q is not None else None
                                                                for q in (g["A"].get(k) for k in sorted(g["P"]) if z < k <= z + 1.0 + 1e-6)])
        over[(n, lab)] = left
        own = contacts([q + sh for q in g["lines"]], z, g["h"][z] / 2, g["welds"])
        own = own[0] if g["welds"] else own
        own = own if barred is None or not len(own) else own[~shapely.contains_xy(barred, own[:, 0], own[:, 1])]
        if len(own):                     # how much of the weld has the anchor's plastic under it, printed
            laid_ = paths + ([] if top is None else solid_paths(top, out_in, free))
            on = shapely.contains_xy(unary_union([LineString(q).buffer(1.4 * LW, 4) for q in laid_]), own[:, 0], own[:, 1]) if laid_ else np.zeros(len(own), bool)
            if (n, lab) in bead:
                on |= shapely.contains_xy(bead[(n, lab)].buffer(0.9 * LW), own[:, 0], own[:, 1])
            for q in side.get((n, lab), ()):     # under a steep wall it holds the edge from the side, up to 1.2 mm lower
                on |= shapely.contains_xy(q[1], own[:, 0], own[:, 1]) if z - q[0] <= 1.2 + 1e-6 else False
            stats["weld"] += len(own); stats["bare"] += int((~on).sum())
            stats["bare_at"] += [(round(float(x), 2), round(float(y), 2), z) for x, y in own[~on]]
        soft_paths = held(clip(solid_paths(top, out_in, free), out_in), base) if top is not None else []
        if not first:
            paths = joined(paths, part=None if one_line else ps, off=barred, tip=min(max(width - LW, 0.0), LW), built=built)
        if dash:
            paths = ordered(paths)
        beads_ = [LineString(P).buffer(LW / 2, 4) for P in paths + soft_paths]
        under[(n, lab)] = bead[(n, lab)] = unary_union(beads_) if beads_ else None
        if beads_ == []:
            bead.pop((n, lab))
        if beads_ and ps is not None:
            side[(n, lab)] = [q for q in side.get((n, lab), ()) if z - q[0] <= 1.2] + [(z, unary_union(beads_).intersection(ps.buffer(0.12)).buffer(0.9 * LW))]
        solid = unary_union([sec] + beads_)    # a thin sliver prints wider
        if not paths and not soft_paths:
            continue
        if soft_paths:
            stats["soft"] += sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P in soft_paths)
            write(si[0], z, n, lab, si[1], soft_paths, 0.0, si[2])
        bands.append((z - g["h"][z], z, solid))
        if not paths:
            continue
        if first:
            feet.append((i, z, n, lab, st, paths, sec, ps, solid))
        elif not write(i, z, n, lab, st, paths, 0.0):
            log("no outer wall to take the flow from: anchors not written")
            return lines, dict(stats, objects=0, instances=0)
    if bw and feet:                      # the slicer's brim knows nothing of the anchors
        busy = unary_union([busy] + [f[-1] for f in feet])
    forbid = {}                          # the brim keeps out of the support blockers too, of every object on the plate
    for n, lab, sh in room if bw and feet else ():
        if items[n].get("no") is not None:
            if n not in forbid:
                forbid[n] = items[n]["no"].slices([(0.0, z1)])[0]
            if forbid[n] is not None:
                busy = unary_union([busy, translate(forbid[n], *sh[:2])] if busy is not None else [translate(forbid[n], *sh[:2])])
    clear = unary_union([translate(forbid[n], *sh[:2]) for n, _, sh in room if forbid.get(n) is not None]) if forbid else None
    for i, z, n, lab, st, paths, sec, ps, laid in feet:       # round what is laid: a bead comes out of the section by a hair, and a ring cut there leaves a slot
        bp = brim_paths(laid, busy, ps, bw, bgap, clear, [np.asarray(q)[:, :2] for q in paths]) if bw else []
        if bp:
            busy = unary_union([busy] + [LineString(P).buffer(LW / 2, 4) for P in bp])
        nb = sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P in bp)
        if not write(i, z, n, lab, st, paths + bp, nb):
            log("no outer wall to take the flow from: anchors not written")
            return lines, dict(stats, objects=0, instances=0)
    needless = []
    if any(items[n].get("instead") for n, _, _ in inst) and any(ln.startswith(d.feat) and "Support" in ln for ln in lines):
        import support_swap
        if progress:
            progress(1.0, "taking out the supports the anchors replace")
        hangs, laid = [], {}
        for n, lab, sh in room:
            mark = items[n].get("instead") if (n, lab) in gkey else None
            drawn = {id(q) for q in geo[gkey[(n, lab)]]["lines"]} if mark else ()
            zt, zm, h = own_mids(lab, items[n]["part"].bounds[1][2])
            key = (gkey.get((n, lab), n), bool(mark), tuple(zt))
            if key not in laid:
                laid[key] = support_swap.overhangs(items[n]["part"], [(z - h[z], z) for z in zt], **(
                    dict(mark, lines=[q for q in mark["lines"] if id(q) in drawn]) if mark else {}))
            hangs.append({k: tuple(translate(g, sh[0], sh[1]) for g in v) for k, v in laid[key].items()})
        needless = support_swap.needless(lines, d, hangs)
    swap, gone = cut_lines(lines, d, bands, cfg, max(bgap, CUT_GAP), needless)
    stats["cut"], stats["instead"], stats["cut_brim"] = gone["Support"] - gone["instead"], gone["instead"], gone["Brim"] + gone["Skirt"]
    out = []
    for i, ln in enumerate(lines):
        if i in blocks:
            out += blocks[i]
        out += swap.get(i, (ln,))
    log(f"anchors: {stats['objects']} object(s), {stats['instances']} instance(s), {stats['blocks']} blocks, "
        f"{stats['length'] / 1000:.2f} m (brim {bw:g} mm gap {bgap:g}, {stats['brim'] / 1000:.2f} m), "
        f"{stats['grams']:.2f} g" + (f", {100 * stats['bare'] / stats['weld']:.0f} % of the weld lines without an anchor under them" if stats["bare"] > 0.02 * stats["weld"] else "")
        + (f", supports cut by {stats['cut'] / 1000:.2f} m" if stats["cut"] else "")
        + (f", {stats['soft'] / 1000:.2f} m of the weld with the support interface filament" if stats["soft"] else "")
        + (f", supports replaced {stats['instead'] / 1000:.2f} m" if stats["instead"] else "")
        + (f", the part's brim cut by {stats['cut_brim'] / 1000:.2f} m" if stats["cut_brim"] else ""))
    return out, stats


_CUT = ("Support", "Brim", "Skirt")


def cut_lines(lines, d, bands, cfg, brim_gap=CUT_GAP, needless=()):
    """Take out of the slicer's support, brim and skirt lines what lies on the anchors: it knows nothing of them.
    bands: (bottom, top, section) of every anchor layer; brim_gap: mm between an anchor and the part's brim;
    needless: (bottom, top, region) of the support layers, what the anchors replace there.
    Returns ({line index: lines in its place}, mm taken out per kind). Supports may have layers of their own,
    so the heights are compared, not the layer numbers. The nozzle skips the hole; a hole over 2 mm with a
    retraction and a hop."""
    gone = dict.fromkeys(_CUT + ("instead",), 0.0)

    def kind_of(feat):
        return next((k for k in _CUT if feat.startswith(k)), None)
    last = max((i for i, ln in enumerate(lines) if ln.startswith(d.feat) and kind_of(ln[len(d.feat):].strip())), default=None)
    if not bands or last is None:
        return {}, gone
    from shapely.prepared import prep
    st = Machine(); feat = None; z = None; h = H; areas = {}
    swap = {}
    at = None                 # where the nozzle really is while it is behind the slicer's idea of it
    late_e = False            # absolute E: the E of the pieces left out has to be declared
    grown = {gap: [(lo, hi, s.buffer(LW / 2 + gap, 8)) for lo, hi, s in bands] for gap in {CUT_GAP, brim_gap}}
    F = f"F{cfg['travel']:g}"

    extra = {(lo, hi): g for lo, hi, g in needless}

    def area(gap, support=False):
        k = (z, h, gap, support)
        if k not in areas:
            g = [s for lo, hi, s in grown[gap] if min(hi, z) - max(lo, z - h) > 0.01]
            if support and (round(z - h, 4), round(z, 4)) in extra:
                g.append(extra[(round(z - h, 4), round(z, 4))])
            u = unary_union(g) if g else None
            areas[k] = None if u is None else (u, prep(u))
        return areas[k]

    def go(x, y, now):
        """From the real position to x, y without printing; now: the machine before this line."""
        L = float(np.hypot(x - at[0], y - at[1])); g = []
        R = cfg["retract"] if L > 2 and now["retr"] <= 1e-6 else 0.0
        if now["abs_e"]:
            g.append(f"G92 E{now['e']:.5f}")
        if R:
            g += [f"G1 E{now['e'] - R if now['abs_e'] else -R:.5f} F{F_RETRACT}", f"G1 Z{now['z'] + cfg['hop']:.3f} F{F_Z}"]
        g.append(f"G1 X{x:.3f} Y{y:.3f} {F}")
        if R:
            g += [f"G1 Z{now['z']:.3f} F{F_Z}", f"G1 E{now['e'] if now['abs_e'] else R:.5f} F{F_RETRACT}"]
        if now["f"]:
            g.append(f"G1 F{now['f']:g}")
        return g

    for i, ln in enumerate(lines):
        if ln.startswith(d.feat):
            feat = kind_of(ln[len(d.feat):].strip())
            if i > last and at is None and not late_e:
                break                       # nothing to cut from here on
        elif ln.startswith(d.z):
            z = d.zval(ln)
        elif ln.startswith(d.height):
            h = float(ln[len(d.height):].strip())
        if ln[:1] not in "GMT":
            continue
        now = st.snap()
        seg = st.feed(ln)
        a = area(brim_gap if feat == "Brim" else CUT_GAP, feat == "Support") if seg is not None and z is not None and feat else None
        if a is not None:
            x0, y0, x1, y1, de = seg
            v = dict(_ARG.findall(ln.split(";")[0]))
            P = _arc(x0, y0, x1, y1, v, ln.startswith("G2")) if ln[:2] in ("G2", "G3") else np.array([[x0, y0], [x1, y1]])
            if a[1].intersects(LineString(P)):
                now["f"] = st.f
                s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
                keep = _outside(P, s, a[0])
                left = sum(q - p for p, q in keep)
                if left < s[-1] - 1e-6:
                    gone[feat] += s[-1] - left
                    if feat == "Support" and (round(z - h, 4), round(z, 4)) in extra:
                        gone["instead"] += min(s[-1] - left, LineString(P).intersection(extra[(round(z - h, 4), round(z, 4))]).length)
                    out = []; here = at if at is not None else (x0, y0)
                    for p, q in keep:
                        b = _at(P, s, p)
                        now2 = dict(now, e=now["e"] + de * p / s[-1])
                        if np.hypot(b[0] - here[0], b[1] - here[1]) > 1e-3 or late_e:
                            at = here
                            out += go(b[0], b[1], now2); late_e = False
                        elif not out and "F" in v:
                            out.append(f"G1 F{st.f:g}")
                        t0 = p
                        for t in [t for t in s if p + 1e-6 < t < q - 1e-6] + [q]:
                            c = _at(P, s, t)
                            e = now["e"] + de * t / s[-1] if now["abs_e"] else de * (t - t0) / s[-1]
                            out.append(f"G1 X{c[0]:.3f} Y{c[1]:.3f} E{e:.5f}"); t0 = t
                        here = tuple(_at(P, s, q))
                    if not keep and "F" in v:
                        out.append(f"G1 F{st.f:g}")
                    whole = bool(keep) and keep[-1][1] >= s[-1] - 1e-6
                    at = None if whole else here
                    late_e = now["abs_e"] and not whole
                    swap[i] = out
                    continue
        if at is None and not late_e:
            continue
        c = ln.split(";")[0]; v = dict(_ARG.findall(c)) if ln[:3] in ("G0 ", "G1 ", "G2 ", "G3 ") else {}
        if at is not None and (seg is not None or ("X" in v) != ("Y" in v)):
            swap[i] = go(now["x"], now["y"], now) + [ln]; at = None; late_e = False
        else:
            if "E" in v and late_e:
                swap[i] = [f"G92 E{now['e']:.5f}", ln]; late_e = False
            if "X" in v:                    # a travel: the nozzle goes there from where it is
                at = None
    return swap, gone


def _at(P, s, t):
    return np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])


def _outside(P, s, area):
    """Stretches (from, to) along the polyline P outside the area; scraps under 0.3 mm are dropped."""
    cut = []
    for a, b, s0, s1 in zip(P[:-1], P[1:], s[:-1], s[1:]):
        if s1 - s0 < 1e-9:
            continue
        g = LineString([a, b]).intersection(area)
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "LineString" and not q.is_empty:
                t = sorted(s0 + float(np.hypot(*(np.array(c) - a))) for c in (q.coords[0], q.coords[-1]))
                cut.append(t)
    out = []; t = 0.0
    for lo, hi in sorted(cut):
        if lo - t > 1e-6:
            out.append((t, lo))
        t = max(t, hi)
    if s[-1] - t > 1e-6:
        out.append((t, s[-1]))
    return [(p, q) for p, q in out if q - p >= 0.3 or q - p >= s[-1] - 1e-6]


def _tag_at(lines, i, prefix):
    """The last `prefix` tag before line i (the slicer's current feature or width there)."""
    for k in range(i - 1, -1, -1):
        if lines[k].startswith(prefix):
            return lines[k]
    return None


def shrink_xy(cfg_value, part, *rest_meshes, seams=()):
    """Scale part, meshes and seam lines in XY by 1/filament_shrink about the part's bbox centre,
    as the slicer does (99.6% -> +0.4%: 0.35 mm at a plate edge). Returns the scaled seams."""
    k = 100.0 / float(str(cfg_value).rstrip("%")) if cfg_value else 1.0
    if abs(k - 1) < 1e-9:
        return list(seams), 1.0
    c = part.bounds.mean(axis=0); M = np.eye(4); M[0, 0] = M[1, 1] = k; M[:2, 3] = c[:2] * (1 - k)
    for m in (part, *rest_meshes):
        m.apply_transform(M)
    return [np.column_stack([c[:2] + (q[:, :2] - c[:2]) * k, q[:, 2]]) for q in seams], k


def _ref_of(part, ztops, hs):
    """ref for a part that already sits in the G-code frame: its section a quarter of the way up."""
    zs = [z for z in ztops if z < part.bounds[1][2]]
    if not zs:
        return None
    z = zs[len(zs) // 4]
    s = sections(part, [z - hs[z] / 2])[0]
    if s is None:
        return None
    x0, y0, x1, y1 = s.bounds
    return dict(z=z, center=[(x0 + x1) / 2, (y0 + y1) / 2], size=[x1 - x0, y1 - y0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("part"); ap.add_argument("anchors"); ap.add_argument("out")
    ap.add_argument("--shift", nargs=2, type=float, default=[0, 0])
    ap.add_argument("--layout", help="layout.json of anchor_trees: anchor lines (contact points)")
    a = ap.parse_args()
    sh = np.array([a.shift[0], a.shift[1], 0.0])
    import json
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    seams = [np.array(q) + sh for r in (json.load(open(a.layout)) if a.layout else []) for q in r["lines"]]
    part = trimesh.load(a.part); part.apply_translation(sh)
    anc = trimesh.load(a.anchors); anc.apply_translation(sh)
    cfg = json.loads(zipfile.ZipFile(a.src).read("Metadata/project_settings.config"))
    seams, k = shrink_xy(cfg.get("filament_shrink", ["100%"])[0], part, anc, seams=seams)
    print(f"xy scale {k:.6f} (filament_shrink)")
    zi = zipfile.ZipFile(a.src)
    gname = "Metadata/plate_1.gcode"
    lines = zi.read(gname).decode("utf-8").splitlines()
    out, _ = anchor_gcode(lines, [dict(part=part, body=anc, lines=seams, index=None)])
    g = ("\n".join(out) + "\n").encode()
    zo = zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED)
    for it in zi.infolist():
        if it.filename == gname:
            zo.writestr(it, g)
        elif it.filename == gname + ".md5":
            zo.writestr(it, hashlib.md5(g).hexdigest().upper())
        else:
            zo.writestr(it, zi.read(it.filename))
    zo.close()


if __name__ == "__main__":
    main()
