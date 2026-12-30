"""Which of the slicer's supports the anchors make needless: those under the overhangs the user marked for anchors
(support enforcers, support painting), near an anchor. It is decided on the finished G-code, from the top layer down:
a support stays if it still carries an overhang that was not marked, or a support that stays; so what rests on a
common trunk is never left in the air."""
import collections

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

import gcode_anchors as G

WINDOW = 0.45          # mm between the top of a support and the overhang it carries
SLIVER = 0.25          # mm: a narrower step from layer to layer needs no support (0.7 of a thin layer)
JOIN = 1.5             # mm: a strip up to twice this wide between the reaches of two anchors belongs to them
FRINGE = 2.5           # mm a support of the straight kind reaches past its overhang


def _all(gs):
    gs = [g for g in gs if g is not None and not g.is_empty]
    return unary_union(gs) if gs else Polygon()


def overhangs(part, layers, lines=(), zone=None, reach=10.0):
    """{layer: (marked, free)}: what hangs over the layer below. layers: [(bottom, top)]; marked is what lies in the zone
    within `reach` of a marked anchor line."""
    secs = G.sections(part, [(lo + hi) / 2 for lo, hi in layers])
    span = [(LineString(np.asarray(q)[:, :2]) if len(q) > 1 else None, np.asarray(q)) for q in lines]
    zones = zone.slices(layers) if zone is not None and span else [None] * len(layers)
    out = {}
    for k in range(1, len(layers)):
        a, b = secs[k], secs[k - 1]
        if a is None:
            continue
        over = a if b is None else a.difference(b)
        lo, hi = layers[k]
        thin = min(SLIVER, 0.7 * (hi - lo)) / 2
        over = over.buffer(-thin).buffer(thin)
        if over.is_empty:
            continue
        near = [g.buffer(reach) for g, q in span if g is not None and q[:, 2].min() - reach <= hi and q[:, 2].max() + reach >= lo]
        yes = over.intersection(_all(near).buffer(JOIN).buffer(-JOIN)).intersection(zones[k]) if near and zones[k] is not None else Polygon()
        out[layers[k]] = (yes, over.difference(yes.buffer(1e-3)) if not yes.is_empty else over)
    return out


def _supports(lines, d, close):
    """[(bottom, top, polygon)] of the support layers, holes and gaps of the infill closed."""
    m = G.Machine(); feat = False; z = None; h = G.H; w = G.LW
    got = collections.defaultdict(list)
    for ln in lines:
        if ln.startswith(d.feat):
            feat = ln[len(d.feat):].strip().startswith("Support")
        elif ln.startswith(d.z):
            z = d.zval(ln)
        elif ln.startswith(d.height):
            h = float(ln[len(d.height):].strip())
        elif ln.startswith(d.width):
            w = float(ln[len(d.width):].strip()) or w
        if ln[:1] in "GMT":
            seg = m.feed(ln)
            if seg is not None and feat and z is not None:
                x0, y0, x1, y1 = seg[:4]                    # the tubes of a tree are arcs
                pts = G._arc(x0, y0, x1, y1, dict(G._ARG.findall(ln.split(";")[0])), ln.startswith("G2")) if ln[:2] in ("G2", "G3") else [(x0, y0), (x1, y1)]
                got[(round(z - h, 4), round(z, 4))].append(LineString(pts).buffer(w / 2, 2))
    out = []
    for (lo, hi), beads in got.items():
        u = unary_union(beads).buffer(close, 4).buffer(-close, 4)
        out.append((lo, hi, unary_union([Polygon(p.exterior) for p in G.polys(u)])))
    return sorted(out, key=lambda s: (-s[1], -s[0]))


def needless(lines, d, hangs):
    """[(bottom, top, region)] of the supports to leave out. hangs: overhangs() of every object of the plate, in its place."""
    if not any(not yes.is_empty for h in hangs for yes, _ in h.values()):
        return []
    val = lambda key: (G._cfg_list(lines, key) or [None])[0]
    tree = any(ln.startswith("; support_type = tree") for ln in lines)
    close = float(val("support_base_pattern_spacing") or 2.5) / 2 + 0.3
    kept, gone, out = [], [], []                 # (bottom, top, polygon) of the layers above
    near = lambda col, hi: _all([p for lo2, hi2, p in col if hi2 > hi + 1e-3 and lo2 <= hi + WINDOW])
    rows = sorted(((lo, yes, no) for h in hangs for (lo, _), (yes, no) in h.items()), key=lambda r: r[0])
    los = [r[0] for r in rows]
    for lo, hi, poly in _supports(lines, d, close):
        a, b = np.searchsorted(los, hi - 0.05), np.searchsorted(los, hi + WINDOW, "right")
        yes, no = _all([r[1] for r in rows[a:b]]), _all([r[2] for r in rows[a:b]])
        above, off = near(kept, hi), near(gone, hi)
        stay, leave = [], []
        for isl in G.polys(poly):
            mark = _all([yes, off])
            if not any(isl.intersection(g).area > 0.05 for g in (above, no)):
                # it carries nothing: a twig or a crumb of what goes, or the support of something else further off
                (leave if not mark.is_empty and isl.distance(mark) < FRINGE else stay).append(isl); continue
            if tree or isl.intersection(mark).area < 0.05:       # the tube of a tree goes whole or not at all
                stay.append(isl); continue
            part = isl.intersection(_all([above, no.buffer(FRINGE)]))      # straight: it must not widen on the way down
            stay.append(part); leave.append(isl.difference(part))
        kept = [k for k in kept if k[0] <= hi + WINDOW] + [(lo, hi, _all(stay))]
        gone = [k for k in gone if k[0] <= hi + WINDOW] + [(lo, hi, _all(leave))]
        if not gone[-1][2].is_empty:
            out.append((lo, hi, gone[-1][2].buffer(0.05)))
    return out
