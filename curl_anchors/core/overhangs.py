#!/usr/bin/env python3
"""Overhangs per layer, the slicer's own support detection: OrcaSlicer 2.5.3
src/libslic3r/Support/SupportMaterial.cpp `detect_overhangs` (line 1448), normal auto supports,
copied one to one in shapely:

  off      = h_lower / tan(threshold + 1 deg)                 ("+1 makes the threshold inclusive")
  overhang = L_k - expand(L_{k-1}, off)                        (jtSquare)
  overhang = (expand(overhang, off) & L_k) - L_{k-1}           (back to the full overhang)
  sharp tail: an island of L_k not touching L_{k-1} (grown by fw/2), smaller than 6x6 mm,
             surviving a 0.1*fw shrink: (island - L_{k-1}) grown by 0.05*fw
  dropped when it vanishes under a 0.1*fw shrink.

Layer 0 is the bed (the slicer treats all of it as contact), not an overhang here.
`points` turns the overhangs into a point cloud with lift 1 for seam_lines (instead of the lift
of the shrink model): a seam is where the slicer itself sees an overhang.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union

DEFAULT_DEG = 55.0     # threshold for anchor seams: keeps every accepted seam and line of
                       # tests/fixtures/curl (on roundings the seam ends 1.3-4.2 mm lower)
SQUARE = dict(join_style=2, mitre_limit=2.0)        # jtSquare-like corners
TAIL_AREA = 6.0 * 6.0                               # length_thresh_well_supported^2


def _polys(g):
    """The polygons of a geometry; set operations may leave lines and points in a collection."""
    if isinstance(g, Polygon):
        return [] if g.is_empty else [g]
    return [p for q in getattr(g, "geoms", []) for p in _polys(q)]


def _op(name, a, b):
    """a.difference(b) and the like; GEOS gives up on some slices with nearly touching points: on a 0.1 um grid then."""
    try:
        return getattr(a, name)(b)
    except shapely.errors.GEOSException:
        a, b = (shapely.make_valid(shapely.set_precision(shapely.make_valid(g), 1e-4)) for g in (a, b))
        return getattr(a, name)(b)


def slices(mesh, h=0.2):
    """Layer slices of the mesh (bed at z=0) at layer mids: [(z_bottom, z_top, geometry)]."""
    zs = np.arange(h / 2, mesh.bounds[1][2], h)
    out = []
    secs = mesh.section_multiplane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=list(zs))
    for z, s in zip(zs, secs):
        g = unary_union([Polygon(p.exterior.coords, [i.coords for i in p.interiors]).buffer(0)
                         for p in (s.polygons_full if s is not None else [])])
        out.append((z - h / 2, z + h / 2, g))
    return out


def overhangs(layers, threshold=30.0, fw=0.42):
    """Per layer k >= 1: (z_bottom, overhang geometry) as the slicer finds it."""
    rad = np.radians(min(threshold + 1, 89.0))
    out = []
    for k in range(1, len(layers)):
        zb, zt, L = layers[k]
        lzb, lzt, Lo = layers[k - 1]
        if L.is_empty:
            continue
        off = (lzt - lzb) / np.tan(rad)
        d = _op("difference", L, Lo.buffer(off, **SQUARE))
        if not d.is_empty:
            d = _op("difference", _op("intersection", d.buffer(off, **SQUARE), L), Lo)
        lower = unary_union([p for p in _polys(Lo) if not p.buffer(-fw / 2).is_empty])
        tails = []
        for p in _polys(L):
            if p.buffer(-0.5 * fw).is_empty:
                continue
            if not p.buffer(0.5 * fw).intersects(lower):
                if p.area < TAIL_AREA and not p.buffer(-0.1 * fw).is_empty:
                    tails.append(_op("difference", p, lower).buffer(0.05 * fw))
        if tails:
            d = unary_union([d] + tails)
        if d.is_empty or d.buffer(-0.1 * fw).is_empty:
            continue
        out.append((zb, d))
    return out


def points(mesh, threshold=DEFAULT_DEG, h=0.2, fw=0.42, step=0.3):
    """Overhang areas as points (x, y, z_bottom of the layer) and lift 1 each, for seam_lines."""
    pts = []
    for zb, g in overhangs(slices(mesh, h), threshold, fw):
        for p in _polys(g):
            for ring in [p.exterior] + list(p.interiors):
                L = ring.length
                q = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(0, L, step)))
                pts.append(np.column_stack([q, np.full(len(q), zb)]))
            x0, y0, x1, y1 = p.bounds
            gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
            shapely.prepare(p); q = np.column_stack([gx.ravel(), gy.ravel()]); q = q[shapely.contains_xy(p, q)]
            pts.append(np.column_stack([q, np.full(len(q), zb)]))
    xyz = np.concatenate(pts) if pts else np.zeros((0, 3))
    return xyz, np.ones(len(xyz))
