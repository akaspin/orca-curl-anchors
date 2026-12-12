#!/usr/bin/env python3
"""Anchors written straight into the sliced g-code (the part is sliced alone, anchors are not a
mesh part of the model).

Per layer: anchor section = section of the anchor shape (anchor_trees: drops along the line, raw)
minus the part slice, plus a disk lw/2+weld on the points where the anchor line crosses this layer
(the loop tip runs into the part corner = weld), clipped by the part outline seen from above
(the anchor never sticks out past the part). Toolpath: one loop at lw/2 inside
the section; a section narrower than two lines becomes one stroke along its long axis; the first
layer is filled with concentric loops (adhesion). The block goes at the start of every layer,
right after the slicer's layer change (nozzle retracted there), with its own lift, travel,
unretract, extrusion, retract. Feature tag `; FEATURE: Anchor`.

  gcode_anchors.py <base.gcode.3mf> <part.stl> <anchors.stl> <out.gcode.3mf> --shift x y
"""
import sys, re, io, zipfile, hashlib, argparse, warnings
warnings.filterwarnings("ignore")
import numpy as np
import trimesh
from shapely.geometry import Polygon, MultiPolygon, LineString, Point
from shapely.ops import unary_union

LW = 0.42; H = 0.2; WELD = 0.15; RETRACT = 0.4; HOP = 0.4
F_PRINT = 2400; F_FIRST = 1800; F_TRAVEL = 30000; F_Z = 3000; F_RETRACT = 1800


def sections(mesh, zs):
    out = []
    secs = mesh.section_multiplane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=list(zs))
    for s in secs:
        if s is None:
            out.append(None); continue
        polys = [Polygon(p.exterior.coords, [h.coords for h in p.interiors]) for p in s.polygons_full]
        g = unary_union(polys).buffer(0) if polys else None
        out.append(g if g is not None and not g.is_empty else None)
    return out


def polys(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]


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


def paths_for(sec, first, region=None):
    """Toolpaths (list of Nx2 polylines) for one anchor section; region: where bead centres may go."""
    out = []
    for p in polys(sec):
        if p.area < 0.02:
            continue
        p = p.simplify(0.02)
        inner = p.buffer(-LW / 2, join_style=2)
        if inner.is_empty or inner.length < 1.0:         # too small for a loop: one stroke
            q = p.intersection(region) if region is not None else p    # sliver on the outline edge:
            q = [g for g in polys(q) if g.area > 1e-3]                 # strokes inside the allowed band,
            st = [t for g in q for t in _strokes(g)]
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
    return out



def clip(paths, region):
    """Keep only the parts of the polylines whose bead centre lies inside region."""
    out = []
    for P in paths:
        g = LineString(P).intersection(region)
        for q in ([g] if isinstance(g, LineString) else getattr(g, "geoms", [])):
            if isinstance(q, LineString) and q.length >= 0.3:
                out.append(np.array(q.coords))
    return out

def contacts(lines, z, h=H):
    """Points of the anchor lines that this layer (top z) prints against: the line crossing the
    layer band, or a line lying in it (horizontal edge: its layer just under it)."""
    out = []
    for Q in lines:
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        t = np.linspace(0, L[-1], max(2, int(L[-1] / 0.1) + 2))
        P_ = np.column_stack([np.interp(t, L, Q[:, k]) for k in range(3)])
        sel = (P_[:, 2] > z - h - 1e-6) & (P_[:, 2] <= z + h + 1e-6)
        out += [q[:2] for q in P_[sel]]
    return np.array(out)


def e_per_mm(lines):
    """E per mm of the slicer's outer wall (flow ratio included) for layer 1 and the rest."""
    z = 0.0; feat = ""; x = y = 0.0; r1, rn = [], []
    z1 = min((float(l.split(":")[1]) for l in lines if l.startswith("; Z_HEIGHT:")), default=H)
    for ln in lines:
        if ln.startswith("; Z_HEIGHT:"):
            z = float(ln.split(":")[1])
        elif ln.startswith("; FEATURE:"):
            feat = ln[10:].strip()
        elif ln.startswith("G1"):
            mx = re.search(r"X([-\d.]+)", ln); my = re.search(r"Y([-\d.]+)", ln); me = re.search(r"E([-\d.]+)", ln)
            nx = float(mx.group(1)) if mx else x; ny = float(my.group(1)) if my else y
            if feat == "Outer wall" and me and float(me.group(1)) > 0:
                L = np.hypot(nx - x, ny - y)
                if L > 2:
                    (r1 if z <= z1 + 1e-6 else rn).append(float(me.group(1)) / L)
            x, y = nx, ny
    return float(np.median(r1 or rn)), float(np.median(rn or r1))


def block(z, paths, epm, first, back=()):
    f = F_FIRST if first else F_PRINT
    g = ["; ANCHOR_START"]
    for P in paths:
        g += [f"G1 Z{z + HOP:.3f} F{F_Z}", f"G1 X{P[0, 0]:.3f} Y{P[0, 1]:.3f} F{F_TRAVEL}", f"G1 Z{z:.3f} F{F_Z}",
              f"G1 E{RETRACT} F{F_RETRACT}", "; FEATURE: Anchor", f"; LINE_WIDTH: {LW}", f"G1 F{f}"]
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.hypot(*(b - a)))
            if L > 1e-4:
                g.append(f"G1 X{b[0]:.3f} Y{b[1]:.3f} E{L * epm:.5f}")
        g += [f"G1 E-{RETRACT} F{F_RETRACT}"]
    g += [f"G1 Z{z + HOP:.3f} F{F_Z}", *back, "; ANCHOR_END"]   # slicer does not repeat the tag on a new layer
    return g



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


def first_layer_beads(lines, z1):
    """Everything the slicer extrudes on layer 1 (part, its brim, skirt, other objects) as bead
    polygons: the anchor brim goes only where the bed is still free."""
    z = None; x = y = 0.0; segs = []
    for ln in lines:
        if ln.startswith("; Z_HEIGHT:"):
            z = float(ln.split(":")[1])
            if z > z1 + 1e-6:
                break
            continue
        if z is None or not (ln.startswith("G1") or ln.startswith("G2") or ln.startswith("G3")):
            continue
        v = dict(re.findall(r"([XYEIJ])([-\d.]+)", ln.split(";")[0]))
        nx, ny = float(v.get("X", x)), float(v.get("Y", y))
        if float(v.get("E", 0)) > 0 and (nx, ny) != (x, y):
            if ln[1] in "23" and ("I" in v or "J" in v):
                cx, cy = x + float(v.get("I", 0)), y + float(v.get("J", 0))
                a0, a1 = np.arctan2(y - cy, x - cx), np.arctan2(ny - cy, nx - cx)
                cw = ln[1] == "2"
                d = (a0 - a1) % (2 * np.pi) if cw else (a1 - a0) % (2 * np.pi)
                r = np.hypot(x - cx, y - cy); n = max(2, int(r * d / 0.3) + 1)
                t = a0 - np.linspace(0, d, n) if cw else a0 + np.linspace(0, d, n)
                segs.append(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]))
            else:
                segs.append(np.array([[x, y], [nx, ny]]))
        x, y = nx, ny
    if not segs:
        return Polygon()
    return unary_union([LineString(q).buffer(LW / 2, 4) for q in segs])


def brim_paths(F, busy, part, w, gap):
    """Rings around the anchor footprint F (layer 1) from gap out to w, as the slicer's brim:
    gap from the anchor and from the part's first layer, bead centres where the bed is free;
    a ring may touch other beads of the slicer (its own brim: they fuse)."""
    if F.is_empty or w <= 0:
        return []
    free = F.buffer(gap + w, 8).difference(F.buffer(gap + LW / 2 - 0.01, 8))
    if part is not None and not part.is_empty:
        free = free.difference(part.buffer(gap + LW / 2 - 0.01, 8))
    if busy is not None and not busy.is_empty:
        free = free.difference(busy.buffer(LW / 2 - 0.05, 4))
    out = []
    for k in range(1, int(round(w / LW)) + 1):
        for q in polys(F.buffer(gap + LW * (k - 0.5), 8)):
            for c in [q.exterior] + list(q.interiors):
                out.append(np.array(c.coords))
    return clip(out, free)


def insert_anchors(lines, part, anc, seams, log=print, brim=None):
    """Write the anchors into the G-code lines (list of str, no newlines) of a sliced plate.
    part, anc: trimesh of the part and of the raw anchor shape, seams: anchor lines (Nx3); all in
    the G-code frame, as printed (shrink compensation included). brim: (width, gap) of the anchor
    brim, width 0 = none; None = the slicer's brim_width / brim_object_gap. Returns the new lines."""
    global OUT, OUT_IN
    from anchor_trees import outline
    OUT = outline(part)
    OUT_IN = OUT.buffer(-LW / 2 + 0.01, join_style=2)
    e1, en = e_per_mm(lines)
    ztops = sorted({float(l.split(":")[1]) for l in lines if l.startswith("; Z_HEIGHT:")})
    if not ztops:
        log("no '; Z_HEIGHT:' layer marks: anchors not written")
        return lines
    hs = dict(zip(ztops, np.diff([0.0] + ztops)))           # layer height = step from the layer below
    z1 = ztops[0]
    bw, bgap = brim_setting(lines) if brim is None else (max(0.0, float(brim[0])), max(0.0, float(brim[1])))
    busy = first_layer_beads(lines, z1) if bw else None
    n_brim = 0.0
    zt = [z for z in ztops if z - hs[z] < anc.bounds[1][2]]
    mids = [z - hs[z] / 2 for z in zt]
    A = dict(zip(zt, sections(anc, mids))); Pp = dict(zip(zt, sections(part, mids)))
    out, cur, stage, n_layers, total = [], None, 0, 0, 0.0
    tag = lwt = ""
    wipe = False
    for ln in lines:
        if ln.startswith("; FEATURE:"):
            tag = ln
        elif ln.startswith("; LINE_WIDTH:"):
            lwt = ln
        if ln.startswith("; WIPE_START"):
            wipe = True
        elif ln.startswith("; WIPE_END"):
            wipe = False
        if ln.startswith("; CHANGE_LAYER"):
            stage = 1
        elif stage == 1 and ln.startswith("; Z_HEIGHT:"):
            cur = float(ln.split(":")[1]); stage = 2
        elif stage == 2 and (ln.startswith("; start printing object") or ln.startswith("M624")
                             or (not wipe and re.match(r"^(G17|G[0-3] .*[XYZ])", ln))):
            # Orca writes the layer mark before the wipe of the layer below: skip it, and stay
            # outside the object's skip block (M624/M625)
            stage = 0
            sec = A.get(cur)
            if sec is not None:
                first = cur <= z1 + 1e-6
                ps = Pp.get(cur)
                if ps is not None:
                    sec = sec.difference(ps)
                cp = contacts(seams, cur, hs[cur])
                if len(cp):                      # weld: disk on the line point, into the part at most WELD
                    wd = unary_union([Point(*q).buffer(LW / 2 + WELD, 24) for q in cp])
                    if ps is not None:
                        wd = wd.difference(ps.buffer(-WELD, join_style=2))
                    sec = unary_union([sec, wd])
                sec = sec.intersection(OUT)      # nothing past the part seen from above (user, 2026-12-06)
                paths = clip(paths_for(sec, first, OUT_IN), OUT_IN)
                if first and paths and bw:       # the slicer's brim knows nothing of the anchors
                    bp = brim_paths(sec, busy, ps, bw, bgap)
                    n_brim = sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P in bp)
                    paths += bp
                if paths:
                    out += block(cur, paths, e1 if first else en, first, [t for t in (tag, lwt) if t])
                    n_layers += 1
                    total += sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P in paths)
        out.append(ln)
    log(f"anchor layers {n_layers}, anchor extrusion {total / 1000:.2f} m (brim {bw:g} mm gap {bgap:g}, {n_brim / 1000:.2f} m), "
        f"E/mm first {e1:.5f} rest {en:.5f}")
    return out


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
    out = insert_anchors(zi.read(gname).decode("utf-8").splitlines(), part, anc, seams)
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
