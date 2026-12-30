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
import sys, re, io, zipfile, hashlib, argparse, warnings, collections
warnings.filterwarnings("ignore")
import numpy as np
import trimesh
from shapely.geometry import Polygon, MultiPolygon, LineString, Point
from shapely.ops import unary_union

LW = 0.42; H = 0.2; WELD = 0.15; RETRACT = 0.4; HOP = 0.4
CUT_GAP = 0.1       # mm between the anchor and a support line that was cut
BLOCK_VOL = 1.0     # mm3 of an anchor inside another object that leaves the anchor out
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


def held(paths, base):
    """The stretches of the paths that lie on `base` (what is printed below); hops shorter than a line are bridged."""
    out = []
    for P in paths:
        L = LineString(P)
        on = L.intersection(base)
        if on.length >= L.length - LW:
            out.append(P)
            continue
        for q in ([on] if isinstance(on, LineString) else getattr(on, "geoms", [])):
            if isinstance(q, LineString) and q.length >= 0.3:
                out.append(np.array(q.coords))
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


def _arc(x, y, nx, ny, v, cw):
    cx, cy = x + float(v.get("I", 0)), y + float(v.get("J", 0))
    a0, a1 = np.arctan2(y - cy, x - cx), np.arctan2(ny - cy, nx - cx)
    d = (a0 - a1) % (2 * np.pi) if cw else (a1 - a0) % (2 * np.pi)
    r = np.hypot(x - cx, y - cy); n = max(2, int(r * d / 0.3) + 1)
    t = a0 - np.linspace(0, d, n) if cw else a0 + np.linspace(0, d, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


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
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L > 2:
            epm.setdefault(label, ([], []))[0 if z <= z1 + 1e-6 else 1].append(de / L)
        t = tools.setdefault(label, {}); t[st.tool] = t.get(st.tool, 0.0) + L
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
    for P in paths:
        g += [f"G1 Z{zt:.3f} F{F_Z}", f"G1 X{P[0, 0]:.3f} Y{P[0, 1]:.3f} F{cfg['travel']:g}", f"G1 Z{z:.3f} F{F_Z}",
              f"G1 E{R:.5f} F{F_RETRACT}", *tags, f"G1 F{f}"]
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.hypot(*(b - a)))
            if L > 1e-4:
                g.append(f"G1 X{b[0]:.3f} Y{b[1]:.3f} E{L * epm:.5f}")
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


def anchor_gcode(lines, items, log=print, brim=None, progress=None, cancelled=None):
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
    stand in for the slicer's supports there (support_swap.py).

    Returns (new lines, stats dict)."""
    global LW
    from anchor_trees import outline
    from shapely.affinity import translate
    stats = dict(objects=0, instances=0, anchors=0, left_out=0, blocks=0, length=0.0, brim=0.0, filament=0.0,
                 grams=0.0, cut=0.0, cut_brim=0.0, instead=0.0)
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
        if out:
            blocked[(n, lab)] = out
    if blocked:
        log(f"{sum(map(len, blocked.values()))} anchor(s) left out: they would go through another object")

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
        geo[key] = dict(A=A, P=P, out=out, lines=lns, h=h)
    inst = [(n, lab, sh) for n, lab, sh in inst if geo[(n, lab) if (n, lab) in blocked else (n, None)] is not None]
    stats["instances"] = len(inst)
    stats["anchors"] = sum(len(geo[(n, lab) if (n, lab) in blocked else (n, None)]["lines"]) for n, lab, _ in inst)
    stats["left_out"] = sum(map(len, blocked.values()))
    if not inst:
        log("every anchor would go through another object: none written")
        return lines, stats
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
    seen_z = set(); under = {}                  # per instance: its anchors on the layer below
    feet = []                                   # first layer: every anchor stands before any brim is laid

    def write(i, z, n, lab, st, paths, nb):
        lm = epm.get(lab) or epm.get(None) or next(iter(epm.values()), None)
        if lm is None or lm[0] is None:
            return False
        first = z <= z1 + 1e-6
        e = lm[0] if first else lm[1]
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
        out_ = translate(g["out"], sh[0], sh[1])
        out_in = out_.buffer(-LW / 2 + 0.01, join_style=2)
        first = z <= z1 + 1e-6
        if ps is not None:
            sec = sec.difference(ps)
        cp = contacts([q + sh for q in g["lines"]], z, g["h"][z])
        if len(cp):                      # weld: disk on the line point, into the part at most WELD
            wd = unary_union([Point(*q).buffer(LW / 2 + WELD, 24) for q in cp])
            if ps is not None:
                wd = wd.difference(ps.buffer(-WELD, join_style=2))
            sec = unary_union([sec, wd])
        sec = sec.intersection(out_)     # nothing past the part seen from above (user, 2026-12-06)
        free = out_in if ps is None else out_in.difference(ps.buffer(LW / 2 - WELD, 4))
        paths = clip(paths_for(sec, first, out_in, free), out_in)
        if not first:                    # what starts on nothing is not printed: a weld ahead of its anchor, a
            zl = max((q for q in g["P"] if q < z - 1e-6), default=None)      # ring inside a hollow one
            pl = g["P"].get(zl)
            base = [q for q in (under.get((n, lab)), translate(pl, sh[0], sh[1]) if pl is not None else None) if q is not None]
            base = unary_union(base).buffer(LW / 2) if base else Polygon()
            paths = held(paths, base)
        beads_ = [LineString(P).buffer(LW / 2, 4) for P in paths]
        under[(n, lab)] = unary_union(beads_) if beads_ else None
        solid = unary_union([sec] + beads_)    # a thin sliver prints wider
        if not paths:
            continue
        bands.append((z - g["h"][z], z, solid))
        if first:
            feet.append((i, z, n, lab, st, paths, sec, ps, solid))
        elif not write(i, z, n, lab, st, paths, 0.0):
            log("no outer wall to take the flow from: anchors not written")
            return lines, dict(stats, objects=0, instances=0)
    if bw and feet:                      # the slicer's brim knows nothing of the anchors
        busy = unary_union([busy] + [f[-1] for f in feet])
    for i, z, n, lab, st, paths, sec, ps, _ in feet:
        bp = brim_paths(sec, busy, ps, bw, bgap) if bw else []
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
    swap, gone = cut_lines(lines, d, bands, cfg, bgap, needless)
    stats["cut"], stats["instead"], stats["cut_brim"] = gone["Support"] - gone["instead"], gone["instead"], gone["Brim"] + gone["Skirt"]
    out = []
    for i, ln in enumerate(lines):
        if i in blocks:
            out += blocks[i]
        out += swap.get(i, (ln,))
    log(f"anchors: {stats['objects']} object(s), {stats['instances']} instance(s), {stats['blocks']} blocks, "
        f"{stats['length'] / 1000:.2f} m (brim {bw:g} mm gap {bgap:g}, {stats['brim'] / 1000:.2f} m), "
        f"{stats['grams']:.2f} g" + (f", supports cut by {stats['cut'] / 1000:.2f} m" if stats["cut"] else "")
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
