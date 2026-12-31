"""Where the user asked for anchors or forbade them, by Orca's own support tools: enforcer and
blocker parts and support painting.

Orca tells a plugin that a part is painted, not where. The paint is read from a 3MF copy of the
project: each painted triangle carries `paint_supports`, a string of hex digits (last digit first)
that says how the triangle is split and what each piece is (TriangleSelector::serialize,
perform_split).
"""
import re
import zipfile

import numpy as np

ENFORCE, BLOCK = 1, 2
NEAR = 0.6             # mm: a line this close to a painted facet is on it (the brush is a millimetre and more)
SHARE = 0.5            # of a line's length inside a zone: the line belongs to it


def leaves(code, tri):
    """[(state, 3x3 corners)] of the painted pieces of one triangle."""
    it = (int(c, 16) for c in reversed(code))
    out = []

    def walk(t):
        n = next(it)
        split, up = n & 3, n >> 2
        if not split:
            if up == 3:                              # 3 and above: colours, not supports
                if next(it) == 15:
                    next(it)
            elif up:
                out.append((up, np.asarray(t)))
            return
        s = 0 if split == 3 else up
        a, b, c = t[s % 3], t[(s + 1) % 3], t[(s + 2) % 3]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        kids = {1: [(a, b, bc), (bc, c, a)],
                2: [(a, ab, ca), (ab, b, ca), (b, c, ca)],
                3: [(a, ab, ca), (ab, b, bc), (bc, c, ca), (ab, bc, ca)]}[split]
        for k in reversed(kids):                     # written last child first
            walk(k)
    try:
        walk([np.asarray(p, float) for p in tri])
    except StopIteration:                            # a string cut short: what was read stays
        pass
    return out


_OBJ = re.compile(r'<object id="(\d+)".*?</object>', re.S)
_COMP = re.compile(r"<component\s[^>]*>")
_V = re.compile(r"<vertex\s([^>]*)>")
_T = re.compile(r"<triangle\s([^>]*)>")
_ATTR = re.compile(r'([\w:]+)="([^"]*)"')


def _mesh_paint(xml):
    """{state: Nx3x3} of one mesh object of the file, in its own coordinates."""
    if "paint_supports=" not in xml:
        return {}
    V = np.array([[float(a[k]) for k in "xyz"] for a in (dict(_ATTR.findall(m)) for m in _V.findall(xml))])
    out = {}
    for m in _T.finditer(xml):
        if "paint_supports=" not in m.group(1):
            continue
        a = dict(_ATTR.findall(m.group(1)))
        for state, t in leaves(a["paint_supports"], V[[int(a["v1"]), int(a["v2"]), int(a["v3"])]]):
            out.setdefault(state, []).append(t)
    return {s: np.array(t) for s, t in out.items()}


def read_paint(path):
    """A project copy -> [[{state: Nx3x3} per part] per object], in the order of Orca's object list:
    the exporter numbers the objects one by one in that order (bbs_3mf.cpp, _add_model_file_to_archive)."""
    files, out = {}, []
    with zipfile.ZipFile(path) as z:
        def objects(name):
            if name not in files:
                files[name] = {int(m.group(1)): m.group(0) for m in _OBJ.finditer(z.read(name).decode("utf-8", "replace"))}
            return files[name]
        main = "3D/3dmodel.model"
        paint = {}
        for _, xml in sorted(objects(main).items()):
            comps = _COMP.findall(xml)
            if not comps:                            # a mesh kept in the main file: some object's part
                continue
            parts = []
            for c in comps:
                a = dict(_ATTR.findall(c))
                key = (a.get("p:path", main).lstrip("/"), int(a["objectid"]))
                if key not in paint:
                    paint[key] = _mesh_paint(objects(key[0])[key[1]])
                parts.append(paint[key])
            out.append(parts)
    return out


class Zone:
    """Closed bodies (enforcer or blocker parts) and painted facets, in the frame of the lines."""

    def __init__(self, bodies=(), facets=None):
        self.bodies = list(bodies)
        self.facets = None if facets is None or not len(facets) else np.asarray(facets, float)
        self._near = None

    def __bool__(self):
        return bool(self.bodies) or self.facets is not None

    def key(self):
        import hashlib
        h = hashlib.sha1()
        for b in self.bodies:
            h.update(np.round(b.vertices, 3).tobytes())
        if self.facets is not None:
            h.update(np.round(self.facets, 3).tobytes())
        return h.hexdigest() if self else ""

    def slices(self, layers):
        """The zone seen from above on every layer [(bottom, top)]: a polygon or None."""
        import gcode_anchors as G
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        per = [G.sections(b, [(lo + hi) / 2 for lo, hi in layers]) for b in self.bodies]
        out = []
        for k, (lo, hi) in enumerate(layers):
            g = [s[k] for s in per if s[k] is not None]
            if self.facets is not None:
                z = self.facets[:, :, 2]
                f = self.facets[(z.min(1) <= hi + 0.1) & (z.max(1) >= lo - (hi - lo) - 0.1)]
                g += [Polygon(t[:, :2]).buffer(NEAR) for t in f]
            out.append(unary_union(g) if g else None)
        return out

    def has(self, line):
        """Is the line (Nx3) in the zone: at least half of its length?"""
        from anchor_trees import _resample
        q = np.asarray(line, float)
        if len(q) > 1 and np.linalg.norm(np.diff(q, axis=0), axis=1).sum() > 1e-6:
            q = np.asarray(_resample(q, 0.3), float)
        return bool(self.hits(q).mean() >= SHARE)

    def solid(self):
        """The closed bodies as one manifold; None if there are none."""
        import manifold3d as m3
        from anchor_trees import _solid
        if not self.bodies:
            return None
        return m3.Manifold.batch_boolean([_solid(b) for b in self.bodies], m3.OpType.Add)

    def hits(self, q):
        """Which of the points (Nx3) are in the zone."""
        import tri_tree
        q = np.asarray(q, float); hit = np.zeros(len(q), bool)
        for b in self.bodies:
            lo, hi = b.bounds
            m = ((q >= lo - 1e-6) & (q <= hi + 1e-6)).all(1) & ~hit
            if m.any():
                tri_tree.of(b); hit[np.flatnonzero(m)[b.ray.contains_points(q[m])]] = True
        if self.facets is not None and not hit.all():
            import trimesh
            lo, hi = self.facets.min(1) - NEAR, self.facets.max(1) + NEAR
            for i in np.flatnonzero(~hit):
                c = self.facets[((q[i] >= lo) & (q[i] <= hi)).all(1)]
                if len(c):
                    p = trimesh.triangles.closest_point(c, np.tile(q[i], (len(c), 1)))
                    hit[i] = np.linalg.norm(p - q[i], axis=1).min() <= NEAR
        return hit
