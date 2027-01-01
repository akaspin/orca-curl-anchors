"""The Curl Anchors G-code core (curl_anchors/core/gcode_anchors.py) on small synthetic plates:
both dialects Orca writes, the anchor of each object printed with its own tool, the machine left
as the block found it, the brim, nothing written when there is nothing to anchor."""
import sys
from pathlib import Path

import pytest

trimesh = pytest.importorskip("trimesh")
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "curl_anchors" / "core"))
import gcode_anchors as G  # noqa: E402

H = 0.2
LAYERS = 10


def _box(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return trimesh.creation.box(extents=hi - lo, transform=trimesh.transformations.translation_matrix((lo + hi) / 2))


def _part(x0, y0, size=10.0):
    """A column with a 3 mm ledge on its +X side over the upper half: the ledge's edge curls."""
    top = H * LAYERS
    return trimesh.util.concatenate([_box([x0, y0, 0], [x0 + size, y0 + size, top]),
                                     _box([x0 + size, y0, top / 2], [x0 + size + 3, y0 + size, top])])


def _anchor(x0, y0, size=10.0):
    """The raw anchor shape: a block under the ledge, from the bed up to it."""
    return _box([x0 + size, y0 + 1, 0], [x0 + size + 3, y0 + size - 1, H * LAYERS / 2])


def _item(x0, y0, index=None, name=None, size=10.0):
    return dict(part=_part(x0, y0, size), body=_anchor(x0, y0, size), lines=[], index=index, name=name)


def make_gcode(objects, bbl=True, abs_e=False, header=True):
    """objects: [(index, name, tool, x0, y0, size)]; square outer walls, one loop per layer."""
    d = dict(layer="; CHANGE_LAYER", z="; Z_HEIGHT: ", feat="; FEATURE: ", width="; LINE_WIDTH: ") if bbl else \
        dict(layer=";LAYER_CHANGE", z=";Z:", feat=";TYPE:", width=";WIDTH:")
    g = ["; HEADER_BLOCK_START", "; HEADER_BLOCK_END", "G90", "M82" if abs_e else "M83", "T0"]
    e = 0.0
    tool = 0
    for k in range(1, LAYERS + 1):
        z = round(k * H, 3)
        g += [d["layer"], f"{d['z']}{z:g}", f"G1 Z{z + 0.4:.3f} F3000"]
        for idx, name, t, x0, y0, size in objects:
            if t != tool:
                g += [f"T{t}"]
                tool = t
            g.append(f"; printing object {name} id:{idx} copy 0")
            g += ([f"; start printing object, unique label id: {100 + idx}", "M624 AQAAAAAAAAA="] if bbl
                  else [f"EXCLUDE_OBJECT_START NAME={name.replace(' ', '_')}_id_{idx}_copy_0"])
            a, b = x0 + 0.21, x0 + size - 0.21
            c, dd = y0 + 0.21, y0 + size - 0.21
            g += [f"G1 X{a:.3f} Y{c:.3f} F30000", f"G1 Z{z:.3f}"]
            e += 0.8
            g += [f"G1 E{e if abs_e else 0.8:.5f} F1800" if abs_e else "G1 E0.8 F1800"]
            g += [d["feat"] + "Outer wall", d["width"] + "0.42", "G1 F3000"]
            for x, y in ((b, c), (b, dd), (a, dd), (a, c)):
                de = 0.033 * (size - 0.42)
                e += de
                g.append(f"G1 X{x:.3f} Y{y:.3f} E{e if abs_e else de:.5f}")
            e -= 0.8
            g.append(f"G1 E{e:.5f} F1800" if abs_e else "G1 E-0.8 F1800")
            g += [f"; stop printing object, unique label id: {100 + idx}", "M625"] if bbl else \
                [f"EXCLUDE_OBJECT_END NAME={name.replace(' ', '_')}_id_{idx}_copy_0"]
    g += ["; CONFIG_BLOCK_START", "; retraction_length = 0.8,0.8", "; z_hop = 0.4,0.4",
          "; travel_speed = 500,500", "; outer_wall_acceleration = 3000,3000",
          "; initial_layer_acceleration = 500,500", "; filament_density = 1.04,1.24",
          "; filament_diameter = 1.75,1.75", "; brim_type = outer_only", "; brim_width = 3",
          "; brim_object_gap = 0.1", "; CONFIG_BLOCK_END"] if header else []
    return g


def _blocks(lines):
    """[(index of ; ANCHOR_START, index of ; ANCHOR_END)]"""
    s = [i for i, ln in enumerate(lines) if ln == "; ANCHOR_START"]
    e = [i for i, ln in enumerate(lines) if ln == "; ANCHOR_END"]
    assert len(s) == len(e)
    return list(zip(s, e))


def _replay(lines):
    """Machine state before every ; ANCHOR_START and after every ; ANCHOR_END, and the tool there."""
    m = G.Machine()
    before, after = [], []
    for ln in lines:
        if ln == "; ANCHOR_START":
            before.append(m.snap())
        m.feed(ln)
        if ln == "; ANCHOR_END":
            after.append(m.snap())
    return before, after


@pytest.mark.parametrize("bbl", [True, False])
def test_both_dialects_and_the_block_after_the_start_marker(bbl):
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)], bbl=bbl)
    out, st = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None, brim=(0, 0))
    bl = _blocks(out)
    assert st["instances"] == 1 and len(bl) == LAYERS // 2 and st["blocks"] == len(bl)
    tag = "; FEATURE: Anchor" if bbl else ";TYPE:Anchor"
    other = ";TYPE:Anchor" if bbl else "; FEATURE: Anchor"
    assert tag in out and other not in out
    marker = "M624" if bbl else "EXCLUDE_OBJECT_START"
    for s, _ in bl:
        assert out[s - 1].startswith(marker)
    assert st["length"] > 0 and st["grams"] > 0
    # the anchors stay under the ledge: outside the column, inside the part's top-view outline
    xs = [float(ln.split("X")[1].split()[0]) for s, e in bl for ln in out[s:e]
          if ln.startswith("G1 X") and " E" in ln]
    assert min(xs) > 59.7 and max(xs) <= 63.01


@pytest.mark.parametrize("abs_e", [False, True])
def test_block_leaves_the_machine_as_it_found_it(abs_e):
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)], abs_e=abs_e)
    out, _ = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None)
    before, after = _replay(out)
    assert before
    for a, b in zip(before, after):
        for k in ("x", "y", "z", "retr", "abs_e", "tool", "f"):
            assert a[k] == pytest.approx(b[k]), k
        if abs_e:
            assert a["e"] == pytest.approx(b["e"])
    if abs_e:
        s, e = _blocks(out)[0]
        assert "M83" in out[s:e] and "M82" in out[s:e]


def test_each_anchor_prints_with_its_own_tool():
    objs = [(0, "Soft", 1, 20, 20, 10), (1, "Hard", 0, 50, 50, 10)]
    lines = make_gcode(objs)
    out, st = G.anchor_gcode(lines, [_item(50, 50, 1, "Hard")], log=lambda *_: None)
    before, _ = _replay(out)
    assert before and all(b["tool"] == 0 for b in before)
    # and not at the start of the layer, where the other object's tool is still loaded
    assert st["instances"] == 1


def test_names_and_index_pick_the_object():
    objs = [(0, "Left", 0, 20, 20, 10), (1, "Right", 0, 50, 50, 10)]
    out, st = G.anchor_gcode(make_gcode(objs), [_item(50, 50, 1, "Right")], log=lambda *_: None)
    xs = [float(ln.split("X")[1].split()[0]) for s, e in _blocks(out) for ln in out[s:e]
          if ln.startswith("G1 X") and " E" in ln]
    assert st["instances"] == 1 and min(xs) > 50
    # a stale index (the object list changed since slicing) does not move the anchors
    out2, st2 = G.anchor_gcode(make_gcode(objs), [_item(50, 50, 0, "Right")], log=lambda *_: None)
    assert st2["instances"] == 1 and out2 == out


def test_brim_width_zero_and_the_slicers_brim():
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)])
    _, with_brim = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None, brim=(5, 0.1))
    _, no_brim = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None, brim=(0, 0.1))
    _, slicer = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None)
    assert no_brim["brim"] == 0 and with_brim["brim"] > slicer["brim"] > 0      # slicer: 3 mm
    assert with_brim["length"] - with_brim["brim"] == pytest.approx(no_brim["length"])


def test_nothing_to_anchor_leaves_the_gcode_as_it_is():
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)])
    inside = dict(_item(50, 50, 0, "Part"), body=trimesh.creation.box(
        extents=[4, 4, 1], transform=trimesh.transformations.translation_matrix([55, 55, 0.5])))
    out, st = G.anchor_gcode(lines, [inside], log=lambda *_: None)
    assert out == lines and st["blocks"] == 0
    out, st = G.anchor_gcode(lines, [dict(_item(50, 50, 0, "Part"), body=None)], log=lambda *_: None)
    assert out == lines and st["blocks"] == 0


def test_second_run_does_not_double_the_anchors():
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)])
    once, _ = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None)
    twice, st = G.anchor_gcode(once, [_item(50, 50, 0, "Part")], log=lambda *_: None)
    assert twice == once and st["blocks"] == 0


def test_object_in_its_own_frame_lands_on_its_instance():
    lines = make_gcode([(0, "Part", 0, 20, 20, 10)])
    placed, _ = G.anchor_gcode(lines, [_item(20, 20, 0, "Part")], log=lambda *_: None)
    it = _item(-5, -5, 0, "Part")                 # the slice frame is centred on the object
    it["ref"] = dict(z=0.4, center=[0.0, 0.0], size=[10.0, 10.0])
    out, st = G.anchor_gcode(lines, [it], log=lambda *_: None)
    assert st["instances"] == 1 and out == placed


@pytest.mark.parametrize("bx, left_out", [(60, 1), (80, 0)])
def test_anchor_through_another_object_is_left_out(bx, left_out):
    """A part resting on another object (a pyramid in a cube's pyramidal pocket): its overhang is
    carried by that object, so no anchor goes into it. Moved away, the anchor is back."""
    objs = [(0, "Part", 0, 50, 50, 10), (1, "Block", 0, bx, 51, 3)]
    block = dict(part=_box([bx, 51, 0], [bx + 3, 54, 1.0]), body=None, lines=[], index=1, name="Block")
    out, st = G.anchor_gcode(make_gcode(objs), [_item(50, 50, 0, "Part"), block], log=lambda *_: None,
                             brim=(0, 0))
    assert st["left_out"] == left_out
    assert (len(_blocks(out)) == 0) == bool(left_out)


def test_overhang_polygons_skip_stray_lines():
    """A set operation on slices may return a collection with lines in it (seen in Orca on a plate
    of several parts with hand-placed anchors): only its polygons count."""
    import overhangs
    from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon
    sq = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    g = GeometryCollection([sq, LineString([(2, 2), (3, 3)]), MultiPolygon([sq, Polygon([(5, 5), (6, 5), (6, 6)])])])
    assert len(overhangs._polys(g)) == 3


def test_arc_walls_count_their_bulge():
    """An outer wall written as an arc (G2/G3, round ends) reaches past its end points: the
    object's outline from the G-code must too, or a round-ended part matches no slice."""
    lines = ["; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "; LAYER_HEIGHT: 0.2", "G1 Z0.2", "G1 X10 Y10 F3000",
             "; FEATURE: Outer wall", "; LINE_WIDTH: 0.42", "G3 X10 Y20 I0 J5 E1.0 F3000"]
    walls = G.scan(lines, G.Dialect(lines))[3]
    b = walls[(None, 0.2)]
    assert b[2] == pytest.approx(15.0, abs=0.05) and b[1] == pytest.approx(10.0) and b[3] == pytest.approx(20.0)


def _with_support(abs_e, body):
    """The plate of make_gcode with support lines on layer 2; body(d): the moves, relative E."""
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)], abs_e=abs_e)
    k = [i for i, ln in enumerate(lines) if ln.startswith("; stop printing object")][1]
    if abs_e:
        m = G.Machine()
        for ln in lines[:k]:
            m.feed(ln)
        e, out = m.e, []
        for ln in body:
            if " E" in ln:
                head, v = ln.split(" E")
                v, *rest = v.split(" ")
                e += float(v)
                ln = " ".join([f"{head} E{e:.5f}", *rest])
            out.append(ln)
        body = out + [f"G92 E{m.e:.5f}"]
    return lines[:k] + ["; FEATURE: Support", *body] + lines[k:]


def _support_beads(lines):
    m = G.Machine(); feat = ""; out = []
    for ln in lines:
        if ln.startswith("; FEATURE:"):
            feat = ln[10:].strip()
        v = dict(G._ARG.findall(ln.split(";")[0])) if ln[:2] in ("G2", "G3") else None
        seg = m.feed(ln)
        if seg and feat == "Support":
            P = G._arc(*seg[:4], v, ln[:2] == "G2") if v else np.array([seg[:2], seg[2:4]])
            out.append((P, seg[4]))
    return out, m


@pytest.mark.parametrize("abs_e", [False, True])
@pytest.mark.parametrize("body, whole", [
    (["G1 X55 Y48 F30000", "G1 Z0.4", "G1 E0.8 F1800", "G1 F4800", "G1 X70 Y48 E0.5", "G1 X70 Y55 E0.23",
      "G1 X50 Y55 E0.66", "G1 X50 Y65 E0.33", "G1 E-0.8 F1800"], 52.0),           # across, on, on to the next line
    (["G1 X61.5 Y48 F30000", "G1 Z0.4", "G1 E0.8 F1800", "G1 F4800", "G1 X61.5 Y55 E0.231", "G1 X61.5 Y58 E0.099",
      "G1 X75 Y58 E0.4455", "G1 X70 Y58 E-0.8"], 23.5),                               # ends on it, starts on it, wipe
    (["G1 X66 Y55 F30000", "G1 Z0.4", "G1 E0.8 F1800", "G1 F4800", "G3 X57 Y55 I-4.5 J0 E0.4665",
      "G1 E-0.8 F1800"], 14.14)])                                                      # an arc
def test_supports_are_cut_around_the_anchor(abs_e, body, whole):
    from shapely.geometry import LineString, box
    lines = _with_support(abs_e, body)
    was, m0 = _support_beads(lines)
    new, st = G.anchor_gcode(lines, [_item(50, 50, index=0, name="Part")], log=lambda *_: None)
    now, m1 = _support_beads(new)
    anchor = box(60, 51, 63, 59)
    assert now and all(LineString(P).distance(anchor) >= G.LW / 2 + 0.08 for P, _ in now)
    ln = lambda b: sum(LineString(P).length for P, _ in b)
    assert ln(was) == pytest.approx(whole, rel=0.02)
    assert st["cut"] > 1 and ln(now) == pytest.approx(ln(was) - st["cut"], abs=0.05)
    for P, e in now:                                                                    # the same flow as before
        assert e / LineString(P).length == pytest.approx(0.033, rel=0.03)
    assert (m1.x, m1.y, m1.z, m1.f) == (m0.x, m0.y, m0.z, m0.f) and m1.e == pytest.approx(m0.e, abs=1e-4)


def test_supports_away_from_the_anchor_stay_as_they_are():
    body = ["G1 X70 Y48 F30000", "G1 Z0.4", "G1 E0.8 F1800", "G1 X70 Y60 E0.4", "G1 E-0.8 F1800"]
    lines = _with_support(False, body)
    new, st = G.anchor_gcode(lines, [_item(50, 50, index=0, name="Part")], log=lambda *_: None)
    assert st["cut"] == 0
    s, e = zip(*_blocks(new))
    drop = {i for a, b in zip(s, e) for i in range(a, b + 1)}
    assert [ln for i, ln in enumerate(new) if i not in drop] == lines


def _beads(lines, d, feat):
    """First-layer beads of one line type: [(polyline, E)] and the machine at the end."""
    m = G.Machine(); now = ""; z = None; out = []
    for ln in lines:
        if ln.startswith(d.feat):
            now = ln[len(d.feat):].strip()
        elif ln.startswith(d.z):
            z = d.zval(ln)
        seg = m.feed(ln)
        if seg and now == feat and z == H:
            out.append((np.array([seg[:2], seg[2:4]]), seg[4]))
    return out, m


@pytest.mark.parametrize("feat", ["Brim", "Skirt"])
@pytest.mark.parametrize("bbl, abs_e", [(True, False), (True, True), (False, False)])
def test_the_parts_brim_leaves_room_for_the_anchor(bbl, abs_e, feat):
    """The slicer lays the part's brim where the anchor stands: the anchor was printed on top of it, twice the plastic."""
    from shapely.geometry import LineString, box
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)], bbl=bbl, abs_e=abs_e)
    d = G.Dialect(lines)
    k = next(i for i, ln in enumerate(lines) if ln.startswith("; printing object"))
    e, body = 0.0, [d.tag(feat), d.wtag(0.42)]
    for r in range(8):                                      # rings around the part, across the anchor at x 60..63
        o = 0.31 + 0.42 * r; q = [(50 - o, 50 - o), (60 + o, 50 - o), (60 + o, 60 + o), (50 - o, 60 + o), (50 - o, 50 - o)]
        body += [f"G1 X{q[0][0]:.3f} Y{q[0][1]:.3f} F30000", "G1 Z0.2", "G1 F3000"]
        for a, b in zip(q, q[1:]):
            de = 0.033 * float(np.hypot(b[0] - a[0], b[1] - a[1])); e += de
            body.append(f"G1 X{b[0]:.3f} Y{b[1]:.3f} E{e if abs_e else de:.5f}")
    lines = lines[:k] + body + (["G92 E0"] if abs_e else []) + lines[k:]
    was, m0 = _beads(lines, d, feat)
    new, st = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None, brim=(5, 0.1))
    now, m1 = _beads(new, d, feat)
    foot = box(60 + G.LW, 51, 63, 59)                       # a line's width off the part
    assert min(LineString(P).distance(foot) for P, _ in was) == 0
    assert min(LineString(P).distance(foot) for P, _ in now) >= G.LW / 2 + 0.08
    L = lambda b: sum(LineString(P).length for P, _ in b)
    assert st["cut_brim"] > 20 and st["cut"] == 0            # no word about supports: there are none
    assert L(now) == pytest.approx(L(was) - st["cut_brim"], abs=0.05)
    for P, de in now:
        assert de / LineString(P).length == pytest.approx(0.033, rel=0.03)
    assert (m1.x, m1.y, m1.z, m1.f) == (m0.x, m0.y, m0.z, m0.f) and m1.e == pytest.approx(m0.e, abs=1e-4)


def test_an_anchors_brim_leaves_room_for_the_next_object():
    """Its anchor is printed later: the brim of the first one used to lie under it."""
    from shapely.geometry import LineString, box
    lines = make_gcode([(0, "A", 0, 50, 50, 10), (1, "B", 0, 50, 61, 10)])
    new, _ = G.anchor_gcode(lines, [_item(50, 50, 0, "A"), _item(50, 61, 1, "B")], log=lambda *_: None, brim=(5, 0.1))
    own, foot = box(60, 51, 63, 59), box(60.3, 62, 63, 70)
    beads, _ = _beads(new, G.Dialect(new), "Anchor")
    first = [P for P, _ in beads if LineString(P).distance(own) > 0 and P[:, 1].max() < 62]
    assert first and min(LineString(P).distance(foot) for P in first) >= G.LW / 2 - 0.06      # touches at most


def test_no_slot_between_an_anchor_and_its_brim():
    """The first ring was cut away where a bead of the anchor came out of its section by a hair (user, 2027-01-01, on a screenshot)."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    foot = Point(0, 0).buffer(3, 32); laid = unary_union([foot] + [LineString([(2.9 * np.cos(t), 2.9 * np.sin(t)), (2.9 * np.cos(t + .4), 2.9 * np.sin(t + .4))]).buffer(G.LW / 2, 4) for t in np.arange(0, 6.2, 1)])
    rings = G.brim_paths(laid, laid, None, 2, 0)
    around = laid.buffer(1.5).difference(unary_union([laid] + [LineString(q).buffer(G.LW / 2) for q in rings]))
    assert around.buffer(-0.05).area < 0.05


def test_a_narrow_slot_in_the_foot_gets_a_line():
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union
    foot = unary_union([box(0, 0, 12, 2), box(0, 2.32, 12, 4.32)]); near = lambda q, g: LineString(q).distance(g)
    slot = box(-1, 2.0, 13, 2.32); inside = lambda out: [q for q in out if LineString(q).within(slot)]
    assert sum(LineString(q).length for q in inside(G.brim_paths(foot, foot, None, 2, 0))) > 8
    assert not inside(G.brim_paths(foot, foot, None, 2, 0.3))                               # a gap asked for stays
    lines = [np.array([(0.1, y), (11.9, y)]) for y in (0.21, 0.63, 1.05, 1.47, 2.21, 2.63)]      # the beads leave a slot inside the footprint
    whole = box(-0.11, 0, 12.11, 2.84); got = G.brim_paths(whole, whole, None, 2, 0, None, lines)
    assert sum(LineString(q).length for q in got if LineString(q).within(box(0, 1.68, 12, 2.0))) > 8
    keep = box(5, 1, 7, 3)
    assert all(near(q, keep) >= G.LW / 2 - 0.01 for q in inside(G.brim_paths(foot, foot, None, 2, 0, keep)))


def test_the_brim_keeps_out_of_a_support_blocker():
    import trimesh
    import zones
    from shapely.geometry import LineString, box
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)])
    m = trimesh.creation.box((4, 4, 4)); m.apply_translation([66, 55, 1])                   # beside the foot, on the bed
    run = lambda no: G.anchor_gcode(lines, [dict(_item(50, 50, 0, "Part"), no=no)], log=lambda *_: None, brim=(5, 0.1))
    near = lambda out: min(LineString(P).distance(box(64.05, 53.05, 67.95, 56.95)) for P, _ in _beads(out, G.Dialect(out), "Anchor")[0])
    free, a = run(None); kept, b = run(zones.Zone([m]))
    assert near(free) == 0 and near(kept) > 0.1 and 0 < b["brim"] < a["brim"]


def test_a_fuzzy_skin_does_not_hide_the_part():
    """It moves the walls at random by its thickness on every side: over 0.3 mm in all, and no anchor was written."""
    lines = make_gcode([(0, "Part", 0, 49.8, 49.8, 10.4)])
    item = dict(_item(50, 50, 0, "Part"), ref=dict(z=0.4, center=(55.0, 55.0), size=(10.0, 10.0)))
    run = lambda ls: G.anchor_gcode(ls, [item], log=lambda *_: None, brim=(0, 0))[1]["blocks"]
    assert run(lines) == 0 and run(lines + ["; fuzzy_skin = none", "; fuzzy_skin_thickness = 0.2"]) == 0
    assert run(lines + ["; fuzzy_skin = all", "; fuzzy_skin_thickness = 0.2"]) > 0


def test_support_layers_in_between_get_no_anchor():
    """Independent support layer height: the layer 0.3 holds only a support of the same object."""
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)])
    k = [i for i, ln in enumerate(lines) if ln == "; CHANGE_LAYER"][1]
    extra = ["; CHANGE_LAYER", "; Z_HEIGHT: 0.3", "; LAYER_HEIGHT: 0.3", "G1 Z0.7 F3000", "; printing object Part id:0 copy 0",
             "; start printing object, unique label id: 100", "M624 AQAAAAAAAAA=", "; FEATURE: Support",
             "G1 X50 Y55 F30000", "G1 Z0.3", "G1 E0.8 F1800", "G1 X75 Y55 E0.8", "G1 E-0.8 F1800",
             "; stop printing object, unique label id: 100", "M625"]
    plain, a = G.anchor_gcode(lines, [_item(50, 50, index=0, name="Part")], log=lambda *_: None)
    new, b = G.anchor_gcode(lines[:k] + extra + lines[k:], [_item(50, 50, index=0, name="Part")], log=lambda *_: None)
    assert a["blocks"] == b["blocks"] and a["length"] == pytest.approx(b["length"])
    assert b["cut"] == pytest.approx(3 + 2 * (G.LW / 2 + G.CUT_GAP), abs=0.02)      # its height reaches into two layers


def test_the_z_offset_moves_the_anchor_with_the_part():
    """The layer marks do not count it: at z_offset 0.05 the anchors were pressed 0.05 mm into the layer below."""
    lines = make_gcode([(0, "Part", 0, 50, 50, 10)])
    z = lambda ls: sorted({float(ln.split("Z")[1].split()[0]) for s, e in _blocks(ls) for ln in ls[s:e] if ln.startswith("G1 Z")})
    a, _ = G.anchor_gcode(lines, [_item(50, 50, 0, "Part")], log=lambda *_: None, brim=(0, 0))
    b, _ = G.anchor_gcode(lines + ["; z_offset = 0.05"], [_item(50, 50, 0, "Part")], log=lambda *_: None, brim=(0, 0))
    assert z(b)[0] == pytest.approx(z(a)[0] + .05)


def test_a_curtain_that_thins_out_stays_whole():
    """A thick place, a neck of 0.3 mm, a thick place: the neck is printed too, clear of the part."""
    from shapely.geometry import box, LineString
    from shapely.ops import unary_union
    part, seen = box(0, 0, 40, 10), box(0, 0, 40, 10.65)
    sec = unary_union([box(2, 10.35, 38, 10.65), box(2, 9.0, 8, 10.65), box(30, 9.0, 38, 10.65)])
    region = seen.buffer(-G.LW / 2 + 0.01, join_style=2); free = region.difference(part.buffer(G.LW / 2 - G.WELD))
    paths = G.clip(G.paths_for(sec, False, region, free), region)
    laid = unary_union([LineString(p).buffer(G.LW / 2) for p in paths])
    neck = box(8, 10, 30, 10.65)                                        # the room between the part and its outline
    assert laid.geom_type == "Polygon", "one piece"
    assert laid.intersection(neck).area > 0.6 * neck.area
    assert max(p[:, 1].max() for p in paths) <= 10.65 - G.LW / 2 + 0.02


def test_only_the_stretch_over_something_is_printed():
    from shapely.geometry import box, LineString
    line = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert G.held([line], box(-1, -1, 11, 1))[0] is line
    kept = G.held([line], box(-1, -1, 4, 1))
    assert len(kept) == 1 and LineString(kept[0]).length == pytest.approx(4)
    assert G.held([line], box(20, 20, 21, 21)) == []


def _slope(angle, length=30.0):
    a = np.radians(angle)
    return np.array([[0.0, 0.0, 2.0], [0.0, length * np.cos(a), 2.0 + length * np.sin(a)]])


def _welds(line, thick=4.0, h=0.2, **k):
    L = np.linalg.norm(line[-1] - line[0]); s = np.linspace(0, L, int(L / 0.02) + 2)
    return G.dashes(s, np.ceil((line[0][2] + s / L * (line[-1][2] - line[0][2])) / h - 0.5 - 1e-6).astype(int), np.full(len(s), thick), **k)


def _gaps(w):
    return np.array([b[0] - a[1] for a, b in zip(w[:-1], w[1:])])


@pytest.mark.parametrize("angle", [0, 3, 8, 15, 30, 45, 70, 90])
def test_a_gap_leaves_out_whole_layers_and_no_more_than_3_mm(angle):
    line = _slope(angle); w = _welds(line); h = 0.2
    assert w[0][0] == 0 and w[-1][1] == pytest.approx(30)
    assert len(w) > 3 and _gaps(w).max() <= 3.05 and _gaps(w).min() >= 0.15
    if angle >= 8:                                      # one or two layers left out at a time
        assert _gaps(w).max() <= 2.2 * h / np.sin(np.radians(angle))
    u = (line[-1] - line[0]) / 30; t = np.arange(0.05, 30, 0.1); off = np.zeros(len(t), bool); pts = line[0] + t[:, None] * u
    for z in np.round(np.arange(1, 180) * h, 4):
        cp, no = G.contacts([line], z, h, [w])
        own = (pts[:, 2] > z - h / 2 - 1e-6) & (pts[:, 2] <= z + h / 2 + 1e-6)
        hit = own & np.array([any(g.covers(G.Point(*q[:2])) for g in no) for q in pts])
        if own.any() and angle >= 8:                    # a layer is welded or left out as a whole
            assert min(hit.sum(), own.sum() - hit.sum()) <= 1
        off |= hit
    assert off.mean() == pytest.approx(_gaps(w).sum() / 30, abs=0.12)


def test_gaps_follow_the_pull_of_the_shrinkage():
    share = lambda **k: _gaps(_welds(_slope(0), **k)).sum() / 30
    g = _gaps(_welds(_slope(0)))
    assert g[0] < g[len(g) // 2]                            # short at the end, where it pulls hardest
    assert share(thick=8.0) < share(thick=4.0) < share(thick=1.0) + 1e-9
    assert share(shrink=0.3) >= share(shrink=0.7) > share(shrink=1.4)
    assert share(pitch=10.0) < share(pitch=3.0)


@pytest.mark.parametrize("thick", [1.0, 2.0, 4.0, 8.0])
def test_no_weld_carries_more_than_it_holds(thick):
    w = _welds(_slope(0), thick=thick); L = 30.0
    for k in range(1, len(w) - 1):
        a, b = w[k]; lo, hi = (w[k - 1][1] + a) / 2, (b + w[k + 1][0]) / 2
        x = np.linspace(lo, hi, 50)
        assert G.pull(np.minimum(x, L - x), thick).mean() * (hi - lo) / (b - a) <= G.HOLDS * 1.15


@pytest.mark.parametrize("angle", [0, 15, 45, 70])
@pytest.mark.parametrize("thick, edge", [(1.0, False), (4.0, False), (4.0, True), (8.0, True)])
def test_an_even_row_that_never_turns_into_a_whole_weld(angle, thick, edge):
    """User, 2026-12-30: under a thick part the dashes ran together into one. The model: 3 welded, 1 left out takes less
    at its worst place than a whole line, and the edge lifts the same."""
    w = _welds(_slope(angle), thick=thick, edge=edge); g = _gaps(w); L = 30.0
    assert 0.4 < 1 - g.sum() / L < 0.85 and len(w) >= 5
    assert w[0][1] == pytest.approx(L - w[-1][0], abs=1.6)                              # both ends alike, to two layers
    long = np.array([b - a for a, b in w[1:-1]]); half = len(long) // 2
    assert np.abs(long[:half] - long[::-1][:half]).max() <= 1.0                          # and the row between them


@pytest.mark.parametrize("angle", [0, 15, 45])
@pytest.mark.parametrize("thick", [1.0, 4.0])
def test_the_row_thins_out_to_the_root_and_closes_up_to_the_free_end(angle, thick):
    """User, 2026-12-30: thin where the pull is small, dense where it is large."""
    L = 30.0; share = lambda w, a, b: sum(max(0, min(q, b) - max(p, a)) for p, q in w) / (b - a)
    w = _welds(_slope(angle), thick=thick, held=(True, False)); back = _welds(_slope(angle), thick=thick, held=(False, True))
    thirds = [share(w, a, a + 10) for a in (0, 10, 20)]
    assert w[-1][1] == pytest.approx(L) and w[-1][1] - w[-1][0] >= 1.9 and w[0][1] - w[0][0] < 2.3      # nothing extra at the root
    if thick == 1.0:                                    # hardly any pull: as thin as it gets, all along
        assert max(share(w, 0, 27), share(back, 3, 30)) < 0.5
        return
    assert thirds[0] <= thirds[1] + 0.06 and thirds[1] <= thirds[2] + 0.02 and thirds[2] > thirds[0] + 0.1
    assert share(back, 0, 10) > share(back, 20, 30) + 0.1


def test_the_factors_on_the_dashes():
    line = _slope(0)
    assert _welds(line, gap=0) == [(0.0, 30.0)]
    assert _gaps(_welds(line, gap=0.5)).sum() < _gaps(_welds(line)).sum() <= _gaps(_welds(line, gap=2)).sum()
    assert len(_welds(line, length=2)) < len(_welds(line))
    assert _gaps(_welds(line, gap=9)).max() <= 3.05


def test_edges_are_welded_closer_or_whole():
    g = make_gcode([(0, "a", 0, 20, 20, 10)]); it = _shelf_item(); mid = {np.asarray(q).tobytes() for q in it["lines"]}
    run = lambda **k: G.anchor_gcode(g, [dict(it, **k.pop("item", {}))], log=lambda *_: None, brim=(0, 0), **k)[1]["length"]
    whole, dashed = run(), run(dash=(1.0, 1.0), item={"mid": mid})
    assert dashed != pytest.approx(whole)
    assert run(dash=(1.0, 1.0), dash_edges=False, item={"mid": set()}) == pytest.approx(whole)
    assert run(dash=(1.0, 1.0), dash_edges=False, item={"mid": mid}) == pytest.approx(dashed)
    assert run(dash=(1.0, 1.0), dash_mids=False, item={"mid": mid}) == pytest.approx(whole)
    assert run(dash=(1.0, 1.0), dash_mids=False, item={"mid": set()}) == pytest.approx(run(dash=(1.0, 1.0), item={"mid": set()}))
    assert run(dash=(2.0, 0.5), dash_mids=False, item={"mid": set()}) < whole - 1 == pytest.approx(run(dash=(2.0, 0.5), dash_mids=False, item={"mid": mid}) - 1)
    share = lambda **k: _gaps(_welds(_slope(45), **k)).sum()
    assert 0 < share(edge=True) < share()


def test_a_short_line_is_welded_all_along():
    assert len(_welds(_slope(0, 4.0))) == 1 and len(_welds(_slope(45, 3.0))) == 1


def test_between_dashes_the_nozzle_does_not_retract():
    st = dict(x=0.0, y=0.0, z=1.0, f=3000, abs_e=False, e=0.0, retr=0.8, tool=0, accel=None)
    row = [np.array([[0, y], [0, y + 1.0]]) for y in (6.0, 0.0, 3.0)] + [np.array([[0, 30.0], [0, 31.0]])]
    ps = G.ordered(row)
    assert [p[:, 1].tolist() for p in ps] in ([[0, 1], [3, 4], [6, 7], [30, 31]], [[31, 30], [7, 6], [4, 3], [1, 0]])
    g = G.block(1.0, ps, 0.03, False, st, dict(retract=0.8, hop=0.4, travel=30000, near=3.0), ["; FEATURE: Anchor"], [])
    assert sum(ln.startswith("G1 E-") for ln in g) == 2


def _with_interface(g, layers, value=2, tool=1, ratio="0.95,1.0"):
    """The slicer's support interface of the object on these layers, printed with its own filament after the rest."""
    out = []; k = 0
    for ln in g:
        if (ln == "; CHANGE_LAYER" or ln == "; CONFIG_BLOCK_START") and k in layers:
            z = round(k * H, 3)
            out += [f"T{tool}", "; printing object a id:0 copy 0", "; start printing object, unique label id: 100", "M624 AQAAAAAAAAA=",
                    "; FEATURE: Support interface", "; LINE_WIDTH: 0.42", f"G1 X40 Y40 Z{z} F30000", "G1 X44 Y40 E0.13 F3000",
                    "; stop printing object, unique label id: 100", "M625", "T0"]
        k += ln == "; CHANGE_LAYER"
        out.append(ln)
        if ln == "; CONFIG_BLOCK_START":
            out += [f"; support_interface_filament = {value}", f"; filament_flow_ratio = {ratio}"]
    return out


def _tools_of_the_anchor(lines):
    """{layer: {tool: mm of anchor}} and E per mm by tool."""
    st = G.Machine(); z = 0.0; on = False; got = {}; e = {}
    for ln in lines:
        if ln.startswith("; Z_HEIGHT:"):
            z = float(ln[11:])
        on = (on or ln == "; ANCHOR_START") and ln != "; ANCHOR_END"
        x0, y0 = st.x, st.y
        s = st.feed(ln)
        if s and on:
            L = float(np.hypot(s[2] - s[0], s[3] - s[1]))
            got.setdefault(z, {}); got[z][st.tool] = got[z].get(st.tool, 0.0) + L
            e.setdefault(st.tool, []).append(s[4] / L)
    return got, {k: float(np.median(v)) for k, v in e.items()}


def _shelf_item():
    it = _item(20, 20, 0, "a")
    it["lines"] = [np.array([[32.5, 21.5, 1.0], [32.5, 28.5, 1.0]])]
    return it


def test_the_weld_is_printed_with_the_interface_filament_where_the_slicer_has_it():
    g = _with_interface(make_gcode([(0, "a", 0, 20, 20, 10)]), {4, 5})
    out, st = G.anchor_gcode(g, [_shelf_item()], log=lambda *_: None, brim=(0, 0), interface=1.0)
    got, e = _tools_of_the_anchor(out)
    assert {z for z, t in got.items() if 1 in t} == {0.8, 1.0}
    assert all(set(t) == {0} for z, t in got.items() if z < 0.75)
    assert st["soft"] > 7
    assert e[1] / e[0] == pytest.approx(1.0 / 0.95, rel=0.02)
    assert sum(ln.startswith("T") for ln in out) == sum(ln.startswith("T") for ln in g)


@pytest.mark.parametrize("case", ["off", "no interface filament", "the part's own", "not loaded"])
def test_without_the_interface_filament_the_weld_is_the_parts(case):
    g = make_gcode([(0, "a", 0, 20, 20, 10)])
    if case != "not loaded":
        g = _with_interface(g, {4, 5}, value={"no interface filament": 0, "the part's own": 1}.get(case, 2), tool=0 if case == "the part's own" else 1)
    out, st = G.anchor_gcode(g, [_shelf_item()], log=lambda *_: None, brim=(0, 0), interface=0.0 if case == "off" else 1.0)
    got, _ = _tools_of_the_anchor(out)
    assert got and all(set(t) == {0} for t in got.values()) and st["soft"] == 0


def test_the_interface_weld_has_no_dashes():
    g = _with_interface(make_gcode([(0, "a", 0, 20, 20, 10)]), {4, 5})
    run = lambda **k: G.anchor_gcode(g, [_shelf_item()], log=lambda *_: None, brim=(0, 0), interface=1.0, **k)[1]
    assert run(dash=(1.0, 1.0))["soft"] == pytest.approx(run()["soft"])


@pytest.mark.parametrize("w", [0.84, 1.0, 1.2, 1.7])
def test_the_interface_weld_is_filled(w):
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union
    p = box(0, 0, w, 20)
    q = G.solid_paths(p)
    beads = unary_union([LineString(x).buffer(G.LW / 2 + 0.02, 4) for x in q])
    assert p.intersection(beads).area > 0.86 * p.area
    laid = sum(np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in q) * G.LW
    assert laid < 1.2 * p.area
