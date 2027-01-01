"""Anchors that stand on the part itself (anchor_trees.stand) and rims of flat undersides (keels.rims)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

T = pytest.importorskip("trimesh")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curl_anchors" / "core"))
import anchor_trees as A  # noqa: E402
import gcode_anchors as G  # noqa: E402
import keels as K  # noqa: E402
from trimesh.creation import box, cylinder  # noqa: E402


def at(e, c):
    return box(e).apply_translation(c)


def join(*m):
    p = T.boolean.union(list(m), engine="manifold"); return T.Trimesh(p.vertices, p.faces)


def shelf(*below):
    return join(at([4, 40, 40], [-2, 0, 20]), at([20, 40, 3], [10, 0, 31.5]), *below)


EDGE = [[20, -20, 30], [20, 20, 30]]       # the front edge of the shelf


def test_stands_on_the_shelf_below_and_is_thin_at_both_ends():
    m = shelf(at([24, 40, 3], [12, 0, 11.5]))
    (b, ln), = A.stand(m, EDGE)
    assert b.is_volume and np.allclose(np.asarray(ln)[[0, -1]], EDGE)
    assert 12.5 < b.bounds[0][2] < 13 and b.bounds[1][2] == pytest.approx(30 + A.P["tip_r"], abs=.01)
    wide = [G.sections(b, [z])[0].intersection(G.Polygon([(0, -1), (40, -1), (40, 1), (0, 1)])).area / 2 for z in (13.1, 21.5, 29.9)]
    assert wide[0] == pytest.approx(0.9, abs=.1) and wide[1] > 4 and wide[2] < 1
    # it touches the part only at the ends
    P = b.vertices[(b.vertices[:, 2] > 14) & (b.vertices[:, 2] < 29)]
    assert T.proximity.signed_distance(m, P).max() < -0.1


def test_the_bed_first_the_part_where_it_is_in_the_way():
    m = shelf(at([30, 20, 3], [13, 10, 1.5]))          # half of the edge is over a slab
    _, lines, i = A.build_object(m, log=lambda *_: None)
    low = [round(float(b.bounds[0][2]), 1) for b in i["bodies"] if b is not None]
    assert len(lines) == len(i["bodies"]) and 0.0 in low and 3.0 in low and i["stood"] == low.count(3.0)
    _, _, i = A.build_object(m, dict(A.P, on_part=False), log=lambda *_: None)
    assert i["stood"] == 0 and {round(float(b.bounds[0][2]), 1) for b in i["bodies"] if b is not None} == {0.0}


def test_an_edge_wholly_over_the_part_is_not_led_around_it():
    """A lower shelf of the same width: the rays at the ends of the edge graze its sides."""
    for dy in (0.0, -0.02):
        m = shelf(at([24, 40 + dy, 3], [12, 0, 11.5]))
        _, lines, i = A.build_object(m, log=lambda *_: None)
        assert i["stood"] >= 3 and len(lines) == len(i["bodies"]) >= 6
        lost = []
        assert A.anchor(m, EDGE, cut=False, missing=lost)[0] is None and len(lost) == 1


def test_a_slope_down_to_the_bed_keeps_its_anchor():
    """The part's own overhanging face is not something below it."""
    m = join(T.convex.convex_hull(np.array([[x, y, z] for x in (0, 10) for y, z in ((0, 0), (0, 12), (8.9, 0), (10.4, 1.5), (10.4, 12))], float)))
    q = [[10, 8.9, 0], [10, 10.4, 1.5]]
    assert np.isnan(A.covered(m, np.linspace(*map(np.array, q), 6))[0]).all()
    assert A.anchor(m, q, cut=False, missing=[])[0] is not None


def test_a_step_below_splits_it_and_a_steep_slope_takes_none():
    m = shelf(at([24, 40, 3], [12, 0, 11.5]), at([24, 20, 4], [12, 10, 15]))
    got = A.stand(m, EDGE)
    assert sorted(round(float(b.bounds[0][2])) for b, _ in got) == [13, 17]
    wedge = T.convex.convex_hull(np.array([[0, y, z] for y in (-20, 20) for z in (0, 28)] + [[24, y, 0] for y in (-20, 20)], float))
    assert A.stand(shelf(wedge), EDGE) == []


def test_holes_and_windows_take_none():
    hole = T.boolean.difference([at([30, 6, 30], [0, 0, 15]), cylinder(4, 20).apply_transform(
        T.transformations.rotation_matrix(np.pi / 2, [1, 0, 0], [0, 0, 15]))], engine="manifold")
    window = T.boolean.difference([at([40, 6, 30], [0, 0, 15]), at([20, 10, 12], [0, 0, 15])], engine="manifold")
    assert A.boxed(window, [[-10, 3, 21], [10, 3, 21]]) and not A.boxed(shelf(at([24, 40, 3], [12, 0, 11.5])), EDGE)
    for m in (hole, window):
        assert A.build_object(T.Trimesh(m.vertices, m.faces), log=lambda *_: None)[2]["stood"] == 0


def test_the_free_edge_of_a_shelf_across_from_a_post_gets_one():
    """Walls on both sides, but nothing carries the edge: it curls. With a roof from wall to wall it does not."""
    floor = at([60, 40, 3], [28, 0, 1.5]); post = at([4, 40, 40], [36, 0, 20]); q = np.array(EDGE)
    assert not A.boxed(shelf(floor, post), q)
    assert A.boxed(shelf(floor, post, at([36, 40, 3], [18, 0, 31.5])), q)            # a ceiling
    assert A.boxed(shelf(floor, at([4, 40, 40], [24, 0, 20])), q)                     # a 2 mm slot


@pytest.fixture
def standing(monkeypatch):
    """A shelf 5 mm over a floor of the same part, the anchor of its front edge on that floor, and the sliced plate."""
    import test_curl_anchors as C
    monkeypatch.setattr(C, "LAYERS", 40)
    m = join(at([4, 14, 8], [2, 7, 4]), at([14, 14, 1], [7, 7, 0.5]), at([14, 14, 2], [7, 7, 7]))
    feet = {}; (b, ln), = A.stand(m, [[14.0, 0, 6], [14.0, 14, 6]], feet=feet)
    it = dict(part=m, body=b, lines=[np.asarray(ln)], bodies=[b], feet=feet, index=0, name="a", ref=dict(z=0.6, center=[7, 7], size=[14, 14]))
    return C, C.make_gcode([(0, "a", 0, 0, 0, 14)]), it


def _on(lines, z):
    """mm of anchor on the layer z."""
    s = 0.0; now = 0.0; on = False; st = G.Machine()
    for ln in lines:
        now = float(ln[11:]) if ln.startswith("; Z_HEIGHT:") else now
        on = (on or ln == "; ANCHOR_START") and ln != "; ANCHOR_END"
        q = st.feed(ln); s += np.hypot(q[2] - q[0], q[3] - q[1]) if q and on and abs(now - z) < 1e-6 else 0.0
    return s


def test_a_foot_on_the_part_comes_in_dashes(standing):
    C, g, it = standing; feet = it["feet"]; F, = feet.values()
    assert np.allclose(F[:, 2], 1.0) and np.allclose(F[:, 3], 1.0)
    tops = np.round(np.arange(1, 41) * 0.2, 4); P = dict(zip(tops, G.sections(it["part"], tops - 0.1)))
    off = lambda **k: G.welds_of(it["lines"], tops, P, 5.0, 0.7, feet=feet, **k)[1]
    gap = [q.area / (2 * G.APART) for *_, q in off()]
    assert max(gap) <= G.GAP_MAX + 0.05 and 0.1 < sum(gap) / 14 < 0.6
    assert off(gap=0) == [] and off(mid=set(), edges=False)          # in dashes on the part even where the edge above is whole
    run = lambda **k: G.anchor_gcode(g, [it], log=lambda *_: None, brim=(5, 0.1), **k)
    whole, a = run(); dash, b = run(dash=(1.0, 1.0)); foot_whole, _ = run(dash=(1.0, 1.0), dash_feet=False)
    assert a["brim"] == b["brim"] == 0 and _on(whole, 0.2) == 0                         # no brim: it is not on the bed
    assert 0.3 * _on(whole, 1.2) < _on(dash, 1.2) < 0.85 * _on(whole, 1.2)
    assert _on(foot_whole, 1.2) == pytest.approx(_on(whole, 1.2)) and _on(dash, 1.4) > 0.95 * _on(whole, 1.4)


def test_a_foot_in_the_interface_filament_is_whole(standing):
    C, g, it = standing
    run = lambda k: G.anchor_gcode(C._with_interface(g, k), [it], log=lambda *_: None, brim=(0, 0), dash=(1.0, 1.0), interface=1.2)[0]
    with_, without = C._tools_of_the_anchor(run([6]))[0], C._tools_of_the_anchor(run([20]))[0]
    whole = _on(G.anchor_gcode(g, [it], log=lambda *_: None, brim=(0, 0))[0], 1.2)
    assert set(with_[1.2]) == {1} and with_[1.2][1] > 2 * 13 * 0.9                      # all along, two lines or more
    assert set(without[1.2]) == {0} and without[1.2][0] < 0.85 * whole


@pytest.fixture(scope="module")
def row():
    """A level shelf 26 mm out, 8 mm over the bed, with its ties, 5 mm apart or closer."""
    m = join(at([24, 4, 8], [0, -2, 4]), at([24, 30, 2], [0, 11, 9]))
    b, lines, info = A.build_object(m, dict(A.P), log=lambda *_: None)
    return m, b, lines, info


def test_ties_in_a_row_each_stand_on_the_bed_on_their_own(row):
    """User, 2026-12-30: "did you look at their bases". Run together, wide feet were one hollow box and the ties began in the
    air: 13.5 of 26 mm of each was printed."""
    m, b, lines, info = row
    mid = [B for q, B in zip(lines, info["bodies"]) if q.tobytes() in info["mid"]]
    assert len(mid) >= 4
    for z in (0.3, 4.0, 7.0):
        s = [G.sections(B, [z])[0] for B in mid]
        assert G.unary_union(s).area == pytest.approx(sum(q.area for q in s), rel=1e-6)
        assert min(p.distance(q) for i, p in enumerate(s) for q in s[:i]) > 0.8


def test_a_tie_is_printed_under_all_of_its_line(row, monkeypatch):
    import test_curl_anchors as C
    m, b, lines, info = row; monkeypatch.setattr(C, "LAYERS", 50)
    it = dict(part=m, body=b, lines=lines, bodies=info["bodies"], past=info["past"], mid=info["mid"], index=0, name="a", ref=dict(z=0.6, center=[0, 8], size=[24, 24]))
    g = C.make_gcode([(0, "a", 0, -12, -4, 24)])
    for dash in (None, (1.0, 1.0)):
        got = G.anchor_gcode(g, [it], log=lambda *_: None, brim=(0, 0), dash=dash)[1]
        assert got["weld"] > 100 and got["bare"] <= 0.02 * got["weld"]


def test_a_dodecahedron_on_its_face_is_held_and_nothing_hangs(monkeypatch):
    """The heads of the insole table (user, 2026-12-30: ribbons, holes and pieces in the air). Its lower walls lean out by
    27 deg, so a line fits only beside the edge."""
    g = (1 + 5 ** 0.5) / 2
    V = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)] +
                 [q for a in (-1, 1) for b in (-1, 1) for q in ([0, a / g, b * g], [a / g, b * g, 0], [a * g, 0, b / g])]) * 9
    m = T.convex.convex_hull(V); n = np.array([0, 1, g]) / np.hypot(1, g)
    m.apply_transform(T.geometry.align_vectors(n, [0, 0, -1])); m.apply_translation([0, 0, -m.bounds[0][2]])
    assert _held(m, monkeypatch, 5) <= 0.05


def test_a_prism_that_widens_upwards_gets_no_dabs_on_the_part_alone(monkeypatch):
    """Its top falls between two layers: the last three layers of a weld must not lie on the part with no anchor under them."""
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False); c = np.c_[np.cos(a), np.sin(a)]
    m = T.convex.convex_hull(np.vstack([np.c_[c * 8.2, np.zeros(8)], np.c_[c * 18.72 + [-2.44, -0.4], np.full(8, 10.84)]]))
    assert _held(m, monkeypatch, 8) <= 0.02


def _held(m, monkeypatch, least):
    """Build the anchors, write them, and look that every line lies on the anchor or the part below. Returns the bare share."""
    import test_curl_anchors as C
    b, lines, info = A.build_object(m, dict(A.P), log=lambda *_: None)
    assert len(lines) >= least and all(x is not None for x in info["bodies"])
    monkeypatch.setattr(C, "LAYERS", int(m.bounds[1][2] / 0.2) + 2)
    it = dict(part=m, body=b, lines=lines, bodies=info["bodies"], past=info["past"], mid=info["mid"], index=0, name="a", ref=dict(z=0.6, center=[0, 0], size=[20, 20]))
    out, got = G.anchor_gcode(C.make_gcode([(0, "a", 0, -10, -10, 20)]), [it], log=lambda *_: None, brim=(0, 0))
    assert got["weld"] > 100
    st = G.Machine(); now = 0.0; on = False; laid = {}
    for ln in out:
        now = float(ln[11:]) if ln.startswith("; Z_HEIGHT:") else now
        on = (on or ln == "; ANCHOR_START") and ln != "; ANCHOR_END"
        q = st.feed(ln)
        if q and on and np.hypot(q[2] - q[0], q[3] - q[1]) > 0.01:
            laid.setdefault(round(now, 3), []).append(G.LineString([q[:2], q[2:4]]))
    zs = sorted(laid); part = dict(zip(zs, G.sections(m, np.array(zs) - 0.1)))
    for lo, hi in zip(zs[:-1], zs[1:]):
        below = G.unary_union([q.buffer(0.3) for q in laid[lo]])
        assert max(q.difference(below.union((part[lo] or G.Polygon()).buffer(0.3))).length for q in laid[hi]) < 1.0
        assert all(q.intersects(below) for q in G.polys(G.unary_union([q.buffer(0.21) for q in laid[hi]])))      # no dabs on the part alone
    return got["bare"] / got["weld"]


def test_a_weld_line_inside_anchors_grown_together_has_a_wall_under_it():
    """Two anchors run together into one wide foot: the line in the middle of it is held from the bed up, not by the rim."""
    big = G.Polygon([(0, 0), (20, 0), (20, 20), (0, 20)]); zs = [round(0.2 * k, 4) for k in range(1, 16)]
    line = np.array([[3.0, 10.0, 2.0], [17.0, 10.0, 3.0]]); A_ = {z: big for z in zs}
    assert G.props(A_, {}, big.buffer(1)) == {}
    got = G.props(A_, {}, big.buffer(1), [line])
    wall = G.unary_union([G.LineString(q) for q in got[0.2]])                                   # under all of it, and on to the walls beside
    assert min(got) == 0.2 and G.LineString(line[:, :2]).difference(wall.buffer(0.05)).length < 0.5
    assert all(min(abs(x), abs(20 - x)) < 1.0 for x in (wall.bounds[0], wall.bounds[2]))
    assert all(abs(np.asarray(q)[:, 1] - 10).max() < 0.05 for v in got.values() for q in v)


def test_an_anchor_left_past_the_outline_is_not_built():
    """Along the outline an anchor may lean out of it whole: one thin line would be left, which holds nothing."""
    m = T.creation.box([20, 20, 10]); m.apply_translation([0, 0, 5]); out = A.outline(m).buffer(0.3)
    b = T.creation.box([1.5, 8, 10]); b.apply_translation([10.95, 0, 5])
    assert A._past(b, m, out)
    assert not A._past(b, m, out.buffer(1.5))


def test_walls_go_down_under_what_would_start_on_nothing():
    """Two wide feet run together at the bottom and part 5 mm up: the walls between them go on down to the bed."""
    big = G.Polygon([(0, 0), (20, 0), (20, 20), (0, 20)]); two = big.difference(G.Polygon([(8, -1), (12, -1), (12, 21), (8, 21)]))
    zs = [round(0.2 * k, 4) for k in range(1, 51)]; A_ = {z: big if z < 5 else two for z in zs}
    got = G.props(A_, {}, big.buffer(1))
    assert min(got) == 0.2 and max(got) == pytest.approx(4.8)
    assert all(sum(G.LineString(q).length for q in got[z]) == pytest.approx(37.6, abs=2) for z in (0.2, 2.0, 4.8))
    assert G.props({z: two for z in zs}, {}, big.buffer(1)) == {}


def test_anchors_meet_in_an_arc_and_not_in_a_corner():
    """User, 2026-12-30: at every sharp turn the printer is thrown about; the lines are to run smooth, as in tree supports."""
    ribs = [G.Polygon([(x, 0), (x + 1.2, 0), (x + 1.2, 20), (x, 20)]) for x in (0, 5, 10)]
    sec = G.unary_union(ribs + [G.Polygon([(0, 18), (11.2, 18), (11.2, 22), (0, 22)])]); zs = [round(0.2 * k, 4) for k in range(1, 41)]
    roof = G.Polygon([(-5, -5), (20, -5), (20, 30), (-5, 30)]); P = {round(0.2 * k, 4): roof for k in range(41, 45)}
    got = G.rounded({z: sec for z in zs}, P)
    gap = G.Polygon([(1.2, 0), (5, 0), (5, 18), (1.2, 18)])
    left = gap.difference(got[1.0])
    assert left.area > 0.93 * gap.area and left.bounds[3] > 17.9                       # the gap stays open
    inner = [p for p in G.paths_for(got[1.0], False)]; assert len(inner) == 1
    P0 = np.asarray(inner[0]); near = P0[(P0[:, 1] > 10) & (P0[:, 1] < 19) & (P0[:, 0] > 1) & (P0[:, 0] < 5.2)]
    d = np.diff(near, axis=0); a = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    assert np.abs(np.diff(a)).max() < 25                                              # 90 before
    assert got[8.0].difference(sec).area < 0.02                                        # right under the part nothing is added


def test_an_edge_no_anchor_fits_on_gets_no_weld():
    from test_curl_anchors import make_gcode, _part, _anchor
    part, body = _part(50, 50), _anchor(50, 50)
    lines = [np.array([[60.0, 50, 0], [60, 50, 10]]), np.array([[61.5, 52, 0], [61.5, 52, 10]])]
    g = make_gcode([(0, "P", 0, 50, 50, 10.0)])
    one = G.anchor_gcode(g, [dict(part=part, body=body, lines=lines[:1], bodies=[body])], log=lambda *_: None)
    two = G.anchor_gcode(g, [dict(part=part, body=body, lines=lines, bodies=[body, None])], log=lambda *_: None)
    assert one[0] == two[0]


def test_rim_of_a_tray():
    """A flat underside with rounded rims: one line around the flat; sharp edges are left to the seams."""
    from shapely.geometry import box as rect
    H = []
    ring = lambda a: [[*q, 20 + 4 * (1 - np.cos(a))] for q in rect(-15, -12, 15, 12).buffer(4 * np.sin(a) + 1e-3).exterior.coords]
    for k in range(8):
        H.append(T.convex.convex_hull(np.array(ring(np.radians(10 * k)) + ring(np.radians(10 * k + 10)))))
    m = join(*H, at([6, 6, 21], [0, 0, 10.5]))
    q, = K.rims(m)
    p = np.asarray(q["pts"])
    assert np.allclose(p[:, 2], 20, atol=.01) and np.allclose(p[0], p[-1])
    assert np.linalg.norm(np.diff(p, axis=0), axis=1).sum() == pytest.approx(108, abs=1)
    assert K.rims(m, [p]) == [] and K.rims(join(at([30, 24, 4], [0, 0, 22]), at([6, 6, 21], [0, 0, 10.5]))) == []


def test_nothing_is_printed_on_nothing():
    """A piece of an anchor, or a weld, that has neither the anchor nor the part under it is left out."""
    from test_curl_anchors import make_gcode, _part, _anchor, H, LAYERS
    part, body = _part(50, 50), _anchor(50, 50)
    loose = box([1.5, 1.5, 2 * H]).apply_translation([61.5, 47, H * LAYERS / 4])       # beside the anchor, in the air
    part = T.util.concatenate([part, box([13, 6, H]).apply_translation([56.5, 47, H * (LAYERS - .5)])])      # a roof over it
    g = make_gcode([(0, "P", 0, 50, 50, 10.0)])
    ref = dict(z=H * 3, center=[55, 55], size=[10, 10])
    run = lambda b: G.anchor_gcode(g, [dict(part=part, body=b, lines=[], ref=ref)], log=lambda *_: None)
    (a, st), (b, _) = run(body), run(T.util.concatenate([body, loose]))
    assert st["blocks"] and run(loose)[1]["length"] == 0
    x = lambda out: max(float(q.split("X")[1].split()[0]) for q in "\n".join(out).split("; ANCHOR_START", 1)[1].splitlines() if q.startswith("G1 X"))
    assert len(a) == len(b) and x(a) == x(b)


def test_only_the_anchors_that_stay_are_built(monkeypatch):
    """What `keep` leaves out is not built, and a line that comes back does not build the others again."""
    import trimesh
    part = trimesh.util.concatenate([trimesh.creation.box((20, 10, 8), trimesh.transformations.translation_matrix((0, 0, 4)))])
    part = trimesh.boolean.union([part, trimesh.creation.box((20, 20, 3), trimesh.transformations.translation_matrix((0, 5, 9)))], engine="manifold")
    built = []; real = A.anchor
    monkeypatch.setattr(A, "anchor", lambda mesh, line, *a, **k: built.append(line) or real(mesh, line, *a, **k))
    quiet = dict(log=lambda *_: None)
    body, lines, info = A.build_object(part, **quiet); every = len(built)
    assert every > 1 and info["held"] == 0
    built.clear(); made = {}; left = lambda q: q[:, 0].mean() < -5
    b1, l1, i1 = A.build_object(part, keep=left, made=made, **quiet)
    assert 0 < len(built) == len(l1) < every and i1["held"] == every - len(l1)
    n = len(built); b2, l2, _ = A.build_object(part, made=made, **quiet)
    assert len(built) == every and len(built) - n == every - len(l1)
    assert len(l2) == len(lines) and b2.volume == pytest.approx(body.volume, rel=1e-6)
    A.build_object(part, keep=lambda q: False, made=made, **quiet); assert len(built) == every


@pytest.mark.parametrize("deg", [12, 22, 32])
def test_under_a_steep_wall_the_anchor_stays_under_the_part(deg):
    """A wall leaning out leaves little room under its edge: the anchor is fitted there all the same, not outside the
    outline, where nothing is printed (dodecahedron heads, 2026-12-30: curtains came out as scraps in the air)."""
    from shapely.geometry import Polygon
    h, w = 16.0, 30.0; d = h * np.tan(np.radians(deg))
    part = T.creation.extrude_polygon(Polygon([(0, 0), (20, 0), (20 + d, h), (20 + d, h + 4), (0, h + 4)]), w)
    part.apply_transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]); part.fix_normals()
    out = A.outline(part)
    for tip in ((20 + d, w / 2, h), (20 + d, w / 4, h)):
        f = A.fit_tip(part, out, np.array(tip))
        assert f is not None and f[2] == 0
        assert out.buffer(1e-3).contains(__import__("shapely").Point(*f[0]).buffer(f[1]))


@pytest.mark.parametrize("out, built", [(0.6, False), (1.4, False), (1.7, True), (4.0, True)])
def test_a_small_shelf_takes_no_anchors_unless_asked_for(out, built):
    """User, 2026-12-30: very short, very small shelves are ignored where no support enforcer asks for anchors."""
    m = join(at((20, 20, 10), (0, 0, 5)), at((20 + 2 * out, 20 + 2 * out, 5), (0, 0, 12.5)))
    quiet = dict(log=lambda *_: None)
    body, lines, i = A.build_object(m, **quiet)
    assert (body is not None) is built and (i["small"] == 0) is built
    asked = lambda q: np.asarray(q)[:, 0].min() > 10                # one side of the plate is painted
    body, lines, i = A.build_object(m, asked=asked, **quiet)
    assert body is not None and lines
    if not built:
        assert all(asked(q) for q in lines) and i["small"] > 0


def test_a_narrow_chamfer_on_the_bed_keeps_its_anchors():
    """Its edge comes off the bed: not a shelf."""
    import overhangs as O
    m = join(at((20, 20, 10), (0, 0, 5)), at((23, 23, 5), (0, 0, 7.5)))
    q = [np.array([[10., 0, 0], [11., 0, 1.2]]), np.array([[11.5, -5, 5], [11.5, 5, 5]])]
    assert O.small_shelves(m, q, 2.0).tolist() == [False, True] and O.small_shelves(m, q, 1.4).tolist() == [False, False]
    assert O.small_shelves(m, [], 2.0).tolist() == [] and not O.small_shelves(at((9, 9, 9), (0, 0, 4.5)), q[1:]).any()


def test_an_outline_is_never_taken_for_another():
    """The cache of shrunk outlines went by address, and a freed outline leaves its address to the next part."""
    from shapely.geometry import box as rect
    for k in range(300):
        out = rect(0, 0, 10 + k, 10)
        assert A._shrunk(out, 1.0).bounds == pytest.approx((1, 1, 9 + k, 9))
        del out


def _tall(h, wide=30, long=6):
    """A short shelf high up on a post."""
    return join(at([8, wide, h + 6], [-4, 0, h / 2 + 3]), at([24, long, 4], [10, 0, h + 2]))


def _give(m):
    """mm per N at the weld of every anchor, and the anchors."""
    _, lines, i = A.build_object(m, log=lambda *_: None)
    got = [(A._bends(A._solid(b), b.bounds[0][2] + 0.1, float(np.min(q[:, 2])) - 0.5), b) for q, b in zip(lines, i["bodies"]) if b is not None and np.min(q[:, 2]) - b.bounds[0][2] > 15]
    return [g[0] for g, _ in got], [b for _, b in got], i


def test_how_far_a_post_gives():
    """A square post, printed as a tube one line thick: L^3 / (3 E I)."""
    b = at([3, 3, 60], [0, 0, 30])
    assert A._bends(A._solid(b), 0, 60, 60)[0] == pytest.approx(60 ** 3 / (3 * 2000 * (3 ** 4 - 2.16 ** 4) / 12), rel=.02)


@pytest.mark.parametrize("h", [40, 90])
def test_a_tall_anchor_is_stiff_enough_for_the_nozzle(h, monkeypatch):
    stiff, bodies, i = _give(_tall(h, long=16))
    assert stiff and np.median(stiff) <= 1.0 and max(stiff) <= 3.0 and i["limp"] == 0
    monkeypatch.setitem(A.P, "bend", 0)
    bare, _, _ = _give(_tall(h, long=16))
    assert max(bare) > 2.5 * max(stiff) and np.median(bare) > 2.0          # the fins are what does it (bare: 4.2 before the curtain, 2.8 since)


def test_fins_keep_off_the_part_and_inside_its_outline():
    m = _tall(60); out = A.outline(m)
    for b in _give(m)[1]:
        v = b.vertices[(b.vertices[:, 2] > 1) & (b.vertices[:, 2] < 55)]
        assert T.proximity.signed_distance(m, v).max() < -0.09
        s = G.sections(b, [20.0])[0]
        assert s.difference(out.buffer(0.1)).area < 0.05 * s.area


def test_a_low_anchor_has_no_fins(monkeypatch):
    m = shelf(at([24, 40, 3], [12, 0, 16.5])); vol = lambda: sum(b.volume for b in A.build_object(m, log=lambda *_: None)[2]["bodies"] if b is not None)
    a = vol(); monkeypatch.setitem(A.P, "bend", 0)
    assert vol() == pytest.approx(a)


def test_no_layer_of_an_anchor_goes_missing(monkeypatch):
    """trimesh drops an outline it cannot mend: its section is taken another way."""
    m = shelf(); b = A.build_object(m, log=lambda *_: None)[0]; zs = np.arange(0.5, 29, 3.0); want = [g.area for g in G.sections(b, zs)]
    from trimesh.path.path import Path2D
    full = Path2D.polygons_full
    monkeypatch.setattr(Path2D, "polygons_full", property(lambda self: []))
    got = G.sections(b, zs)
    assert all(g is not None for g in got) and np.allclose([g.area for g in got], want, rtol=.01)


@pytest.mark.parametrize("name, edges", [("shelf", 3), ("prism", 6), ("cylinder", None)])
def test_without_the_intermediate_anchors_those_at_the_edges_stay(name, edges):
    """User, 2027-01-01: two kinds of anchors, those at the edges and those between them, and a switch for the latter."""
    box = lambda *b: trimesh.creation.box(bounds=np.reshape(b, (2, 3)))
    if name == "shelf":
        m = trimesh.boolean.union([box(0, 0, 0, 10, 40, 30), box(0, 0, 26, 40, 40, 30)], engine="manifold")
    elif name == "prism":
        t = np.linspace(0, 2 * np.pi, 6, endpoint=False); c = np.c_[np.cos(t), np.sin(t), 0 * t]
        m = trimesh.convex.convex_hull(np.r_[c * 10, c * 25 + [0, 0, 25]])
    else:
        m = trimesh.creation.cylinder(10, 40, sections=96); m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])); m.apply_translation([0, 0, 10])
    _, lines, i = A.build_object(m, dict(A.P, between=False, bend=0), log=lambda *_: None)
    assert len(lines) > 0 and not any(np.asarray(q, float).tobytes() in i["mid"] for q in lines)
    if edges is not None:
        assert len(lines) == edges
