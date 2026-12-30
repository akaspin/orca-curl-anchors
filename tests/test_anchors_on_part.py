"""Anchors that stand on the part itself (anchor_trees.stand) and rims of flat undersides (keels.rims)."""
import sys
from pathlib import Path

import numpy as np
import pytest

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
    assert 12.5 < b.bounds[0][2] < 13 and b.bounds[1][2] == pytest.approx(30.4, abs=.01)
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
        assert i["stood"] == 3 and len(lines) == len(i["bodies"]) == 6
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
