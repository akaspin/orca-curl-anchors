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
