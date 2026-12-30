"""Anchors in place of supports (curl_anchors/core/support_swap.py): what goes, what has to stay."""
import sys
from pathlib import Path

import pytest

trimesh = pytest.importorskip("trimesh")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curl_anchors" / "core"))
import gcode_anchors as G  # noqa: E402
import support_swap as S  # noqa: E402
import zones as Z  # noqa: E402

H, N = 0.2, 20
LAYERS = [(round(k * H, 3), round((k + 1) * H, 3)) for k in range(N + 2)]


def box(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return trimesh.creation.box(hi - lo, trimesh.transformations.translation_matrix((lo + hi) / 2))


# a post with a shelf to either side at z = 4
PART = trimesh.util.concatenate([box((-2, 0, 0), (2, 10, 4)), box((-12, 0, 4), (12, 10, 4.4))])
EDGE = np.array([[12, 0, 4.0], [12, 10, 4.0]])
RIGHT = Z.Zone([box((2, -1, 3), (13, 11, 5))])


def loop(x0, x1, y0=1, y1=9):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def gcode(at, kind="tree(auto)"):
    """at(k) -> loops of the support on layer k (one gap layer under the shelf)."""
    g = ["; CHANGE_LAYER", "M83"]
    for k in range(N - 1):
        g += ["; CHANGE_LAYER", f"; Z_HEIGHT: {(k + 1) * H:g}", f"; LAYER_HEIGHT: {H:g}", "; FEATURE: Support", "; LINE_WIDTH: 0.42"]
        for lp in at(k):
            g += [f"G1 X{lp[0][0]} Y{lp[0][1]} F9000"] + [f"G1 X{x} Y{y} E0.1" for x, y in lp[1:]]
    return g + [f"; support_type = {kind}", "; support_base_pattern_spacing = 2.5"]


def left(at, lines=(EDGE,), zone=RIGHT, reach=20, **k):
    g = gcode(at, **k); d = G.Dialect(g)
    bad = S.needless(g, d, [S.overhangs(PART, LAYERS, lines, zone, reach)])
    region = {round(hi / H) - 1: r for _, hi, r in bad}
    return region


def test_only_the_marked_side_goes():
    r = left(lambda k: [loop(3, 11), loop(-11, -3)])
    assert sorted(r) == list(range(N - 1))
    for g in r.values():
        assert g.bounds[0] > 2 and g.area == pytest.approx(8.4 * 8.4, rel=0.1)


def test_a_common_trunk_stays():
    r = left(lambda k: [loop(3, 11), loop(-11, -3)] if k > 9 else [loop(-11, 11)])
    assert sorted(r) == list(range(10, N - 1))


def test_nothing_goes_without_a_mark_or_an_anchor():
    at = lambda k: [loop(3, 11), loop(-11, -3)]
    assert not left(at, lines=()) and not left(at, zone=Z.Zone([box((2, -1, 0), (13, 11, 1))]))


def test_far_from_the_anchors_the_supports_stay():
    r = left(lambda k: [loop(3, 11)], reach=6, kind="normal(auto)")
    assert r and all(g.bounds[0] > 8 for g in r.values())
    assert not left(lambda k: [loop(3, 11)], reach=6)                 # the tube of a tree is not opened


def test_a_hair_between_two_anchors_does_not_hold_a_tree():
    sides = [np.array([[2, y, 4.0], [12, y, 4.0]]) for y in (0, 10)]
    at = lambda k: [loop(3, 11), loop(-11, -3)]
    assert sorted(left(at, lines=sides, reach=4.9)) == list(range(N - 1))
    assert not left(at, lines=sides, reach=2)


def test_a_straight_support_does_not_widen_on_the_way_down():
    r = left(lambda k: [loop(3, 11)], reach=6, kind="normal(auto)")
    a = [r[k].area for k in sorted(r)]
    assert min(a) > 0.95 * max(a)


def test_twigs_beside_the_marked_place_go_with_it():
    twig = lambda k: loop(5, 6, -1.5, -0.7) if k > 8 else loop(5 + (k % 2), 5.8 + (k % 2), -1.5, -0.7)      # it jumps: nothing above it
    r = left(lambda k: [loop(3, 11), twig(k), loop(-11, -3)])
    assert sorted(r) == list(range(N - 1)) and all(g.bounds[1] < 0 and g.bounds[0] > 2 for g in r.values())
    far = left(lambda k: [loop(3, 11), loop(5, 6, -9, -8), loop(-11, -3)])
    assert all(g.bounds[1] > -2 for g in far.values())


def test_tubes_drawn_as_arcs():
    g = []
    for ln in gcode(lambda k: [[(4, 5), (10, 5)]]):
        g.append(ln)
        if ln == "G1 X10 Y5 E0.1":                       # a full tube: half a circle each way
            g[-1:] = ["G2 X10 Y5 I3 J0 E0.3", "G2 X4 Y5 I-3 J0 E0.3"]
    d = G.Dialect(g)
    bad = S.needless(g, d, [S.overhangs(PART, LAYERS, (EDGE,), RIGHT, 20)])
    assert len(bad) == N - 1 and all(r.bounds == pytest.approx((3.75, 1.75, 10.25, 8.25), abs=0.1) for _, _, r in bad)


def test_paint_marks_too():
    f = np.array([[[2, 0, 4], [12, 0, 4], [12, 10, 4]], [[2, 0, 4], [12, 10, 4], [2, 10, 4]]], float)
    assert sorted(left(lambda k: [loop(3, 11), loop(-11, -3)], zone=Z.Zone(facets=f))) == list(range(N - 1))
