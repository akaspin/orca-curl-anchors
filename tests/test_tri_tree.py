"""The box tree gives trimesh's own distances and hits."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curl_anchors" / "core"))
import tri_tree

PARTS = {"box": lambda: trimesh.creation.box((20, 30, 10)), "tube": lambda: trimesh.creation.annulus(5, 9, 12, sections=48),
         "ball": lambda: trimesh.creation.icosphere(3, 8), "one": lambda: trimesh.Trimesh([[0, 0, 0], [9, 0, 0], [0, 9, 3]], [[0, 1, 2]])}


@pytest.mark.parametrize("name", PARTS)
def test_distances_and_rays(name):
    a, b = PARTS[name](), PARTS[name](); r = np.random.default_rng(1); lo, hi = a.bounds
    P = np.r_[r.uniform(lo - 3, hi + 3, (300, 3)), a.vertices[:20], a.triangles_center[:20]]; D = np.r_[np.tile([0., 0., -1.], (160, 1)), r.normal(size=(180, 3))]
    if a.is_watertight:
        assert tri_tree.signed_distance(b, P) == pytest.approx(trimesh.proximity.signed_distance(a, P), abs=1e-9)
        assert (b.contains(P[:300]) == a.contains(P[:300])).all()
    # not from points on the surface: whether a hit at no distance counts is a matter of the last digit
    tri_tree.of(b); want, got = (m.ray.intersects_location(P[:300], D[:300]) for m in (a, b)); key = lambda q: sorted(zip(q[1].tolist(), q[2].tolist(), map(tuple, q[0].round(6))))
    assert key(got) == key(want)


def test_no_points():
    assert len(tri_tree.signed_distance(PARTS["box"](), np.zeros((0, 3)))) == 0


def test_the_side_of_an_edge_or_a_corner_is_the_rays_answer():
    """Told by the normal there; what it does not tell is asked of the rays."""
    rng = np.random.default_rng(4); told = 0
    for m in (trimesh.creation.torus(10, 3), trimesh.boolean.difference([trimesh.creation.box((10, 10, 10)), trimesh.creation.cylinder(3, 20)], engine="manifold")):
        P = np.vstack([rng.uniform(m.bounds[0] - 2, m.bounds[1] + 2, (1500, 3)), m.vertices[rng.integers(len(m.vertices), size=1500)] + rng.normal(0, .5, (1500, 3))])
        t = tri_tree.of(m); d, c, i = t.nearest(P); k = d > 1e-5; s = t.side(P[k], c[k], i[k]); f = s != 0; told += f.sum()
        assert (s[f] == np.where(m.ray.contains_points(P[k][f]), 1, -1)).all()
    assert told > 500
    open_ = trimesh.creation.box((4, 4, 4)); open_.update_faces(np.arange(12) > 1); t = tri_tree.of(open_); q = np.array([[3.0, 3.0, 3.0]])
    assert (t.side(q, *t.nearest(q)[1:]) == 0).all()                                      # not closed: no answer
