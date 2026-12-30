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
