"""Fast parts of the seam lines: the closest point and the fine mesh of a large part (scripts/research/seam_lines.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curl_anchors" / "core"))
import seam_lines as L                                                                              # noqa: E402


@pytest.mark.parametrize("mesh", [T.creation.box([20, 30, 10]), T.creation.icosphere(3, 12), T.creation.cone(9, 20)])
def test_closest_point_is_the_one_trimesh_gives(mesh):
    fast, slow = L._Surface(mesh), T.proximity.ProximityQuery(mesh)
    rng = np.random.default_rng(1); on = T.sample.sample_surface(mesh, 150, seed=1)[0]
    pts = np.r_[on, on + rng.normal(0, .1, on.shape), mesh.vertices[:40], mesh.triangles_center[:40], mesh.vertices[:40] * 1.01]
    for p in pts:
        a, b = fast.on_surface(p[None]), slow.on_surface(p[None])
        assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1], atol=1e-12)
        if a[2][0] != b[2][0]:                                    # straight over a corner: its faces are as good as each other
            assert np.linalg.norm(mesh.vertices[mesh.faces[a[2][0]]] - a[0], axis=1).min() < 1e-6


def test_slivers_of_a_large_part_do_not_blow_up():
    m = T.creation.cylinder(3, 480, sections=64)                                # sides: slivers 480 x 0.3 mm
    v, f, ix = L._fine(m.vertices, m.faces, 1.0, many=1000)
    t = v[f]; fine = T.Trimesh(v, f, process=False)
    assert np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2).max() <= 1.0
    assert len(f) < 200_000 and fine.area == pytest.approx(m.area) and len(ix) == len(f)
    assert (np.einsum("ij,ij->i", fine.face_normals, m.face_normals[ix]) > .999).all()


def test_an_ordinary_part_is_split_as_before():
    m = T.creation.box([20, 30, 10]); a = L._fine(m.vertices, m.faces, 1.0)
    b = T.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=1.0, max_iter=12, return_index=True)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_line_ends_on_the_crest_of_an_arch():
    """An arch steeper than 25 degrees on both sides with a flat crest: the line used to go to and fro over it."""
    x = np.array([-6., -3, -.5, .5, 3, 6]); z = np.array([0., 3, 4.2, 4.2, 3, 0])                    # underside of the arch
    v = np.array([[a, y, b] for a, b in zip(x, z) for y in (0., 8.)])
    f = [t for i in range(5) for t in ([2 * i, 2 * i + 1, 2 * i + 2], [2 * i + 1, 2 * i + 3, 2 * i + 2])]
    m = T.Trimesh(v, f, process=False)
    q = L._surface_line(L._Surface(m), m, np.array([-6., 4, 0]), np.array([1., 0, 0]))
    assert len(q) < 100 and q[-1][2] == pytest.approx(4.2, abs=.02) and (np.diff(q[:, 2]) > -.02).all()
