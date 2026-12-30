"""Support paint of a project (scripts/research/zones.py): the triangle strings and the file around them."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curl_anchors" / "core"))
import zones as Z  # noqa: E402

T = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], float)


def area(t):
    return np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2


@pytest.mark.parametrize("code, want", [
    ("4", {1: 8}), ("8", {2: 8}), ("0", {}),
    ("40003", {1: 2}),                               # read from the end: split in four, the last written child (corner 0) painted
    ("00083", {2: 2}),                               # the first written one is the middle triangle
    ("401", {1: 4}), ("4002", {1: 2}),
    ("0C", {}),                                      # a colour (state 3), not a support mark
])
def test_painted_area(code, want):
    got = {}
    for s, t in Z.leaves(code, T):
        got[s] = got.get(s, 0) + area(t)
    assert got == pytest.approx(want)


def test_pieces_cover_the_triangle_once():
    for code in ("44443", "441", "4442", "4444344443444434444" "3"):
        assert sum(area(t) for _, t in Z.leaves(code, T)) == pytest.approx(8)


def _file(path):
    mesh = lambda i, paint: (f'<object id="{i}" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="4" y="0" z="0"/>'
                             f'<vertex x="0" y="4" z="0"/></vertices><triangles><triangle v1="0" v2="1" v3="2"{paint}/></triangles></mesh></object>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("3D/Objects/a_1.model", "<model><resources>" + mesh(1, ' paint_supports="8"') + mesh(2, "") + "</resources></model>")
        z.writestr("3D/3dmodel.model", '<model><resources><object id="10" type="model"><components>'
                   '<component p:path="/3D/Objects/a_1.model" objectid="2"/></components></object>'
                   '<object id="3" type="model"><components><component p:path="/3D/Objects/a_1.model" objectid="1"/>'
                   '<component p:path="/3D/Objects/a_1.model" objectid="2"/></components></object></resources></model>')


def test_a_project_file(tmp_path):
    _file(tmp_path / "p.3mf")
    a, b = Z.read_paint(tmp_path / "p.3mf")
    assert [sorted(p) for p in a] == [[2], []] and [sorted(p) for p in b] == [[]]
    assert a[0][2].shape == (1, 3, 3)


def test_a_line_belongs_by_half_its_length():
    import trimesh
    z = Z.Zone([trimesh.creation.box((2, 2, 2))])
    assert z.has([[-1.5, 0, 0], [1, 0, 0]]) and not z.has([[0.5, 0, 0], [3, 0, 0]])
    f = Z.Zone(facets=[T])
    assert f.has([[1, 1, 0.3], [1.5, 1, 0.3]]) and not f.has([[1, 1, 2], [1.5, 1, 2]])
    assert not Z.Zone() and Z.Zone().key() == ""
