"""Nothing of an anchor in a forbidden zone, and no anchor asked for by what is in it (heads.3mf, 2026-12-31)."""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "curl_anchors" / "core"))
import anchor_trees as T  # noqa: E402
import zones as Z  # noqa: E402

LEAN = 65.0                                          # of the faces, degrees from the bed: they do not hang
H, B = 14.0, 9.0                                     # height, half of the foot


def _cup():
    o = H / np.tan(np.radians(LEAN)); c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return trimesh.convex.convex_hull(np.vstack([np.c_[c * B, np.zeros(4)], np.c_[c * (B + o), np.full(4, H)]]))


def _ring(r0, r1, depth, up):
    """A ring on the middle of the +X face, `depth` into it and `up` out of it."""
    a = np.radians(LEAN); n = np.array([np.sin(a), 0, -np.cos(a)]); at = np.array([B + H / 2 / np.tan(a), 0, H / 2])
    m = trimesh.creation.annulus(r0, r1, depth + up, sections=48)
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], n)); m.apply_translation(at + n * (up - depth) / 2)
    return m


def _build(mesh, no=None, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        _, lines, info = T.build_object(mesh, {**T.P, "spacing": 10.0}, log=lambda *_: None, no=no, **k)
    return lines, info


def _inside(info, zone, part):
    s = zone.solid()
    return sum(((T._solid(b) ^ s) - T._solid(part)).volume() for b in info["bodies"] if b is not None)


@pytest.fixture(scope="module")
def cup():
    m = _cup()
    return m, *_build(m)


def test_edges_that_widen_are_held_and_the_steep_faces_are_not(cup):
    _, lines, info = cup
    assert len(lines) == 4 and info["lines"] == 0
    assert all(abs(abs(q[:, 0]) - abs(q[:, 1])).max() < 0.5 for q in lines)


def test_a_groove_in_a_forbidden_ring_changes_nothing(cup):
    part = trimesh.boolean.difference([cup[0], _ring(3.5, 4.3, 0.6, 1.0)], engine="manifold")
    zone = Z.Zone([_ring(2.9, 4.9, 1.2, 0.8)])
    lines, info = _build(part, zone)
    assert len(lines) == 4 and info["lines"] == 0 and _inside(info, zone, part) < 0.02


def test_a_groove_alone_does_not_make_the_face_hang(cup):
    part = trimesh.boolean.difference([cup[0], _ring(3.5, 4.3, 0.6, 1.0)], engine="manifold")
    lines, info = _build(part)
    assert len(lines) == 4 and info["lines"] == 0


@pytest.mark.parametrize("z", [1.5, 7.0, 12.5])
def test_an_edge_that_runs_into_a_zone_is_cut_there(cup, z):
    d = B + z / np.tan(np.radians(LEAN)); part = cup[0]
    b = trimesh.creation.box((3, 3, 2)); b.apply_translation([d + 0.5, d + 0.5, z]); zone = Z.Zone([b])
    lines, info = _build(part, zone)
    here = [q for q in lines if q[:, 0].min() > 0 and q[:, 1].min() > 0]
    assert _inside(info, zone, part) < 0.02 and not any(zone.hits(q).any() for q in lines)
    assert len(lines) - len(here) == 3 and len(here) <= 1


def test_a_zone_under_an_edge_keeps_the_anchor_out(cup):
    """The edge is free, what comes down from it would stand in the zone."""
    part = cup[0]; b = trimesh.creation.box((8, 8, 1.0)); b.apply_translation([B + 6.5, B + 6.5, 0.5]); zone = Z.Zone([b])
    lines, info = _build(part, zone)
    assert _inside(info, zone, part) < 0.02 and len(lines) >= 3


def test_a_whole_edge_in_a_zone_has_no_anchor(cup):
    part = cup[0]; b = trimesh.creation.box((14, 14, 40)); b.apply_translation([B + 5, B + 5, 0]); zone = Z.Zone([b])
    lines, info = _build(part, zone)
    assert len(lines) == 3 and info["held"] == 1
