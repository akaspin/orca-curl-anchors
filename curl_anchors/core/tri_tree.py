"""Distances to a mesh and rays through it, a whole batch at a time: a box tree walked with numpy in place of trimesh's
one rtree query per point. The triangles tested, and the arithmetic on them, are trimesh's own, so the answers are too.
The tree is built once for a mesh: do not move the mesh after that."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from trimesh import triangles as tt
from trimesh.ray import ray_triangle as rt

LEAF = 4


class Tree:
    def __init__(self, mesh):
        T = np.asarray(mesh.triangles, float); self.T = T; self.mesh = mesh; n = len(T)
        self.normals = np.asarray(mesh.face_normals)
        self._pseudo = None
        self.kd = cKDTree(mesh.vertices[mesh.referenced_vertices])
        lo, hi = T.min(1), T.max(1); mid = (lo + hi) / 2
        order = np.arange(n); levels = max(0, int(np.ceil(np.log2(max(1, n / LEAF)))))
        for lv in range(levels):                       # median splits: every node of a level at once
            size = n / 2 ** lv; node = np.minimum((np.arange(n) / size).astype(np.int64), 2 ** lv - 1)
            a = mid[order]; ext = np.stack([np.maximum.reduceat(a[:, k], np.searchsorted(node, np.arange(2 ** lv))) -
                                            np.minimum.reduceat(a[:, k], np.searchsorted(node, np.arange(2 ** lv))) for k in range(3)], 1)
            ax = ext.argmax(1)[node]; order = order[np.lexsort((a[np.arange(n), ax], node))]
        self.order, self.levels = order, levels
        size = n / 2 ** levels; node = np.minimum((np.arange(n) / size).astype(np.int64), 2 ** levels - 1)
        self.start = np.append(np.searchsorted(node, np.arange(2 ** levels)), n)
        L = np.minimum.reduceat(lo[order], self.start[:-1]); H = np.maximum.reduceat(hi[order], self.start[:-1])
        self.lo, self.hi = [L], [H]
        for _ in range(levels):
            L = np.minimum(L[::2], L[1::2]); H = np.maximum(H[::2], H[1::2]); self.lo.insert(0, L); self.hi.insert(0, H)

    def _leaves(self, q, node):
        """(query, triangle) pairs of the leaves reached."""
        s, c = self.start[node], self.start[node + 1] - self.start[node]; n = int(c.sum())
        off = np.arange(n) - np.repeat(np.cumsum(c) - c, c)
        return np.repeat(q, c), self.order[np.repeat(s, c) + off]

    def _down(self, q, node):
        return np.repeat(q, 2), (node[:, None] * 2 + [0, 1]).ravel()

    def nearest(self, P):
        """(distance, closest point, triangle); of triangles equally near the one that faces the point, as trimesh takes it."""
        P = np.asarray(P, float); m = len(P); tol = trimesh.constants.tol.merge
        cap = self.kd.query(P)[0] + tol; cap *= cap
        q, node = np.arange(m), np.zeros(m, np.int64)
        for lv in range(1, self.levels + 1):
            q, node = self._down(q, node); lo, hi = self.lo[lv][node], self.hi[lv][node]; p = P[q]
            d = np.maximum(np.maximum(lo - p, p - hi), 0.0); d = np.einsum("ij,ij->i", d, d)
            f = np.maximum(p - lo, hi - p); f = np.einsum("ij,ij->i", f, f); np.minimum.at(cap, q, f + tol)      # all of a box is no further than its far corner
            keep = d <= cap[q]; q, node, d = q[keep], node[keep], d[keep]
        if not self.levels:
            d = np.zeros(m)
        got, n = [], 2
        o = np.lexsort((d, q)); q, node, d = q[o], node[o], d[o]
        while len(q):                                              # the nearest boxes first: they shut out most of the others
            new = np.r_[True, q[1:] != q[:-1]]; now = np.arange(len(q)) - np.maximum.accumulate(np.where(new, np.arange(len(q)), 0)) < n; n *= 2
            i, t = self._leaves(q[now], node[now]); c = tt.closest_point(self.T[t], P[i]); w = P[i] - c; e = np.einsum("ij,ij->i", w, w)
            ok = ~np.isnan(e); i, t, c, w, e = i[ok], t[ok], c[ok], w[ok], e[ok]
            np.minimum.at(cap, i, e + tol); got.append((i, t, c, w, e)); keep = ~now & (d <= cap[q]); q, node, d = q[keep], node[keep], d[keep]
        i, t, c, w, e = (np.concatenate(x) for x in zip(*got)); keep = e <= cap[i]; i, t, c, w, e = i[keep], t[keep], c[keep], w[keep], e[keep]
        best = np.full(m, np.inf); np.minimum.at(best, i, e); near = e < best[i] + tol; i, t, c, w, e = i[near], t[near], c[near], w[near], e[near]
        dot = np.einsum("ij,ij->i", self.normals[t], w); o = np.lexsort((-dot, i)); first = o[np.searchsorted(i[o], np.arange(m))]
        return np.sqrt(best), c[first], t[first]

    def side(self, P, C, tid):
        """1 inside, -1 outside, 0 not told, for points P whose nearest point C of a closed mesh lies on an edge or a corner
        of the triangle tid: the side of the angle-weighted normal there (Baerentzen, Aanaes 2005)."""
        if self._pseudo is None:
            m = self.mesh; self._pseudo = ()
            if m.is_watertight and m.is_winding_consistent:
                F = np.asarray(m.faces); n = len(F); a = np.nan_to_num(np.asarray(m.face_angles))
                V = np.zeros((len(m.vertices), 3)); np.add.at(V, F.ravel(), (self.normals[:, None] * a[..., None]).reshape(-1, 3))
                E = np.sort(F[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), 1); _, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.ravel()
                S = np.zeros((inv.max() + 1, 3)); np.add.at(S, inv, np.repeat(self.normals, 3, 0))
                self._pseudo = (F, V, S, inv.reshape(n, 3))                    # edge k is across from corner k
        out = np.zeros(len(P))
        if not self._pseudo:
            return out
        F, V, S, E = self._pseudo; T = self.T[tid]; w = P - C; r = np.linalg.norm(w, axis=1)
        eps = 1e-6; at = np.linalg.norm(T - C[:, None], axis=2); corner = at.argmin(1); oncorner = at.min(1) < eps
        A, B = T[:, [1, 2, 0]], T[:, [2, 0, 1]]; u = B - A; L = np.maximum(np.linalg.norm(u, axis=2), 1e-12)
        off = np.linalg.norm(np.cross(C[:, None] - A, u), axis=2) / L; edge = off.argmin(1); onedge = off.min(1) < eps
        N = np.where(oncorner[:, None], V[F[tid, corner]], S[E[tid, edge]])
        cos = np.einsum("ij,ij->i", w, N) / np.maximum(r * np.linalg.norm(N, axis=1), 1e-12)
        sure = (oncorner | onedge) & (np.abs(cos) > 0.02) & (r > 1e-5); out[sure] = -np.sign(cos[sure])
        return out

    def candidates(self, O, D):
        """(triangle, ray) pairs whose boxes the rays go through."""
        O, D = np.asarray(O, float), np.asarray(D, float); q, node = np.arange(len(O)), np.zeros(len(O), np.int64); eps = 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            I = 1.0 / D
            for lv in range(0, self.levels + 1):
                if lv:
                    q, node = self._down(q, node)
                o, i = O[q], I[q]; lo, hi = self.lo[lv][node] - eps, self.hi[lv][node] + eps
                a, b = (lo - o) * i, (hi - o) * i; flat = D[q] == 0; out = flat & ((o < lo) | (o > hi))
                near = np.where(flat, -np.inf, np.minimum(a, b)).max(1); far = np.where(flat, np.inf, np.maximum(a, b)).min(1)
                keep = (far >= np.maximum(near, 0) - eps) & ~out.any(1); q, node = q[keep], node[keep]
        q, t = self._leaves(q, node); return t, q


class Rays(rt.RayMeshIntersector):
    """trimesh's own ray test on the triangles the box tree gives."""
    def __init__(self, mesh, tree):
        super().__init__(mesh); self.tree = tree

    def intersects_id(self, ray_origins, ray_directions, return_locations=False, multiple_hits=True, **kw):
        """trimesh's, without asking the mesh for its triangles at every call: each time it hashes all of them."""
        t = self.tree
        tri, ray, loc = rt.ray_triangle_id(t.T, ray_origins, ray_directions, triangles_normal=t.normals, tree=t, multiple_hits=multiple_hits)
        if not return_locations:
            return tri, ray
        if len(tri):
            u = trimesh.grouping.unique_rows(np.column_stack((loc, ray)))[0]; tri, ray, loc = tri[u], ray[u], loc[u]
        return tri, ray, loc


_rtree_candidates = rt.ray_triangle_candidates


def _candidates(ray_origins, ray_directions, tree):
    return tree.candidates(ray_origins, ray_directions) if isinstance(tree, Tree) else _rtree_candidates(ray_origins, ray_directions, tree)


rt.ray_triangle_candidates = _candidates


def of(mesh):
    """The mesh's tree, built once; from then on the mesh casts its rays through it too."""
    t = mesh.__dict__.get("_tri_tree")
    if t is None:
        t = mesh.__dict__["_tri_tree"] = Tree(mesh); mesh.ray = Rays(mesh, t)
    return t


def signed_distance(mesh, points):
    """trimesh.proximity.signed_distance: > 0 inside."""
    t = of(mesh); P = np.asanyarray(points, float)
    if not len(P):
        return np.zeros(0)
    d, c, tid = t.nearest(P); k = np.flatnonzero(d > trimesh.constants.tol.merge)
    if not len(k):
        return d
    tol = trimesh.constants.tol.merge; n = t.normals[tid[k]]; off = np.einsum("ij,ij->i", P[k] - c[k], n)
    b = tt.points_to_barycentric(t.T[tid[k]], P[k] - n * off[:, None]); on = ~((b < -tol) | (b > 1 + tol)).any(1) & (np.abs(off) > tol)
    d[k[on]] *= -np.sign(off[on]); rest = k[~on]                    # over the triangle itself: the side of its plane
    if len(rest):
        side = t.side(P[rest], c[rest], tid[rest]); ask = side == 0
        if ask.any():
            side[ask] = np.where(mesh.ray.contains_points(P[rest[ask]]), 1.0, -1.0)
        d[rest] *= side
    return d
