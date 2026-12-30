#!/usr/bin/env python3
"""Sharp edges of a mesh (dihedral > min_deg) as chains between junctions; each chain is
split into straight runs (edges, turn < run_deg) for picking one edge vs the whole chain."""
import numpy as np
from collections import defaultdict


def chains(mesh, min_deg=15.0, run_deg=8.0):
    m = mesh.copy(); m.merge_vertices()
    ang = np.degrees(m.face_adjacency_angles)
    sharp = ang > min_deg
    E = m.face_adjacency_edges[sharp]; FA = m.face_adjacency[sharp]; CX = m.face_adjacency_convex[sharp]
    adj = defaultdict(list)
    for i, (a, b) in enumerate(E):
        adj[a].append(i); adj[b].append(i)
    used = np.zeros(len(E), bool); out = []; N = np.asarray(m.face_normals); V = np.asarray(m.vertices)   # trimesh hashes the whole mesh at every access

    def walk(v, ei):
        path, es = [v], []
        while True:
            used[ei] = True; es.append(ei); a, b = E[ei]; v = b if a == v else a; path.append(v)
            if len(adj[v]) != 2:
                break
            nxt = [k for k in adj[v] if not used[k]]
            if not nxt:
                break
            ei = nxt[0]
        return path, es
    for v in list(adj):
        if len(adj[v]) != 2:
            for ei in adj[v]:
                if not used[ei]:
                    out.append(walk(v, ei))
    for ei in range(len(E)):
        if not used[ei]:
            out.append(walk(E[ei][0], ei))
    res = []
    for cid, (p, es) in enumerate(out):
        P = V[p]
        # straight runs: break where direction turns more than run_deg
        d = np.diff(P, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        cut = [0]
        for i in range(1, len(d)):
            if np.degrees(np.arccos(np.clip(d[i] @ d[i - 1], -1, 1))) > run_deg:
                cut.append(i)
        cut.append(len(P) - 1)
        runs = [[cut[k], cut[k + 1]] for k in range(len(cut) - 1)]
        # adjacent face normals per segment (to know the vertical side and the material side)
        fn = [N[FA[e]].round(3).tolist() for e in es]
        cx = [bool(CX[e]) for e in es]
        res.append(dict(id=cid, pts=np.round(P, 3).tolist(), runs=runs, fn=fn, cx=cx,
                        len=round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 2)))
    return res
