"""Separatrix tracing and block count (base complex) of an all-quadrilateral mesh.

The base complex of a quad mesh (Bommes et al. 2013, Sec. 2) is the partition of the
domain cut out by its separatrices: the edge chains that leave every singular
vertex and every domain corner and run straight through regular vertices until
they reach the boundary or another singular vertex. Each patch of that
partition is a structured n x m grid -- a block -- so the patch count is the
number of blocks a structured or multi-block mesher, a tensor-product spline
patch layout or an isogeometric discretisation would have to handle.

Conventions match the paper's irregularity (`compare_gmsh.score_mesh`): valence
is the number of incident edges; an interior vertex is regular at 4, a boundary
vertex on a straight side at 3. Domain corners are always patch corners, so
every interior edge at a corner is traced whatever its valence (a 90-degree
corner of valence 2 has none).

Straight through a regular interior vertex w, entered along v -> w: with
consistently oriented faces, next(v->w) = w->x in the face on one side,
twin(w->x) = x->w, and next(x->w) = w->y, the edge opposite v (neighbours of w in
cyclic order v, x, y, z).
"""
from collections import defaultdict, deque

import numpy as np


def _orient(quads):
    """Consistently orient the faces (combinatorially, by BFS over shared edges),
    then flip everything if the result is clockwise overall."""
    quads = [list(q) for q in quads]
    edge_faces = defaultdict(list)
    for f, q in enumerate(quads):
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            edge_faces[(min(a, b), max(a, b))].append(f)
    seen = [False] * len(quads)
    for root in range(len(quads)):
        if seen[root]:
            continue
        seen[root] = True
        queue = deque([root])
        while queue:
            f = queue.popleft()
            q = quads[f]
            for i in range(4):
                a, b = q[i], q[(i + 1) % 4]
                for g in edge_faces[(min(a, b), max(a, b))]:
                    if g == f or seen[g]:
                        continue
                    r = quads[g]
                    # neighbour must traverse the shared edge as b -> a
                    if any(r[j] == a and r[(j + 1) % 4] == b for j in range(4)):
                        quads[g] = r[::-1]
                    seen[g] = True
                    queue.append(g)
    return quads


def _signed_area(nodes, quads):
    total = 0.0
    for q in quads:
        p = nodes[q]
        x, y = p[:, 0], p[:, 1]
        total += 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
    return total


def base_complex(nodes, quads, corners):
    """Trace the separatrices and count the blocks.

    nodes: (N, 2) array; quads: list of 4-vertex faces (0-based, unused nodes
    allowed); corners: set of node indices that are domain corners.

    Returns a dict: `blocks` (patch count), `patch` (face -> patch id),
    `separatrices` (list of vertex chains), `sources` (vertex -> kind), the count of
    patches that are not topological rectangles (`nonrect`, a check: 0 unless a
    trace was cut short), and `cycles` (traces stopped on revisiting an edge).
    """
    nodes = np.asarray(nodes, float)
    quads = _orient(quads)
    if _signed_area(nodes, quads) < 0:
        quads = [q[::-1] for q in quads]

    nxt, face_of = {}, {}
    for f, q in enumerate(quads):
        for i in range(4):
            h = (q[i], q[(i + 1) % 4])
            if h in nxt:
                raise ValueError(f"non-manifold or inconsistently oriented edge {h}")
            nxt[h] = (q[(i + 1) % 4], q[(i + 2) % 4])
            face_of[h] = f

    edges = {(min(a, b), max(a, b)) for (a, b) in nxt}
    boundary_vertex = set()
    for (a, b) in nxt:
        if (b, a) not in nxt:
            boundary_vertex.update((a, b))
    valence = defaultdict(int)
    for a, b in edges:
        valence[a] += 1
        valence[b] += 1
    outgoing = defaultdict(list)
    for (a, b) in edges:
        outgoing[a].append(b)
        outgoing[b].append(a)

    def singular(v):
        if v in boundary_vertex:
            return v in corners or valence[v] != 3
        return valence[v] != 4

    sources = {}
    for v in valence:
        if v in corners:
            sources[v] = "corner"
        elif singular(v):
            sources[v] = ("boundary" if v in boundary_vertex else
                          ("valence3" if valence[v] == 3 else "valence5+"
                           if valence[v] > 4 else f"valence{valence[v]}"))

    def interior_edge(a, b):
        return (a, b) in nxt and (b, a) in nxt

    separatrices, marked, cycles = [], set(), 0
    for v in sources:
        for w in outgoing[v]:
            if not interior_edge(v, w):
                continue                  # boundary edges are block edges already
            chain, used = [v, w], {(v, w)}
            h = (v, w)
            while True:
                a, b = h
                if b in boundary_vertex or singular(b):
                    break
                # straight through regular interior b
                h = nxt[(nxt[h][1], b)]      # twin of next, then its next
                if h in used:
                    cycles += 1
                    break
                used.add(h)
                chain.append(h[1])
            for a, b in zip(chain, chain[1:]):
                marked.add((min(a, b), max(a, b)))
            separatrices.append(chain)

    # patches: faces joined across interior edges that are not separatrix edges
    parent = list(range(len(quads)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), f in face_of.items():
        if (b, a) in face_of and (min(a, b), max(a, b)) not in marked:
            ra, rb = find(f), find(face_of[(b, a)])
            if ra != rb:
                parent[ra] = rb
    roots = {}
    patch = [roots.setdefault(find(f), len(roots)) for f in range(len(quads))]

    # rectangle check: in each patch, boundary vertices touched by exactly one of
    # the patch's faces are its convex corners; a structured block has four and no
    # vertex inside or on its boundary touched by 3 of its faces where it is not
    # also interior to the patch
    nonrect = 0
    for p in range(len(roots)):
        faces = [f for f in range(len(quads)) if patch[f] == p]
        touch = defaultdict(int)
        for f in faces:
            for v in quads[f]:
                touch[v] += 1
        half = {(q[i], q[(i + 1) % 4]) for f in faces for q in [quads[f]] for i in range(4)}
        rim = {a for (a, b) in half if (b, a) not in half} | {b for (a, b) in half if (b, a) not in half}
        convex = sum(1 for v in rim if touch[v] == 1)
        concave = sum(1 for v in rim if touch[v] >= 3)
        interior_singular = any(v not in rim and touch[v] != 4 for v in touch)
        if convex != 4 or concave or interior_singular:
            nonrect += 1

    return dict(blocks=len(roots), patch=patch, separatrices=separatrices,
                sources=sources, nonrect=nonrect, cycles=cycles, quads=quads,
                valence=dict(valence), boundary=boundary_vertex)
