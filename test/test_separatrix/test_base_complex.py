"""Separatrix tracing and block count (`src/separatrix.py`) on meshes with known answers,
and the property that makes block counts comparable across element counts:
uniform refinement leaves them unchanged."""
import glob
import json
import os
import pickle

import numpy as np
import pytest

from src.separatrix import base_complex


def _grid(cells):
    """Unit-cell quads on the integer lattice, and a (x, y) -> node index map."""
    index, nodes, quads = {}, [], []

    def node(x, y):
        if (x, y) not in index:
            index[(x, y)] = len(nodes)
            nodes.append((x, y))
        return index[(x, y)]

    for i, j in cells:
        quads.append([node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)])
    return np.array(nodes, float), quads, index


def _refine(nodes, quads):
    """Split every quad into four (edge midpoints and centre)."""
    nodes = [tuple(p) for p in np.asarray(nodes, float)]
    mid = {}

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            mid[k] = len(nodes)
            nodes.append(tuple((np.array(nodes[a]) + np.array(nodes[b])) / 2))
        return mid[k]

    out = []
    for q in quads:
        c = len(nodes)
        nodes.append(tuple(np.mean([nodes[v] for v in q], axis=0)))
        e = [m(q[i], q[(i + 1) % 4]) for i in range(4)]
        for i in range(4):
            out.append([q[i], e[i], c, e[i - 1]])
    return np.array(nodes), out


def test_structured_square_is_one_block():
    P, Q, I = _grid([(i, j) for i in range(3) for j in range(3)])
    r = base_complex(P, Q, {I[c] for c in [(0, 0), (3, 0), (3, 3), (0, 3)]})
    assert r["blocks"] == 1 and r["nonrect"] == 0


def test_l_shape_concave_corner_cuts_three_blocks():
    cells = [(i, j) for i in range(4) for j in range(4) if not (i >= 2 and j >= 2)]
    P, Q, I = _grid(cells)
    corners = {I[c] for c in [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]}
    assert base_complex(P, Q, corners)["blocks"] == 3
    mixed = [q[::-1] if k % 2 else q for k, q in enumerate(Q)]      # orientation must not matter
    assert base_complex(P, mixed, corners)["blocks"] == 3


def test_valence_three_centre_emits_three_separatrices():
    P = np.array([(0, 0), (2, 0), (1, 1.7), (1, 0), (1.5, .85), (.5, .85), (1, .57)])
    Q = [[0, 3, 6, 5], [3, 1, 4, 6], [6, 4, 2, 5]]
    r = base_complex(P, Q, {0, 1, 2})
    assert r["blocks"] == 3 and r["nonrect"] == 0 and r["sources"][6] == "valence3"
    assert len(r["separatrices"]) == 3 + 0      # corners of valence 2 emit nothing


def test_refinement_invariance_synthetic():
    cells = [(i, j) for i in range(4) for j in range(4) if not (i >= 2 and j >= 2)]
    P, Q, I = _grid(cells)
    corner_xy = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
    P2, Q2 = _refine(P, Q)
    corners2 = {int(np.argmin(np.linalg.norm(P2 - np.array(c), axis=1))) for c in corner_xy}
    assert base_complex(P2, Q2, corners2)["blocks"] == 3


# a re-run's output if there is one, else the paper's records shipped in records/
_ROOT = "out" if os.path.isdir("out/procedure/released/seed0-meshes") else "records"
MESHES = f"{_ROOT}/procedure/released/seed0-meshes"
DOMAINS = f"{_ROOT}/cad2024/domains.json"


@pytest.mark.skipif(not (os.path.isdir(MESHES) and os.path.exists(DOMAINS)),
                    reason="needs the released agent's saved meshes and the exported domains")
def test_refinement_invariance_on_paper_meshes():
    from utilities.block_count import corner_nodes
    domains = {(d["suite"], d["draw"]): d for d in json.load(open(DOMAINS))}
    checked = 0
    for key, dom in list(domains.items())[::8]:
        path = os.path.join(MESHES, "%s.draw%03d.pkl" % key)
        if not glob.glob(path):
            continue
        m = pickle.load(open(path, "rb"))
        b0 = base_complex(m["nodes"], m["elements"], corner_nodes(m["nodes"], dom))["blocks"]
        P, Q = _refine(m["nodes"], m["elements"])
        P2, Q2 = _refine(P, Q)
        assert b0 == base_complex(P, Q, corner_nodes(P, dom))["blocks"]
        assert b0 == base_complex(P2, Q2, corner_nodes(P2, dom))["blocks"]
        checked += 1
    assert checked >= 10
