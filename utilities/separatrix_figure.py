"""Separatrices and blocks for five representative domains: ours | 2024 agent | Gmsh QS.

    venv/bin/python utilities/separatrix_figure.py -domains out/cad2024/domains.json \
        -ours out/procedure/released/seed0-meshes -sq2024 out/cad2024/full_out.json \
        -blocks out/blocks/blocks.json -gmsh out/blocks/gmsh_qs.json \
        -out out/figures/fig-separatrices.pdf

Each mesh is drawn with the geometry its own pipeline ships (ours after the paper
procedure's untangler, the 2024 agent after its own smoothing, Gmsh as emitted);
blocks and irregularity depend on topology only.

Domains are chosen by a rule that ignores every method's result: in each of the
four suites, the domain with the median corner count (lowest draw on a tie),
plus the domain at the 90th percentile of corner count over all 96.
"""
import argparse
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.append(os.getcwd())          # run from the repository root
from src.separatrix import base_complex  # noqa: E402
from utilities.block_count import corner_nodes, used_quads  # noqa: E402

INK, INK2, EDGE = "#0b0b0b", "#52514e", "#b9b7af"
TINTS = ["#f3f1ea", "#e2dfd5", "#ece9df", "#d6d3c8"]          # neutral patch fills
VAL3, VAL5, BND = "#2a78d6", "#eb6834", "#1baf7a"            # categorical slots 1-3


def corner_wants(angle):
    r = angle / 90.0
    if abs(r - np.floor(r) - 0.5) <= 1e-6:
        return (max(int(np.floor(r)) + 1, 2), max(int(np.ceil(r)) + 1, 2))
    return (max(int(np.round(r)) + 1, 2),)


def wants_for(nodes, dom, r):
    pts = np.array(dom["outer"] + [p for h in dom["holes"] for p in h], float)
    angles = list(dom["outer_angles"]) + [a for h in dom["hole_angles"] for a in h]
    corners = {}
    for p, a in zip(pts, angles):
        corners[int(np.argmin(np.linalg.norm(np.asarray(nodes) - p, axis=1)))] = corner_wants(a)
    return {v: corners.get(v, (3,) if v in r["boundary"] else (4,)) for v in r["valence"]}


def colour_patches(quads, patch):
    """Greedy colouring so neighbouring patches get different tints."""
    edge_patch = {}
    adj = {}
    for f, q in enumerate(quads):
        for i in range(4):
            k = (min(q[i], q[(i + 1) % 4]), max(q[i], q[(i + 1) % 4]))
            if k in edge_patch and edge_patch[k] != patch[f]:
                adj.setdefault(patch[f], set()).add(edge_patch[k])
                adj.setdefault(edge_patch[k], set()).add(patch[f])
            edge_patch[k] = patch[f]
    colour = {}
    for p in sorted(set(patch), key=lambda p: -len(adj.get(p, ()))):
        used = {colour[n] for n in adj.get(p, ()) if n in colour}
        colour[p] = next(c for c in range(len(TINTS) + 8) if c not in used) % len(TINTS)
    return [TINTS[colour[p]] for p in patch]


def draw(ax, nodes, quads, dom, title):
    nodes = np.asarray(nodes, float)
    r = base_complex(nodes, quads, corner_nodes(nodes, dom))
    q = r["quads"]
    ax.add_collection(PolyCollection([nodes[f] for f in q], facecolors=colour_patches(q, r["patch"]),
                                     edgecolors=EDGE, linewidths=0.4))
    segs = [nodes[c] for c in r["separatrices"]]
    ax.add_collection(LineCollection(segs, colors=INK, linewidths=1.2, capstyle="round", joinstyle="round"))
    for loop in [dom["outer"]] + dom["holes"]:
        L = np.array(loop + loop[:1])
        ax.plot(L[:, 0], L[:, 1], color=INK, lw=1.2, solid_capstyle="round")
    wants = wants_for(nodes, dom, r)
    irr = [v for v in r["valence"] if min(abs(r["valence"][v] - w) for w in wants[v]) > 0]
    for v in irr:
        if v in r["boundary"]:
            c = BND
        else:
            c = VAL3 if r["valence"][v] < 4 else VAL5
        ax.plot(*nodes[v], "o", ms=4.5, mfc=c, mec="white", mew=0.8, zorder=5)
    excess = sum(min(abs(r["valence"][v] - w) for w in wants[v]) for v in r["valence"])
    if title:
        ax.set_title(title, fontsize=9, color=INK)
    ax.text(0.5, -0.03, f"{len(q)} elements · {r['blocks']} blocks · irregularity {excess}",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="top", ha="center")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    return r, excess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-domains", required=True)
    p.add_argument("-ours", required=True)
    p.add_argument("-sq2024", required=True)
    p.add_argument("-blocks", required=True)
    p.add_argument("-gmsh", required=True)
    p.add_argument("-out", required=True)
    args = p.parse_args()

    domains = {(d["suite"], d["draw"]): d for d in json.load(open(args.domains))}
    rows = {(x["suite"], x["draw"]): x for x in json.load(open(args.blocks))}
    sq = {(r["suite"], r["draw"], r["setting"]): r for r in json.load(open(args.sq2024))}
    gm = {(r["suite"], r["draw"]): r for r in json.load(open(args.gmsh))}

    ncorner = lambda k: rows[k]["corners"]
    picks = []
    for suite in ("straight", "straight-holes", "polycube", "polycube-holes"):
        keys = sorted((k for k in rows if k[0] == suite), key=lambda k: (ncorner(k), k[1]))
        picks.append(keys[(len(keys) - 1) // 2])
    allk = sorted(rows, key=lambda k: (ncorner(k), k[0], k[1]))
    p90 = allk[int(0.9 * (len(allk) - 1))]
    picks.append(p90 if p90 not in picks else allk[int(0.9 * (len(allk) - 1)) + 1])

    fig, axes = plt.subplots(len(picks), 3, figsize=(7.2, 1.95 * len(picks)))
    for i, key in enumerate(picks):
        dom, row = domains[key], rows[key]
        m = pickle.load(open(os.path.join(args.ours, "%s.draw%03d.pkl" % key), "rb"))
        family = {"straight": "chamfered", "straight-holes": "chamfered, holes",
                  "polycube": "rectilinear", "polycube-holes": "rectilinear, holes"}[key[0]]
        label = f"{family}, {row['corners']} corners"
        _, e0 = draw(axes[i, 0], m["nodes"], m["elements"], dom, "Ours" if i == 0 else "")
        axes[i, 0].text(-0.06, 0.5, label.replace(", ", ",\n", 1) if "holes" in label else label.replace(", ", "\n"),
                        transform=axes[i, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=7.5, color=INK2)
        run = sq[key + (row["sq2024"]["setting"],)]
        _, e1 = draw(axes[i, 1], run["nodes"], used_quads(run["quads"]), dom,
                     "Narayanan et al. (2024)" if i == 0 else "")
        g = gm[key]
        _, e2 = draw(axes[i, 2], g["nodes"], used_quads(g["quads"]), dom,
                     "Gmsh quasi-structured" if i == 0 else "")
        # the figure's irregularity must be the scorer's
        assert e0 == row["ours"]["par"] + row["ours"]["excess"], key
        assert e1 == row["ours"]["par"] + row["sq2024"]["excess"], key
        assert e2 == row["ours"]["par"] + row["gmsh"]["excess"], key
        ys = np.array(dom["outer"])[:, 1]
        for ax in axes[i]:
            ax.set_xlim(-1.08, 1.08)
            ax.set_ylim(ys.min() - 0.06, ys.max() + 0.06)
    handles = [Line2D([], [], color=INK, lw=1.5, label="separatrix / boundary"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=VAL3, mec="white", label="interior valence 3"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=VAL5, mec="white", label="interior valence ≥ 5"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=BND, mec="white", label="boundary vertex off its desired degree")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0.02, 0.03, 1, 1), h_pad=1.4, w_pad=0.6)
    fig.savefig(args.out, dpi=170, facecolor="white")
    if args.out.endswith(".pdf"):
        fig.savefig(args.out[:-4] + ".png", dpi=170, facecolor="white")
    print("picked", picks)


if __name__ == "__main__":
    main()
