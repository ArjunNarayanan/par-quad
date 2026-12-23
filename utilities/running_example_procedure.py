"""Render a running example of the whole evaluation procedure from a procedure trace
(utilities/procedure_trace.py): construction through non-quadrilateral states, one move before
and after its Laplace sweeps, the best attempt after untangling with its worst corner, the
repair move with the vertex it inserts, and the final mesh.

    venv/bin/python utilities/running_example_procedure.py \
        -trace out/running-example/polycube.draw004.seed20.trace.pkl -out <pdf>

A full trace holds every state of every attempt (hundreds of MB on a curved domain).
`-save_slim <pkl>` also writes the few states the chosen panels draw, which render the
same figure; the paper's figure ships that way in the records.
"""
import argparse
import os
import pickle
import sys
import tempfile

import numpy as np

sys.path.append(os.getcwd())

DOT = "#2e3440"
WORST = "#bf616a"
NEW = "#d08770"


def pick_smoothing_move(states):
    """The move whose Laplace sweeps move a vertex furthest, among states that still have
    non-quadrilateral faces (so the panel also shows construction)."""
    best = None
    for k, st in enumerate(states):
        if st is None or st["pre"] is None or all(len(e) == 4 for e in st["post"]["elements"]):
            continue
        d = float(np.linalg.norm(st["pre"]["nodes"] - st["post"]["nodes"], axis=1).max())
        if best is None or d > best[0]:
            best = (d, k)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-trace", required=True)
    p.add_argument("-move", default=None, type=int, help="the construction move to show (default: largest smoothing)")
    p.add_argument("-panels", default="boundary,attempt:auto:pre,attempt:auto:post,selected,repair,final",
                   help="comma list: boundary | attempt:<k|auto>[:pre|post] | selected[:pre|post] | repair[:<n>] | "
                        "cont:<k>[:pre|post] (the winning repair continuation) | final")
    p.add_argument("-rows", default=1, type=int)
    p.add_argument("-hspace", default=0.25, type=float)
    p.add_argument("-bar", default=0.3, type=float)
    p.add_argument("-scale", default=0.6, type=float)
    p.add_argument("-width", default=7.0, type=float)
    p.add_argument("-height", default=1.45, type=float)
    p.add_argument("-out", required=True)
    p.add_argument("-save_slim", default=None, help="also write a trace holding only what these panels draw")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utilities.paper_figure import MUTED, _domain_arcs, _draw, _style
    _style()
    t = pickle.load(open(args.trace, "rb"))
    sel = t["selected"]
    attempt = t["attempt"][sel["where"][0]]
    if args.move is None:
        found = pick_smoothing_move(attempt)
        move = found[1] if found else len(attempt) // 2
    else:
        move = args.move
    cand = [c for c in t["candidates"] if c["where"] == sel["where"]][0]
    repair = t["repairs"][0] if t.get("repairs") else None
    arcs = _domain_arcs(tempfile.gettempdir(), t["suite"], t["draw"], t["seed"]) if t["suite"].startswith("curved") else ()

    # The trace's degree targets for candidates can come from a stale table (vertex ids are
    # reused across attempts); the final mesh descends from the selected one by insertions
    # only, so its targets are the right ones for every vertex the two share.
    final_wants = {v["vertex"]: v["wants"] for v in t["final"]["mesh"]["vertices"]}
    for snap in (cand["before"], cand["after"]):
        if snap is not None and all(len(e) == 4 for e in snap["elements"]):
            for v in snap["vertices"]:
                v["wants"] = final_wants.get(v["vertex"], v["wants"])
    cont = (t["repair1"][repair["winner"][0]] if repair and repair.get("winner") and t.get("repair1")
            else None)
    panels = []
    for token in args.panels.split(","):
        part = token.split(":")
        kind = part[0]
        if kind == "boundary":
            panels.append(("boundary", attempt[0]["post"], {}))
        elif kind in ("attempt", "cont"):
            states = attempt if kind == "attempt" else cont
            k = move if (kind == "attempt" and part[1] == "auto") else int(part[1])
            when = part[2] if len(part) > 2 else "post"
            mesh = states[k]["pre"] if when == "pre" and states[k]["pre"] is not None else states[k]["post"]
            prefix = f"move {k}" if kind == "attempt" else f"continuation {k}"
            label = prefix + {"pre": ", pre-sweep", "post": ", post-sweep" if len(part) > 2 else ""}[when]
            panels.append((label, mesh, dict(dots=True)))
        elif kind == "selected" and len(part) > 1 and part[1] == "pre":
            q0 = min(cand["before"]["face_quality"])
            panels.append((f"before untangling, $q$ = {q0:.2f}", cand["before"], dict(dots=True)))
        elif kind == "selected":
            label = "after untangling" if len(part) > 1 and part[1] == "post" else "best of 5"
            panels.append((f"{label}, $q$ = {sel['q']:.2f}", cand["after"], dict(dots=True, worst=repair)))
        elif kind == "repair":
            n = int(part[1]) if len(part) > 1 else 1
            r = t["repairs"][n - 1]
            label = "repair move" if len(t["repairs"]) == 1 else f"repair move {n}"
            panels.append((label, r["after_move"], dict(dots=True, new=r)))
        elif kind == "final":
            panels.append((f"final, $q$ = {t['final']['q']:.2f}", t["final"]["mesh"], dict(dots=True)))

    if args.save_slim:
        # the selected attempt keeps only the states drawn (its start and the construction
        # move); the winning continuation only if a cont panel draws it
        drawn = {0, move} | {int(tok.split(":")[1]) for tok in args.panels.split(",")
                             if tok.startswith("attempt:") and tok.split(":")[1] != "auto"}
        slim = {k: v for k, v in t.items() if k not in ("attempt", "candidates", "repair1")}
        where = sel["where"][0]
        slim["attempt"] = [[] for _ in t["attempt"]]
        slim["attempt"][where] = [st if i in drawn else None for i, st in enumerate(attempt)]
        slim["candidates"] = [cand]
        if any(tok.startswith("cont:") for tok in args.panels.split(",")) and cont is not None:
            slim["repair1"] = {repair["winner"][0]: cont}
        pickle.dump(slim, open(args.save_slim, "wb"))
        print("wrote", args.save_slim)

    points = np.vstack([m["nodes"] for _, m, _ in panels])
    low, high = points.min(axis=0), points.max(axis=0)
    pad = 0.07 * float((high - low).max())
    cols = -(-len(panels) // args.rows)
    figure, axes = plt.subplots(args.rows, cols, figsize=(args.width, args.height * args.rows),
                                gridspec_kw=dict(wspace=0.05, hspace=args.hspace), squeeze=False)
    axes = list(axes.ravel())
    for axis in axes[len(panels):]:
        axis.axis("off")
    for axis, (label, mesh, extra) in zip(axes, panels):
        _draw(axis, mesh, args.bar, args.scale, arcs=arcs)
        nodes = np.asarray(mesh["nodes"], float)
        if extra.get("dots"):
            axis.scatter(nodes[:, 0], nodes[:, 1], s=2.2, color=DOT, zorder=5, linewidths=0)
        if extra.get("worst"):
            r = extra["worst"]
            i = cand["after"]["index"].get(r["worst_vertex"])
            if i is not None:
                axis.scatter([nodes[i, 0]], [nodes[i, 1]], s=40, facecolor="none", edgecolor=WORST, linewidth=0.9, zorder=8)
        if extra.get("new"):
            r = extra["new"]
            for v in r["new_vertices"]:
                i = mesh["index"].get(v)
                if i is not None:
                    axis.scatter([nodes[i, 0]], [nodes[i, 1]], s=40, facecolor="none", edgecolor=NEW, linewidth=0.9, zorder=8)
                    axis.scatter([nodes[i, 0]], [nodes[i, 1]], s=7, color=NEW, zorder=9, linewidths=0)
        axis.set_xlim(low[0] - pad, high[0] + pad)
        axis.set_ylim(low[1] - pad, high[1] + pad)
        for side in axis.spines.values():
            side.set_visible(False)
        axis.set_xlabel(label, fontsize=6.5, color=MUTED, labelpad=1.5)
    figure.savefig(args.out, bbox_inches="tight", pad_inches=0.01)
    figure.savefig(os.path.splitext(args.out)[0] + ".png", bbox_inches="tight", pad_inches=0.01, dpi=220)
    print(args.out, "move", move)


if __name__ == "__main__":
    main()
