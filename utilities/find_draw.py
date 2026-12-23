"""List the kept draws of a scorer suite with their corner counts and bounding boxes, and
save a contact sheet, to identify which draw a figure or video shows.

    venv/bin/python utilities/find_draw.py -suite curved -n 24 -densify 45 -out out/running-example/draws.png
"""
import argparse
import os
import sys

import numpy as np

sys.path.append(os.getcwd())


def kept_draws(suite, n, seed, densify):
    from src.geo2d_bridge import make_initializer
    from utilities.score_quality_objective import (MAX_EDGE_RATIO, MIN_CORNERS, SUITES,
                                                   boundary_edge_ratio)
    options = dict(SUITES[suite])
    capped = "min_corners" in options
    options.setdefault("max_corners", 24)
    options.setdefault("min_corners", MIN_CORNERS)
    source = make_initializer(seed=seed, densify_sweep=densify or None, **options)
    index, kept = -1, 0
    while kept < n and index < 40 * n:
        index += 1
        try:
            graph, desired = source()
        except Exception:
            continue
        if capped and boundary_edge_ratio(graph) > MAX_EDGE_RATIO:
            continue
        kept += 1
        yield index, graph, desired


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-suite", default="curved")
    p.add_argument("-n", default=24, type=int)
    p.add_argument("-seed", default=7, type=int)
    p.add_argument("-densify", default=45.0, type=float)
    p.add_argument("-out", required=True)
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    draws = list(kept_draws(args.suite, args.n, args.seed, args.densify))
    cols = 6
    rows = -(-len(draws) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (index, graph, desired) in zip(np.ravel(axes), draws):
        pts = np.asarray([graph.vertex_coordinate(v) for v in graph.vertex_list()], float)
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=2, color="k")
        ax.set_aspect("equal")
        ax.set_title(f"draw {index}: {len(desired)} pts", fontsize=8)
        print(index, len(desired), np.ptp(pts, axis=0).round(2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110)


if __name__ == "__main__":
    main()
