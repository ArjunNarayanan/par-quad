"""Export the paper's straight-sided evaluation domains for the agent of Narayanan et al. (2024).

Run from the repository root:
    venv/bin/python utilities/cad2024/export_geo2d.py -out out/cad2024/domains.json

Same domains as the paper: `score_parallel.kept_draws` reproduces the scorer's draw
sequence (seed 7). Loops are in the bridge's normalised frame (centre of the outer
loop, scaled to [-1, 1]), the frame `compare_gmsh.domain_corner_wants(normalize=True)`
keys on, so the meshes that come back can be scored with `score_mesh` unchanged.
Corner angles are on the MATERIAL side (360 minus the hole's own interior angle on a
hole), which is what the 2024 desired-degree rule `max(round(theta/90 + 1), 2)` reads.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.getcwd())


def interior_point(poly):
    """A point strictly inside a simple polygon (scanline between two vertex heights)."""
    ys = np.unique(poly[:, 1])
    y = 0.5 * (ys[0] + ys[1])
    xs = []
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 <= y < y2) or (y2 <= y < y1):
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    xs.sort()
    return [0.5 * (xs[0] + xs[1]), y]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-out", required=True)
    p.add_argument("-suites", default="straight,straight-holes,polycube,polycube-holes")
    p.add_argument("-n", default=24, type=int)
    p.add_argument("-seed", default=7, type=int)
    p.add_argument("-limit", default=0, type=int, help="first k domains per suite (0 = all)")
    args = p.parse_args()

    from src.geo2d_bridge import _interior_angles, geometry_loops, make_initializer
    from utilities.score_parallel import kept_draws
    from utilities.score_quality_objective import MIN_CORNERS, SUITES

    out = []
    for suite in args.suites.split(","):
        draws = kept_draws(suite, args.n, args.seed, 0.0)
        if args.limit:
            draws = draws[:args.limit]
        options = dict(SUITES[suite])
        options.setdefault("max_corners", 24)
        options.setdefault("min_corners", MIN_CORNERS)
        source = make_initializer(seed=args.seed, **options)
        draw = -1
        while draw < max(draws):
            draw += 1
            try:
                source()
            except Exception:
                continue
            if draw not in draws:
                continue
            geometry = source.last_geometry
            outer, holes = geometry_loops(geometry, drop_collinear=True)
            centre = outer.mean(axis=0)
            scale = max(float(np.abs(outer - centre).max()), 1e-9)
            outer = (outer - centre) / scale
            holes = [(h - centre) / scale for h in holes]
            out.append(dict(
                suite=suite, draw=draw,
                outer=outer.tolist(), outer_angles=_interior_angles(outer).tolist(),
                holes=[h.tolist() for h in holes],
                hole_angles=[(360.0 - _interior_angles(h)).tolist() for h in holes],
                hole_points=[interior_point(h) for h in holes],
            ))
        print(f"{suite}: {sum(d['suite'] == suite for d in out)} domains", flush=True)
    json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
