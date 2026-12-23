"""Gmsh quasi-structured (Mesh.Algorithm 11) on the 96 domains, asked for the paper
agent's element count (seed-0 saved mesh) by the paper's own search
(`compare_gmsh.mesh_at_element_count`, closest count it can reach). Nodes are
mapped into the bridge's normalised frame so they overlay the other methods.

Run from the repository root:
    venv/bin/python utilities/gmsh_qs_matched.py -domains out/cad2024/domains.json \
        -ours out/procedure/released/seed0-meshes -out out/blocks/gmsh_qs.json
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.append(os.getcwd())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-domains", required=True)
    p.add_argument("-ours", required=True)
    p.add_argument("-out", required=True)
    p.add_argument("-seed", default=7, type=int)
    args = p.parse_args()

    from src.geo2d_bridge import geometry_loops, make_initializer
    from utilities.compare_gmsh import VARIANTS, domain_corner_wants, mesh_at_element_count, score_mesh
    from utilities.score_quality_objective import MIN_CORNERS, SUITES

    domains = json.load(open(args.domains))
    out = []
    for suite in dict.fromkeys(d["suite"] for d in domains):
        draws = {d["draw"] for d in domains if d["suite"] == suite}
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
            ours = pickle.load(open(os.path.join(args.ours, f"{suite}.draw{draw:03d}.pkl"), "rb"))
            target, par = len(ours["elements"]), ours["record"]["par"]
            rec = dict(suite=suite, draw=draw, target=target, par=par)
            t0 = time.time()
            try:
                found = mesh_at_element_count(geometry, target, VARIANTS["quasi-structured"])
                if found is None:
                    raise RuntimeError("no mesh")
                count, lc, nodes, elements = found
                wants, tol = domain_corner_wants(geometry)
                s = score_mesh(nodes, elements, wants, tol, par)
                outer, _ = geometry_loops(geometry, drop_collinear=True)
                centre = outer.mean(axis=0)
                scale = max(float(np.abs(outer - centre).max()), 1e-9)
                rec.update(lc=lc, nodes=((np.asarray(nodes) - centre) / scale).tolist(),
                           quads=[list(map(int, e)) for e in elements], **s)
            except Exception as err:
                rec["error"] = repr(err)[:200]
            rec["seconds"] = time.time() - t0
            print(f"{suite:15s} draw {draw:3d} target {target:3d} -> "
                  f"{rec.get('elements', 'ERR')}  excess {rec.get('excess_over_par')}  "
                  f"{rec['seconds']:.1f}s", flush=True)
            out.append(rec)
    json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
