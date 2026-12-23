"""Block counts (base-complex patches) on the 96 in-distribution domains for the
paper's agent, the 2024 agent and Gmsh quasi-structured.

    venv/bin/python utilities/block_count.py -domains out/cad2024/domains.json \
        -ours out/procedure/released/seed0-meshes -sq2024 out/cad2024/full_out.json \
        -sq2024_scored out/cad2024/full_scored.json -gmsh out/blocks/gmsh_qs.json \
        -out out/blocks/blocks.json

Tracer: `src/separatrix.py`. Domains: `utilities/cad2024/export_geo2d.py`; 2024 agent: its
meshes and their scores in the records (`utilities/cad2024/README.md`); Gmsh:
`utilities/gmsh_qs_matched.py`.

Ours: the paper procedure's selected seed-0 mesh. 2024 agent: per domain, the
initial-mesh setting a user would keep (usable first, then fewest excess over
par, then quality), and every setting on its own in the summary. Gmsh: the
quasi-structured mesh closest to our element count.
"""
import argparse
import json
import os
import pickle
import statistics
import sys

import numpy as np

sys.path.append(os.getcwd())
from src.separatrix import base_complex  # noqa: E402


def corner_nodes(nodes, dom, tol=1e-6):
    pts = np.array(dom["outer"] + [p for h in dom["holes"] for p in h], float)
    nodes = np.asarray(nodes, float)
    d = np.linalg.norm(nodes[:, None, :] - pts[None, :, :], axis=2)
    hit = np.argmin(d, axis=0)
    assert d[hit, range(len(pts))].max() < tol, "a domain corner has no mesh node"
    return set(int(h) for h in hit)


def irregularity(r, wants):
    """Paper irregularity from the tracer's valences, given per-node wants."""
    return sum(min(abs(r["valence"][v] - w) for w in wants[v]) for v in r["valence"])


def used_quads(quads):
    return [list(q) for q in quads if len(q) == 4]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-domains", required=True)
    p.add_argument("-ours", required=True)
    p.add_argument("-sq2024", required=True)
    p.add_argument("-sq2024_scored", required=True)
    p.add_argument("-gmsh", default=None)
    p.add_argument("-out", required=True)
    args = p.parse_args()

    domains = json.load(open(args.domains))
    sq_runs = {(r["suite"], r["draw"], r["setting"]): r for r in json.load(open(args.sq2024))}
    sq_scored = {(r["suite"], r["draw"], r["setting"]): r for r in json.load(open(args.sq2024_scored))}
    settings = list(dict.fromkeys(k[2] for k in sq_runs))
    gmsh = {(r["suite"], r["draw"]): r for r in json.load(open(args.gmsh))} if args.gmsh else {}

    rows = []
    for dom in domains:
        key = (dom["suite"], dom["draw"])
        row = dict(suite=dom["suite"], draw=dom["draw"], corners=len(dom["outer"]) + sum(map(len, dom["holes"])),
                   holes=len(dom["holes"]))
        # ours
        m = pickle.load(open(os.path.join(args.ours, "%s.draw%03d.pkl" % key), "rb"))
        r = base_complex(m["nodes"], m["elements"], corner_nodes(m["nodes"], dom))
        wants = {v["node"]: v["wants"] for v in m["vertices"]}
        assert irregularity(r, wants) == m["record"]["irregular"], ("irregularity mismatch", key)
        row["ours"] = dict(elements=len(m["elements"]), blocks=r["blocks"], nonrect=r["nonrect"],
                           cycles=r["cycles"], excess=m["record"]["excess"], par=m["record"]["par"],
                           quality=m["record"]["quality"], separatrices=len(r["separatrices"]))
        # 2024 agent, each setting
        per = {}
        for s in settings:
            run, sc = sq_runs.get(key + (s,)), sq_scored.get(key + (s,))
            if run is None or "error" in run or sc is None or "error" in sc:
                continue
            q = used_quads(run["quads"])
            if len(q) != len(run["quads"]):
                continue
            rr = base_complex(run["nodes"], q, corner_nodes(run["nodes"], dom))
            per[s] = dict(elements=len(q), blocks=rr["blocks"], nonrect=rr["nonrect"], cycles=rr["cycles"],
                          excess=sc["excess"], quality=sc["quality"], usable=sc["usable"],
                          separatrices=len(rr["separatrices"]))
        row["sq2024_settings"] = per
        if per:
            pick = min(per, key=lambda s: (not per[s]["usable"], per[s]["excess"], -per[s]["quality"]))
            row["sq2024"] = dict(per[pick], setting=pick)
        # gmsh
        g = gmsh.get(key)
        if g and "error" not in g and g.get("all_quad"):
            rg = base_complex(g["nodes"], used_quads(g["quads"]), corner_nodes(g["nodes"], dom))
            row["gmsh"] = dict(elements=g["elements"], blocks=rg["blocks"], nonrect=rg["nonrect"],
                               cycles=rg["cycles"], excess=g["excess_over_par"], quality=g["min_quality"],
                               separatrices=len(rg["separatrices"]))
        rows.append(row)

    json.dump(rows, open(args.out, "w"), indent=1)

    def summary(name, get):
        vals = [get(x) for x in rows]
        vals = [v for v in vals if v]
        if not vals:
            return
        b = [v["blocks"] for v in vals]
        e = [v["elements"] for v in vals]
        print(f"{name:22s} n {len(vals):3d}  blocks median {statistics.median(b):5.1f} mean {statistics.mean(b):6.1f} "
              f"max {max(b):4d} | elements median {statistics.median(e):5.1f} | blocks/element "
              f"{statistics.median(x / y for x, y in zip(b, e)):.2f} | non-rect patches {sum(v['nonrect'] for v in vals)} "
              f"cycles {sum(v['cycles'] for v in vals)}")

    summary("ours", lambda x: x["ours"])
    summary("2024 agent (picked)", lambda x: x.get("sq2024"))
    for s in settings:
        summary(f"2024 agent {s}", lambda x, s=s: x["sq2024_settings"].get(s))
    summary("gmsh quasi-structured", lambda x: x.get("gmsh"))
    for other in ("sq2024", "gmsh"):
        pairs = [(x["ours"]["blocks"], x[other]["blocks"]) for x in rows if other in x]
        if pairs:
            print(f"ours vs {other}: fewer blocks on {sum(a < b for a, b in pairs)}, tied {sum(a == b for a, b in pairs)}, "
                  f"more on {sum(a > b for a, b in pairs)} (of {len(pairs)})")


if __name__ == "__main__":
    main()
