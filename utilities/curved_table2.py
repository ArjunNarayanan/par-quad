"""Paper Table 2 (curved boundaries, 8-24 corners) from the procedure's archived seed-0 meshes.

Step 1, the agent: tangent and chord quality for every selected mesh, written in the record
format `gmsh_curved_regularity.py` reads, so Gmsh can be searched to the same element counts.

    venv/bin/python utilities/curved_table2.py agent -run out/procedure/curved-budget-nomask-sum-v1 \
        -label nomask-sum

Step 2, Gmsh at those counts (one element-count target, as in the paper):

    venv/bin/python utilities/gmsh_curved_regularity.py -suite curved -agent out/table2/nomask-sum.curved.json \
        -key agent -scales 1 -variants blossom,frontal-quad,quasi-structured,blossom-full \
        -out out/table2/gmsh.nomask-sum.curved.json

Step 3, the table rows (both suites pooled, as Table 2 reports them):

    venv/bin/python utilities/curved_table2.py table -label nomask-sum [-extra released]

The archived meshes are in the env's normalised frame (x in [-1, 1]); they are mapped back to the
generator's frame by the scale and shift that carry the domain's corners onto the geometry's,
which is checked per domain. The tangent value then reproduces the scorer's stored quality, the
check that the right geometry and frame are in use.
"""
import argparse
import glob
import json
import os
import pickle
import statistics
import sys

import numpy as np

sys.path.append(os.getcwd())

SUITES = ["curved", "curved-holes"]
VARIANTS = ["blossom", "frontal-quad", "quasi-structured", "blossom-full"]
BAR = 0.3


def to_geometry_frame(nodes, graph, geometry):
    corners = np.vstack([np.asarray(loop.points, float) for loop in geometry.loops])
    mine = np.array([graph.vertex_coordinate(v) for v in graph.vertex_list(tag=False)
                     if graph.is_user_defined_vertex(v)], float)
    scale = (corners.max(0) - corners.min(0)).max() / (mine.max(0) - mine.min(0)).max()
    shift = corners.min(0) - scale * mine.min(0)
    mapped = scale * mine + shift
    error = max(float(np.min(np.linalg.norm(mapped - c, axis=1))) for c in corners)
    return scale * np.asarray(nodes, float) + shift, error


def agent_step(args):
    from utilities.curved_surgery_eval import suite_domains
    from utilities.gmsh_curved_regularity import tangent_quality
    os.makedirs(args.out, exist_ok=True)
    for suite in args.suites.split(","):
        domains = {d[0]: d for d in suite_domains(suite, 48, 7, 45.0, with_geometry=True)}
        meshes = {}
        for path in glob.glob(os.path.join(args.run, f"seed{args.seed}-meshes", f"{suite}.draw*.pkl")):
            mesh = pickle.load(open(path, "rb"))
            meshes[mesh["record"]["draw"]] = mesh
        scored = os.path.join(args.run, f"seed{args.seed}.{suite}.json")
        # a seed whose job was cut into chunks has no single score file; every saved mesh
        # carries the scorer's record for that domain, so read the records from the meshes
        recs = (json.load(open(scored))["suites"][suite]["domains"] if os.path.exists(scored)
                else [meshes[d]["record"] for d in sorted(meshes)])
        records = []
        worst = 0.0
        for rec in recs:
            draw = rec["draw"]
            mesh = meshes[draw]
            _, graph, _, geometry = domains[draw]
            nodes, error = to_geometry_frame(mesh["nodes"], graph, geometry)
            if error > 1e-9:
                raise SystemExit(f"{suite} draw {draw}: corners do not map onto the geometry ({error:.1e})")
            tangent, chord, _ = tangent_quality(nodes, mesh["elements"], geometry, untangle=False)
            worst = max(worst, abs(tangent - rec["quality"]))
            records.append(dict(draw=draw, par=rec["par"], face=rec["face"], excess=rec["excess"],
                                agent=dict(faces=rec["elements"], irr=rec["irregular"], vertices=rec["vertices"],
                                           q=tangent, chord=chord)))
        path = os.path.join(args.out, f"{args.label}.{suite}.json")
        json.dump(dict(args=dict(n=48, densify=45.0, run=args.run, seed=args.seed), records=records), open(path, "w"), indent=1)
        print(f"{path}: {len(records)} domains; largest |tangent - stored quality| {worst:.2e}")


def outcome(a_ok, a_v, g_ok, g_v):
    if a_ok and not g_ok:
        return "w"
    if g_ok and not a_ok:
        return "l"
    if not (a_ok or g_ok):
        return "t"
    return "t" if abs(a_v - g_v) < 1e-12 else ("w" if a_v > g_v else "l")


def rate(results):
    w, l = results.count("w"), results.count("l")
    return f"{100 * w / max(w + l, 1):.0f}% ({w}/{l}/{results.count('t')})"


def agent_row(label, out, suites=SUITES):
    recs = [r for s in suites for r in json.load(open(os.path.join(out, f"{label}.{s}.json")))["records"]]
    quad = [r for r in recs if r["face"] == 0]
    return dict(all_quad=len(quad), excess=statistics.median(r["excess"] for r in quad),
                at_par=sum(r["excess"] == 0 and r["agent"]["q"] >= 0.1 for r in quad),
                elements=statistics.mean(r["agent"]["faces"] for r in quad),
                tangent=sum(r["agent"]["q"] >= BAR for r in quad), chord=sum(r["agent"]["chord"] >= BAR for r in quad),
                by=dict(((s, r["draw"]), r) for s in suites
                        for r in json.load(open(os.path.join(out, f"{label}.{s}.json")))["records"]))


def table_step(args):
    groups = [[x] for x in args.suites.split(",")] if args.per_suite else [args.suites.split(",")]
    for suites in groups:
        print(f"\n{' + '.join(suites)}")
        table_block(args, suites)


def table_block(args, suites):
    ours = agent_row(args.label, args.out, suites)
    print(f"| method | all-quad | excess | at par | elem. | x ours | reg. win | usable tangent | usable chord | win tangent | win chord |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    gmsh = {s: json.load(open(os.path.join(args.out, f"gmsh.{args.label}.{s}.json")))["rows"] for s in suites}
    for name in VARIANTS:
        rows = [(s, r) for s in suites for r in gmsh[s]]
        got = [(s, r, r.get(name)) for s, r in rows]
        quad = [(s, r, g) for s, r, g in got if g and g["all_quad"]]
        reg, qt, qc = [], [], []
        for s, r, g in got:
            a = ours["by"][(s, r["draw"])]
            a_ok, g_ok = a["face"] == 0, bool(g and g["all_quad"])
            reg.append(outcome(a_ok, -a["excess"], g_ok, -(g["vertex_score"] - r["par"]) if g_ok else 0))
            qt.append(outcome(a_ok, a["agent"]["q"], g_ok, g["min_quality"] if g_ok else 0))
            qc.append(outcome(a_ok, a["agent"]["chord"], g_ok, g.get("chord_quality", float("nan")) if g_ok else 0))
        elements = statistics.mean(g["elements"] for _, _, g in quad) if quad else float("nan")
        excess = statistics.median(g["vertex_score"] - r["par"] for _, r, g in quad) if quad else float("nan")
        at_par = sum(g["vertex_score"] == r["par"] and g["min_quality"] >= 0.1 for _, r, g in quad)
        print(f"| Gmsh {name} | {len(quad)} | {excess:g} | {at_par} | {elements:.0f} | {elements / ours['elements']:.1f} | "
              f"{rate(reg)} | {sum(g['min_quality'] >= BAR for _, _, g in quad)} | "
              f"{sum(g.get('chord_quality', -1) >= BAR for _, _, g in quad)} | {rate(qt)} | {rate(qc)} |")
    for label in [args.label] + [x for x in args.extra.split(",") if x]:
        if not all(os.path.exists(os.path.join(args.out, f"{label}.{s}.json")) for s in suites):
            continue
        a = agent_row(label, args.out, suites)
        print(f"| {label} | {a['all_quad']} | {a['excess']:g} | {a['at_par']} | {a['elements']:.0f} | "
              f"{a['elements'] / ours['elements']:.1f} | | {a['tangent']} | {a['chord']} | | |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["agent", "table"])
    p.add_argument("-run", default="out/procedure/curved-budget-nomask-sum-v1")
    p.add_argument("-seed", default=0, type=int)
    p.add_argument("-suites", default=",".join(SUITES))
    p.add_argument("-per_suite", action="store_true", help="table: one block per suite instead of pooled")
    p.add_argument("-label", default="nomask-sum")
    p.add_argument("-extra", default="", help="table: further agent labels to list (comma-separated)")
    p.add_argument("-out", default="out/table2")
    args = p.parse_args()
    agent_step(args) if args.step == "agent" else table_step(args)


if __name__ == "__main__":
    main()
