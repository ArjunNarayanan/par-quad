"""The paper's curved gallery from the curved-trained agent's seed-0 procedure meshes, and Gmsh.

    venv/bin/python utilities/curved_agent_gallery.py -out out/figure-curved-agent
    venv/bin/python utilities/paper_figure.py render -meshes out/figure-curved-agent -rows <ROWS> -out <pdf>

For each curved suite, picks one domain by the gallery rule of `surgery_gallery.py` (closest to the
suite's medians of corner count, element count and minimum tangent quality, among domains with at
least one arc whose mesh is usable), maps the archived mesh from the env's normalised frame into
`paper_figure`'s frame, adds per-element chord quality, and meshes the same domain with Gmsh
blossom and quasi-structured at the agent's element count (`surgery_gallery.gmsh_tangent`).
`-rows suite:draw,...` skips the selection and converts the given domains (e.g. Figure 1's row).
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

# the paper's runs (utilities/paper_procedure.sh and paper_procedure_transfer.sh, every repair
# continuation capped at 50 moves)
RUNS = {"curved": "out/procedure/curved-budget-nomask-sum-v1",
        "curved-holes": "out/procedure/curved-budget-nomask-sum-v1",
        "curved-transfer": "out/procedure-transfer/curved-budget-nomask-sum-v1",
        "curved-holes-transfer": "out/procedure-transfer/curved-budget-nomask-sum-v1"}
COUNTS = {"curved": 48, "curved-holes": 48, "curved-transfer": 48, "curved-holes-transfer": 48}


def convert(suite, draw, domains, seed=0):
    from src.geo2d_bridge import import_geo2d
    from utilities.curved_report import normalizer
    from utilities.curved_table2 import to_geometry_frame
    mesh = pickle.load(open(os.path.join(RUNS[suite], f"seed{seed}-meshes", f"{suite}.draw{draw:03d}.pkl"), "rb"))
    _, graph, _, geometry = domains[draw]
    nodes, error = to_geometry_frame(mesh["nodes"], graph, geometry)
    if error > 1e-9:
        raise SystemExit(f"{suite} draw {draw}: corners do not map onto the geometry ({error:.1e})")
    rec = mesh["record"]
    assert abs(min(mesh["face_quality"]) - rec["quality"]) < 1e-9, (suite, draw)
    chord = [float(v) for v in np.asarray(import_geo2d().Mesh(nodes, [list(e) for e in mesh["elements"]]).quality(), float)]
    centre, scale = normalizer(geometry)
    out = dict(mesh)
    out["nodes"] = (nodes - centre) / scale
    out["face_quality_chord"] = chord
    out["suite"] = suite
    return out, geometry


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-out", required=True)
    p.add_argument("-suites", default=",".join(RUNS))
    p.add_argument("-rows", default="", help="suite:draw,... to convert instead of selecting")
    p.add_argument("-bar", default=0.3, type=float)
    args = p.parse_args()
    from utilities.curved_surgery_eval import suite_domains
    from utilities.surgery_gallery import gmsh_tangent
    os.makedirs(args.out, exist_ok=True)
    wanted = [(s, int(d)) for s, d in (x.split(":") for x in args.rows.split(",") if x)]
    rows = []
    for suite in ([s for s, _ in wanted] if wanted else args.suites.split(",")):
        domains = {d[0]: d for d in suite_domains(suite, COUNTS[suite], 7, 45.0, with_geometry=True)}
        if wanted:
            order = [d for s, d in wanted if s == suite]
        else:
            recs = [pickle.load(open(f, "rb"))["record"] for f in
                    glob.glob(os.path.join(RUNS[suite], "seed0-meshes", f"{suite}.draw*.pkl"))]
            recs = [r for r in recs if r["face"] == 0]
            med = [statistics.median(r[k] for r in recs) for k in ("corners", "elements", "quality")]
            order = [r["draw"] for r in sorted(recs, key=lambda r: sum(
                abs(r[k] - m) / max(abs(m), 1e-9) for k, m in zip(("corners", "elements", "quality"), med)))
                if r["quality"] >= args.bar]
        for draw in order:
            geometry = domains[draw][3]
            if not wanted and not any(any(loop.is_arc()) for loop in geometry.loops):
                continue
            agent, geometry = convert(suite, draw, domains)
            base = os.path.join(args.out, f"{suite}.draw{draw:03d}")
            pickle.dump(agent, open(base + ".pkl", "wb"))
            note = []
            for variant in ("blossom", "quasi-structured"):
                gm = gmsh_tangent(geometry, agent["record"]["elements"], agent, variant)
                if gm is not None:
                    gm["par"], gm["corners"] = agent["record"]["par"], agent["record"]["corners"]
                    note.append(f"{variant} {len(gm['elements'])}e q {min(gm['face_quality']):+.2f}")
                pickle.dump(gm, open(f"{base}.{variant}.pkl", "wb"))
            r = agent["record"]
            print(f"{suite}: draw {draw} corners {r['corners']} agent {r['elements']}e irr {r['irregular']} "
                  f"(par {r['par']}, excess {r['excess']}) q {r['quality']:+.2f} chord "
                  f"{min(agent['face_quality_chord']):+.2f} | " + "; ".join(note), flush=True)
            rows.append(f"{suite}:{draw}")
            if not wanted:
                break
    print("ROWS", ",".join(rows))


if __name__ == "__main__":
    main()
