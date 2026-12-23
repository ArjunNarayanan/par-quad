"""Score the 2024 agent's meshes on the paper's scoreboard.

Run from the repository root:
    venv/bin/python utilities/cad2024/score_sq.py -runs out/cad2024/full_out.json \
        -released out/procedure/released -out out/cad2024/full_scored.json

The meshes (`-runs`) are the 2024 agent's output on the domains of `export_geo2d.py`, one
entry per domain and start-mesh setting, with its nodes and quads in the normalised frame.

Element quality is measured on two geometries and the better one is kept: the 2024
agent's own smoothed output, and the same mesh after our interior untangler.
Topology (all-quad, excess) does not depend on the geometry.

Each mesh goes through `compare_gmsh.score_mesh` -- the function that scores Gmsh in the
paper: the same interior untangling, degree counted as incident edges, corner wants from
`domain_corner_wants` (tie-aware, normalised frame, so the corner coordinates the
exporter wrote match exactly), and par from the paper's own score files. The paper's
released agent is read from the same per-domain files (mean over rollout seeds) for the
side-by-side.
"""
import argparse
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.append(os.getcwd())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-runs", required=True)
    p.add_argument("-released", required=True)
    p.add_argument("-seed", default=7, type=int)
    p.add_argument("-bar", default=0.3, type=float)
    p.add_argument("-out", default=None)
    args = p.parse_args()

    from src.geo2d_bridge import make_initializer
    from utilities.compare_gmsh import domain_corner_wants, score_mesh
    from utilities.score_quality_objective import MIN_CORNERS, SUITES

    runs = json.load(open(args.runs))
    suites = sorted({r["suite"] for r in runs})

    # the released agent, per (suite, draw): every rollout seed's record
    released = defaultdict(list)
    for suite in suites:
        for path in sorted(glob.glob(os.path.join(args.released, f"seed[0-9].{suite}.json"))):
            for d in json.load(open(path))["suites"][suite]["domains"]:
                released[(suite, d["draw"])].append(d)

    # geometries, regenerated with the scorer's draw sequence
    wanted = defaultdict(set)
    for r in runs:
        wanted[r["suite"]].add(r["draw"])
    geometry = {}
    for suite, draws in wanted.items():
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
            if draw in draws:
                geometry[(suite, draw)] = source.last_geometry

    rows = []
    for r in runs:
        key = (r["suite"], r["draw"])
        ours = released.get(key, [])
        par = ours[0]["par"] if ours else None
        row = dict(suite=r["suite"], draw=r["draw"], setting=r["setting"], par=par,
                   sq_opt_score=r.get("opt_score"), sq_own_score=r.get("score"),
                   initial_elements=r.get("initial_elements"), seconds=r.get("seconds"))
        if "error" in r or par is None:
            row["error"] = r.get("error", "no released record for this draw")
            rows.append(row)
            continue
        wants, tol = domain_corner_wants(geometry[key], normalize=True)
        # quality on both geometries, keep the better: the 2024 agent's own smoothed
        # output, and that mesh after our interior untangler (what Gmsh gets)
        own = score_mesh(r["nodes"], r["quads"], wants, tol, par, untangle=False)
        s = score_mesh(r["nodes"], r["quads"], wants, tol, par, untangle=True)
        quality = max(own["min_quality"], s["min_quality"])
        row.update(all_quad=s["all_quad"], elements=s["elements"], excess=s["excess_over_par"],
                   quality=quality, quality_own=own["min_quality"], quality_untangled=s["min_quality"],
                   usable=int(s["all_quad"] and quality >= args.bar),
                   at_par=int(s["at_par"] and quality >= 0.1))
        row["released"] = dict(
            usable=statistics.mean(int(d["face"] == 0 and d["quality"] >= args.bar) for d in ours),
            at_par=statistics.mean(int(d["face"] == 0 and d["excess"] == 0 and d["quality"] >= 0.1) for d in ours),
            excess=statistics.median(d["excess"] for d in ours),
            elements=statistics.mean(d["elements"] for d in ours))
        rows.append(row)

    print(f"{'suite':15s} {'draw':>4s} {'setting':9s} {'par':>3s} {'s*':>3s} {'own':>3s} | "
          f"{'quad':>4s} {'elem':>4s} {'exc':>3s} {'q':>6s} {'par?':>4s} | released: exc elem at-par")
    for x in rows:
        if "error" in x:
            print(f"{x['suite']:15s} {x['draw']:4d} {x['setting']:9s} ERROR {x['error'][:80]}")
            continue
        rel = x["released"]
        print(f"{x['suite']:15s} {x['draw']:4d} {x['setting']:9s} {x['par']:3d} {x['sq_opt_score']:3d} "
              f"{x['sq_own_score']:3d} | {x['all_quad']:4d} {x['elements']:4d} {x['excess']:3d} "
              f"{x['quality']:+6.2f} {x['at_par']:4d} | {rel['excess']:5.1f} {rel['elements']:5.1f} {rel['at_par']:.2f}")

    # per-setting summary
    print()
    for setting in dict.fromkeys(x["setting"] for x in rows):
        ok = [x for x in rows if x["setting"] == setting and "error" not in x]
        quad = [x for x in ok if x["all_quad"]]
        print(f"{setting:9s} n {len(ok)}  all-quad {len(quad)}  usable {sum(x['usable'] for x in ok)}  "
              f"at par {sum(x['at_par'] for x in ok)}  excess(med) {statistics.median(x['excess'] for x in quad) if quad else float('nan')}  "
              f"elements(mean) {statistics.mean(x['elements'] for x in quad) if quad else float('nan'):.1f}  "
              f"own score = own optimum on {sum(x['sq_own_score'] == x['sq_opt_score'] for x in ok)}")
    ok_all = [x for x in rows if "error" not in x]
    print(f"geometry: own smoother better on {sum(x['quality_own'] > x['quality_untangled'] for x in ok_all)}, "
          f"untangler better on {sum(x['quality_untangled'] > x['quality_own'] for x in ok_all)}, "
          f"of {len(ok_all)} meshes; usable on own geometry only "
          f"{sum(x['all_quad'] and x['quality_own'] >= args.bar for x in ok_all)}, untangled only "
          f"{sum(x['all_quad'] and x['quality_untangled'] >= args.bar for x in ok_all)}, better of the two "
          f"{sum(x['usable'] for x in ok_all)}")
    ok = [x for x in rows if "error" not in x and x["setting"] == rows[0]["setting"]]
    print(f"released (same domains): usable {sum(x['released']['usable'] for x in ok):.1f}  "
          f"at par {sum(x['released']['at_par'] for x in ok):.1f}  "
          f"excess(med) {statistics.median(x['released']['excess'] for x in ok)}  "
          f"elements(mean) {statistics.mean(x['released']['elements'] for x in ok):.1f}")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
