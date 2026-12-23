"""The comparison with the agent of Narayanan et al. (2024): the appendix table, the numbers
quoted beside it, and the head-to-head files for Table 1's win rates.

    venv/bin/python utilities/cad2024/cad2024_tables.py \
        -budgets 2x:out/cad2024/full_scored.json,4x:out/cad2024/f4_scored.json \
        -runs out/cad2024/full_out.json -h2h out/cad2024/h2h

Reads `score_sq.py` output (one row per domain and start-mesh setting) for each move budget.
Per budget, one table row per start-mesh setting and a "best of three" row that keeps, per
domain, the setting whose result ranks best by our criteria: usable first, then excess over
par, then quality. Columns: all-quad, usable (all-quad and min quality >= 0.3), median excess
over all-quad meshes, at par (excess 0 and quality >= 0.1), mean elements over all-quad
meshes, and "own bound": domains where the agent reaches the bound it was trained on.

`-h2h` writes the best-of-three meshes per suite as `<suite>.json` with rows keyed
`cad2024-<budget>`, in the format of `gmsh_variants_suite.py`, so `head_to_head.py` reads
them like a Gmsh variant:

    venv/bin/python utilities/head_to_head.py -tag released -gmsh out/cad2024/h2h \
        -suites straight,polycube,straight-holes,polycube-holes -variants cad2024-2x,cad2024-4x
"""
import argparse
import json
import os
import statistics

SETTINGS = [("coarsest", "coarsest"), ("h1.0", "edges <= 1.0"), ("h0.6", "edges <= 0.6")]
SUITES = ["straight", "polycube", "straight-holes", "polycube-holes"]


def best_of_three(rows):
    """Per (suite, draw), the setting whose result ranks best: usable, excess, quality."""
    best = {}
    for r in rows:
        key = (r["suite"], r["draw"])
        rank = (not r["usable"], r["excess"], -r["quality"])
        if key not in best or rank < best[key][0]:
            best[key] = (rank, r)
    return [r for _, r in best.values()]


def row(rows):
    quad = [r for r in rows if r["all_quad"]]
    return dict(n=len(rows), all_quad=len(quad), usable=sum(r["usable"] for r in rows),
                excess=statistics.median(r["excess"] for r in quad) if quad else float("nan"),
                at_par=sum(r["at_par"] for r in rows),
                elements=statistics.mean(r["elements"] for r in quad) if quad else float("nan"),
                own_bound=sum(r["sq_own_score"] == r["sq_opt_score"] for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-budgets", default="2x:out/cad2024/full_scored.json,4x:out/cad2024/f4_scored.json",
                   help="label:score_sq output, comma-separated")
    p.add_argument("-runs", default="out/cad2024/full_out.json",
                   help="the 2024 agent's raw output at the first budget (start-mesh irregularity)")
    p.add_argument("-h2h", default=None, help="directory to write the head-to-head files into")
    args = p.parse_args()

    picked = {}
    print("| budget | start mesh | all-quad | usable | excess | at par | elements | own bound |")
    print("|---|---|---|---|---|---|---|---|")
    for token in args.budgets.split(","):
        label, path = token.split(":", 1)
        rows = [r for r in json.load(open(path)) if "error" not in r]
        groups = [(name, [r for r in rows if r["setting"] == key]) for key, name in SETTINGS]
        picked[label] = best_of_three(rows)
        groups.append(("best of three", picked[label]))
        for name, group in groups:
            x = row(group)
            print(f"| {label} | {name} | {x['all_quad']} | {x['usable']} | {x['excess']:g} | {x['at_par']} | "
                  f"{x['elements']:.1f} | {x['own_bound']} |")

    first = next(iter(picked))
    rows = picked[first]
    above = {s: sum(r["sq_opt_score"] > r["par"] for r in rows if r["suite"] == s) for s in SUITES}
    by_suite = ", ".join(f"{s} {n}" for s, n in above.items())
    print(f"\nown bound above par on {sum(above.values())} of {len(rows)} domains (by suite: {by_suite})")
    if os.path.exists(args.runs):
        runs = [r for r in json.load(open(args.runs)) if "error" not in r]
        for key, name in SETTINGS:
            group = [r for r in runs if r["setting"] == key]
            print(f"{name}: median irregularity above its own bound, start mesh "
                  f"{statistics.median(r['initial_score'] - r['opt_score'] for r in group):g}, "
                  f"after the agent {statistics.median(r['score'] - r['opt_score'] for r in group):g}")

    if args.h2h:
        os.makedirs(args.h2h, exist_ok=True)
        for suite in SUITES:
            out = {"rows": {}}
            for label, rows in picked.items():
                out["rows"][f"cad2024-{label}"] = [
                    dict(draw=r["draw"], failed=False, all_quad=bool(r["all_quad"]), quality=r["quality"],
                         vertex_score=r["excess"] + r["par"], par=r["par"], setting=r["setting"])
                    for r in sorted(rows, key=lambda r: r["draw"]) if r["suite"] == suite]
            json.dump(out, open(os.path.join(args.h2h, f"{suite}.json"), "w"))
        print(f"\nwrote {args.h2h}/<suite>.json")


if __name__ == "__main__":
    main()
