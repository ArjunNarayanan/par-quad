"""`score_quality_objective.py` split across processes by draw, merged into one JSON.

    venv/bin/python utilities/score_parallel.py -config <cfg> -checkpoint <zip> -steps N \
        -suite curved -n 48 -densify 45 -chunks 8 -out <json> [-- extra scorer flags]

Each chunk runs the scorer with `-draws` set to its share of the draw indices the
scorer keeps (reproduced by `kept_draws`; the scorer still DRAWS every domain, so
indices and domains are identical to a sequential run), and the per-domain records are merged and re-summarised exactly
as the scorer summarises them. Rollout randomness is per chunk, so a chunked score
is paired with another chunked score of the same chunking, not with a sequential
one.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.append(os.getcwd())
from utilities.score_quality_objective import _host_info, _median, _percentile, _seconds_summary  # noqa: E402


def summarise(domains, total, threshold):
    quad = [d for d in domains if d["face"] == 0]
    qualities = [d["quality"] for d in quad]
    excesses = [d["excess"] for d in quad]
    return {
        "total": total, "all_quad": len(quad),
        "usable": sum(1 for d in quad if d["quality"] >= threshold),
        "at_par": sum(1 for d in quad if d["excess"] == 0),
        "par_reached": sum(d["par_reached"] for d in domains),
        "par_reached_topological": sum(d["par_reached_topological"] for d in domains),
        "quality_median": _median(qualities), "quality_p10": _percentile(qualities, 10),
        "excess_median": _median(excesses),
        "excess_mean": (sum(excesses) / len(excesses)) if excesses else float("nan"),
        **_seconds_summary(domains),
        "domains": sorted(domains, key=lambda d: d["draw"]),
    }


def kept_draws(suite, n, seed, densify):
    """The draw indices the scorer KEEPS for `suite`, reproducing its own loop.

    Not 0..n-1: a transfer suite rejects most draws (the corner window inside the
    generator, the boundary edge-ratio cap here), so its n kept domains are spread
    over hundreds of draw indices. Assuming 0..n-1 scored 5 of 48 curved-transfer
    domains on 2026-09-28 and said nothing.
    """
    from src.geo2d_bridge import make_initializer
    from utilities.score_quality_objective import (MAX_EDGE_RATIO, MIN_CORNERS, SUITES,
                                                   boundary_edge_ratio)
    options = dict(SUITES[suite])
    capped = "min_corners" in options
    options.setdefault("max_corners", 24)
    options.setdefault("min_corners", MIN_CORNERS)
    source = make_initializer(seed=seed, densify_sweep=densify or None, **options)
    kept, draw = [], -1
    while len(kept) < n and draw < 40 * n:
        draw += 1
        try:
            graph, _ = source()
        except Exception:
            continue
        if capped and boundary_edge_ratio(graph) > MAX_EDGE_RATIO:
            continue
        kept.append(draw)
    return kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-config", required=True)
    p.add_argument("-checkpoint", required=True)
    p.add_argument("-steps", default=0, type=int)
    p.add_argument("-suite", required=True)
    p.add_argument("-n", default=24, type=int)
    p.add_argument("-densify", default=0.0, type=float)
    p.add_argument("-chunks", default=8, type=int)
    p.add_argument("-usable_at", default=0.3, type=float)
    p.add_argument("-out", required=True)
    args, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]
    seed = int(extra[extra.index("-seed") + 1]) if "-seed" in extra else 7
    draws = kept_draws(args.suite, args.n, seed, args.densify)
    groups = [draws[i::args.chunks] for i in range(args.chunks)]
    groups = [g for g in groups if g]
    tmp = tempfile.mkdtemp(prefix="score-", dir=os.path.dirname(args.out) or ".")
    procs = []
    for i, group in enumerate(groups):
        out = os.path.join(tmp, f"{i}.json")
        cmd = [sys.executable, "utilities/score_quality_objective.py", "-config", args.config,
               "-checkpoint", args.checkpoint, "-steps", str(args.steps), "-suites", args.suite,
               "-n", str(args.n), "-densify", str(args.densify), "-usable_at", str(args.usable_at),
               "-draws", ",".join(map(str, group)), "-out", out] + extra
        procs.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                       stderr=open(out + ".err", "w")), out))
    domains, total = [], 0
    for proc, out in procs:
        proc.wait()
        if not os.path.exists(out):
            raise SystemExit(f"chunk failed: {open(out + '.err').read()[-2000:]}")
        report = json.load(open(out))["suites"][args.suite]
        domains += report["domains"]
        total = report["total"]
    report = {"steps": args.steps, "suites": {args.suite: summarise(domains, total, args.usable_at)},
              "host": _host_info(), "chunks": len(groups)}
    json.dump(report, open(args.out, "w"), indent=2)
    r = report["suites"][args.suite]
    print(f"{args.steps/1e6:5.2f}M {args.suite:15s} quad {r['all_quad']:2d}/{len(domains):<2d} "
          f"usable {r['usable']:2d} par {r['at_par']:2d} q(med) {r['quality_median']:+.3f} "
          f"q(p10) {r['quality_p10']:+.3f} exc(med) {r['excess_median']:.1f}", flush=True)
    for name in os.listdir(tmp):
        os.remove(os.path.join(tmp, name))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
