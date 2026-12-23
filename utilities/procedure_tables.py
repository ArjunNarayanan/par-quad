"""Paper-format tables from `utilities/paper_procedure.sh` output.

    venv/bin/python utilities/procedure_tables.py -labels released,curved-budget-nomask-sum-v1 \
        -names "Released agent,Agent with curved training" -out out/procedure/tables.md

Reads <root>/<label>/seed<k>.<suite>.json (root out/procedure by default; out/procedure-regsel
for the regularity-first rows from `utilities/paper_selection_rule.sh`). Aggregation follows
`utilities/paper_tables.py`, which produced the paper's numbers: per suite, each
count is taken per rollout seed and averaged over seeds, then summed over suites;
excess is the median over all-quad meshes; elements the mean over all-quad meshes.
"at par" is reported both as the paper's tables compute it (excess 0 on the selected
all-quad mesh) and with the text's certificate condition added (and q >= 0.1).

Also counts, from the seed-0 saved meshes, vertices of degree 2 that want >= 3:
on the boundary (a flat corner) and inside (a doublet).
"""

import argparse
import glob
import json
import os
import pickle
import statistics
import sys
from collections import Counter

sys.path.append(os.getcwd())

STRAIGHT = ("straight", "straight-holes", "polycube", "polycube-holes")
CURVED = ("curved", "curved-holes")
ROOT = "out/procedure"   # -root: out/procedure-regsel for utilities/paper_selection_rule.sh output


def seeds_of(label, suite):
    return sorted(glob.glob(f"{ROOT}/{label}/seed[0-9].{suite}.json"))


def per_seed(label, suites):
    """{seed file index: [domain records over the suites]} for seeds complete on all suites."""
    by_seed = {}
    for k in range(10):
        files = [f"{ROOT}/{label}/seed{k}.{s}.json" for s in suites]
        if all(os.path.exists(f) for f in files):
            doms = []
            for f, s in zip(files, suites):
                doms += json.load(open(f))["suites"][s]["domains"]
            by_seed[k] = doms
    return by_seed


def stats(doms):
    quad = [d for d in doms if d["face"] == 0]
    return dict(
        quad=len(quad), usable=sum(d["quality"] >= 0.3 for d in quad),
        at_par=sum(d["excess"] == 0 for d in quad),
        at_par_cert=sum(d["excess"] == 0 and d["quality"] >= 0.1 for d in quad),
        excess=statistics.median(d["excess"] for d in quad) if quad else float("nan"),
        elements=statistics.mean(d["elements"] for d in quad) if quad else float("nan"),
        q_med=statistics.median(d["quality"] for d in quad) if quad else float("nan"),
        irr=statistics.median((d["par"] + d["excess"]) / max(d["vertices"], 1) for d in quad) if quad else float("nan"))


def row(label, suites):
    runs = per_seed(label, suites)
    if not runs:
        return None
    ss = [stats(d) for d in runs.values()]
    mean = lambda k: statistics.mean(s[k] for s in ss)
    sd = lambda k: statistics.pstdev(s[k] for s in ss)
    return dict(n_seeds=len(ss), **{k: mean(k) for k in ss[0]}, **{k + "_sd": sd(k) for k in ss[0]})


def degenerate(label, suites):
    flat = doublet = meshes = 0
    for s in suites:
        for p in glob.glob(f"{ROOT}/{label}/seed0-meshes/{s}.draw*.pkl"):
            m = pickle.load(open(p, "rb"))
            if m["record"]["face"] != 0:
                continue
            meshes += 1
            edges = Counter()
            for e in m["elements"]:
                for i in range(len(e)):
                    edges[frozenset((e[i], e[(i + 1) % len(e)]))] += 1
            boundary = {x for k, c in edges.items() if c == 1 for x in k}
            for v in m["vertices"]:
                if v["degree"] == 2 and min(v["wants"]) >= 3:
                    if v["node"] in boundary:
                        flat += 1
                    else:
                        doublet += 1
    return meshes, flat, doublet


def main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument("-labels", required=True)
    p.add_argument("-names", required=True)
    p.add_argument("-out", default="out/procedure/tables.md")
    p.add_argument("-root", default=ROOT, help="directory holding <label>/seed<k>.<suite>.json")
    args = p.parse_args()
    ROOT = args.root
    labels = args.labels.split(",")
    names = dict(zip(labels, args.names.split(",")))
    out = []
    for title, suites in (("STRAIGHT (in-distribution, 96)", STRAIGHT), ("CURVED (curved + curved-holes, 96)", CURVED)):
        out.append(f"\n### {title}\n")
        out.append("| model | seeds | all-quad | usable | excess | at par | at par (q>=0.1) | elements | q med | irr/vertex |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for lab in labels:
            r = row(lab, suites)
            if r is None:
                out.append(f"| {names[lab]} | 0 | (not yet) |||||||||")
                continue
            out.append(f"| {names[lab]} | {r['n_seeds']} | {r['quad']:.1f} | {r['usable']:.1f} ± {r['usable_sd']:.1f} | "
                       f"{r['excess']:.1f} | {r['at_par']:.1f} ± {r['at_par_sd']:.1f} | {r['at_par_cert']:.1f} | "
                       f"{r['elements']:.1f} | {r['q_med']:+.2f} | {r['irr']:.3f} |")
        if suites == CURVED:
            out.append("\nper suite (usable / at par, mean over seeds):\n")
            for lab in labels:
                parts = []
                for s in CURVED:
                    r = row(lab, (s,))
                    if r:
                        parts.append(f"{s} {r['quad']:.1f} all-quad, {r['usable']:.1f} usable, {r['at_par']:.1f} at par, "
                                     f"excess {r['excess']:.1f}, {r['elements']:.1f} el")
                out.append(f"- {names[lab]}: " + "; ".join(parts))
    out.append("\n### Degenerate vertices in the seed-0 meshes (degree 2, want >= 3)\n")
    out.append("| model | all-quad meshes (curved + straight) | flat boundary corners | interior doublets |")
    out.append("|---|---|---|---|")
    for lab in labels:
        n, flat, dbl = degenerate(lab, STRAIGHT + CURVED)
        out.append(f"| {names[lab]} | {n} | {flat} | {dbl} |")
    text = "\n".join(out) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
