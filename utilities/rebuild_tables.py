"""Rebuild every table of the paper, and the main numbers quoted in its text, from the
per-domain records.

    venv/bin/python utilities/rebuild_tables.py [-records records] [-only table1,table2,...]

`records/` holds the paper's own runs in the layout the README's commands write under
`out/` (so `-records out` tables a fresh re-run). Nothing is re-scored: every count comes from
the per-domain records, aggregated as the paper aggregates them.

Conventions (as in the paper's tables):
* our agent: each count is taken per rollout seed, summed over the suites and averaged over
  seeds; excess is the median over all-quadrilateral meshes per seed, averaged over seeds;
  elements the mean over all-quadrilateral meshes;
* usable: all-quadrilateral with minimum shape quality >= 0.3;
* at par: an all-quadrilateral selected mesh with zero excess over par and minimum quality
  >= 0.1, the paper's certificate (`paper_tables.py` and `procedure_tables.py` also print the
  count without the quality condition);
* win rate: wins / (wins + losses) over domains (and seeds), a domain decided by completion
  first and then by quality or by excess over par (`head_to_head.py`).
"""
import argparse
import glob
import json
import os
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal

sys.path.append(os.getcwd())

IN_DIST = ["straight", "polycube", "straight-holes", "polycube-holes"]
LARGE = [s + "-transfer" for s in IN_DIST]
MAIN_GMSH = ["blossom", "frontal-quad", "quasi-structured", "blossom-full"]
ALL_GMSH = ["blossom", "frontal-quad", "packing", "simple-recombine", "subdivide", "quasi-structured",
            "blossom-full"]
BAR = 0.3


def r0(x):
    """Round half up, as the paper prints (34.5 -> 35)."""
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def g(x, digits=1):
    """A mean as the paper prints it: integer when it is one, else `digits` decimals."""
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.{digits}f}"


def pct(w, l):
    return f"{r0(100 * w / max(w + l, 1))}%"


def heading(title):
    print(f"\n## {title}\n")


# --------------------------------------------------------------------------- our agent

def seeds(root, tag, suites, pattern="{suite}.{seed}.json"):
    """{seed: {suite: [domain records]}} for the seeds complete on every suite."""
    by = {}
    for suite in suites:
        for path in glob.glob(os.path.join(root, tag, pattern.format(suite=suite, seed="[0-9]"))):
            seed = os.path.basename(path).replace(suite, "").strip(".").split(".")[0].replace("seed", "")
            by.setdefault(seed, {})[suite] = json.load(open(path))["suites"][suite]["domains"]
    return {k: v for k, v in by.items() if len(v) == len(suites)}


def at_par(d):
    """At par as the paper defines it: an all-quadrilateral selected mesh with zero excess over
    par and minimum quality >= 0.1 (the certificate of Section 2)."""
    return d["face"] == 0 and d["excess"] == 0 and d["quality"] >= 0.1


def agent(root, tag, suites, pattern="{suite}.{seed}.json"):
    runs = seeds(root, tag, suites, pattern)
    if not runs:
        return None

    def per_seed(fn):
        return [sum(fn(d) for s in suites for d in run[s]) for run in runs.values()]
    quad = [[d for s in suites for d in run[s] if d["face"] == 0] for run in runs.values()]
    return dict(
        seeds=len(runs),
        quad=statistics.mean(per_seed(lambda d: d["face"] == 0)),
        usable=statistics.mean(per_seed(lambda d: d["face"] == 0 and d["quality"] >= BAR)),
        at_par=statistics.mean(per_seed(at_par)),
        at_par_sd=statistics.pstdev(per_seed(at_par)),
        excess=statistics.mean(statistics.median(d["excess"] for d in q) for q in quad),
        elements=statistics.mean(d["elements"] for q in quad for d in q),
        runs=runs)


# --------------------------------------------------------------------------- Gmsh and win rates

def gmsh_rows(root, suites, variant, gdir="paper/gmsh", key=None):
    """{(suite, draw): row} for one Gmsh variant (or a 2024-agent budget in cad2024/h2h)."""
    out = {}
    for suite in suites:
        path = os.path.join(root, gdir, f"{suite}.json")
        for row in json.load(open(path))["rows"][key or variant]:
            out[(suite, row["draw"])] = row
    return out


def gmsh_stats(rows):
    quad = [r for r in rows.values() if not r["failed"] and r["all_quad"]]
    return dict(quad=len(quad), usable=sum(r["quality"] >= BAR for r in quad),
                excess=statistics.median(r["vertex_score"] - r["par"] for r in quad),
                at_par=sum(r["vertex_score"] == r["par"] and r["quality"] >= 0.1 for r in quad),
                elements=statistics.mean(r["elements"] for r in quad))


def win_rates(ours, rows):
    """(quality, regularity) win rates of our agent over every seed and domain."""
    from utilities.head_to_head import outcomes
    totals = {"quality": [0, 0], "regularity": [0, 0]}
    for run in ours["runs"].values():
        for suite, doms in run.items():
            mine = {d["draw"]: d for d in doms}
            theirs = {draw: r for (s, draw), r in rows.items() if s == suite}
            for criterion in totals:
                w, l, _ = outcomes(mine, theirs, criterion)
                totals[criterion][0] += w
                totals[criterion][1] += l
    return pct(*totals["quality"]), pct(*totals["regularity"])


def comparison_row(name, stats, ours, rates):
    print(f"| {name} | {stats['quad']} | {stats['usable']} | {stats['excess']:g} | {stats['at_par']} | "
          f"{r0(stats['elements'])} | {stats['elements'] / ours['elements']:.1f} | {rates[0]} | {rates[1]} |")


def ours_row(name, a):
    print(f"| {name} | {g(a['quad'])} | {g(a['usable'])} | {a['excess']:g} | {g(a['at_par'])} | "
          f"{r0(a['elements'])} | 1.0 | | |")


TABLE_HEAD = ("| | all-quad | usable | excess | at par | elements | x ours | win (quality) | win (regularity) |\n"
              "|---|---|---|---|---|---|---|---|---|")


def table1(root):
    heading("Table 1: Gmsh, Narayanan et al. (2024) and ours")
    for title, suites, extra in (("96 in-distribution domains", IN_DIST, True), ("64 larger domains", LARGE, False)):
        ours = agent(os.path.join(root, "paper"), "released", suites)
        print(f"*{title}*\n\n{TABLE_HEAD}")
        for variant in MAIN_GMSH:
            rows = gmsh_rows(root, suites, variant)
            comparison_row(f"Gmsh {variant}", gmsh_stats(rows), ours, win_rates(ours, rows))
        if extra:
            from utilities.cad2024.cad2024_tables import best_of_three, row
            scored = [r for r in json.load(open(os.path.join(root, "cad2024", "full_scored.json"))) if "error" not in r]
            x = row(best_of_three(scored))
            rows = gmsh_rows(root, suites, None, gdir="cad2024/h2h", key="cad2024-2x")
            stats = dict(quad=x["all_quad"], usable=x["usable"], excess=x["excess"], at_par=x["at_par"],
                         elements=x["elements"])
            comparison_row("Narayanan et al. (2024)", stats, ours, win_rates(ours, rows))
        ours_row("Ours", ours)
        if not extra:
            for tag, name in (("released-no-repair", "no repair"), ("released-default-budget", "and default move budget")):
                a = agent(os.path.join(root, "paper"), tag, suites)
                print(f"| {name} | {g(a['quad'])} | {g(a['usable'])} | {a['excess']:g} | {g(a['at_par'])} | "
                      f"{r0(a['elements'])} | | | |")
        print()


def table_gmsh(root):
    heading("Appendix: all seven Gmsh configurations, 96 in-distribution domains")
    ours = agent(os.path.join(root, "paper"), "released", IN_DIST)
    print(TABLE_HEAD)
    for variant in ALL_GMSH:
        rows = gmsh_rows(root, IN_DIST, variant)
        comparison_row(f"Gmsh {variant}", gmsh_stats(rows), ours, win_rates(ours, rows))
    ours_row("Ours", ours)
    print(f"\nour mean element count: {ours['elements']:.1f}")


# --------------------------------------------------------------------------- appendices

def table_ablations(root):
    heading("Ablations: PPO from a fresh network and cloning then PPO (1M steps, seed 1)")
    print("| set | training | all-quad | usable | excess | at par |\n|---|---|---|---|---|---|")
    for title, suites in (("96", IN_DIST), ("64", LARGE)):
        for tag, name in (("cold-1M-seed1", "PPO"), ("warm-1M-seed1", "clone + PPO")):
            a = agent(os.path.join(root, "paper"), tag, suites)
            print(f"| {title} | {name} | {g(a['quad'])} | {g(a['usable'])} | {g(a['excess'], 2)} | {g(a['at_par'])} |")
    print("\nThe cloning-only row and the architecture ablation were scored on another machine; their "
          "per-domain records are not in this release.")
    heading("Run-to-run variance (two training seeds each)")
    print("| run | set | all-quad | usable | at par |\n|---|---|---|---|---|")
    for tag in ("pinwheel", "pinwheel-seed1", "mit-2M", "mit-seed1-2M"):
        for title, suites in (("96", IN_DIST), ("64", LARGE)):
            a = agent(os.path.join(root, "paper"), tag, suites)
            print(f"| {tag} | {title} | {g(a['quad'])} | {g(a['usable'])} | {g(a['at_par'])} |")


def table_cad2024(root):
    heading("Appendix: the agent of Narayanan et al. (2024)")
    from utilities.cad2024.cad2024_tables import SETTINGS, best_of_three, row
    print("| budget | start mesh | all-quad | usable | excess | at par | elements | own bound |")
    print("|---|---|---|---|---|---|---|---|")
    for label, name in (("2x", "full_scored.json"), ("4x", "f4_scored.json")):
        rows = [r for r in json.load(open(os.path.join(root, "cad2024", name))) if "error" not in r]
        groups = [(title, [r for r in rows if r["setting"] == key]) for key, title in SETTINGS]
        groups.append(("best of three", best_of_three(rows)))
        for title, group in groups:
            x = row(group)
            print(f"| {label} | {title} | {x['all_quad']} | {x['usable']} | {x['excess']:g} | {x['at_par']} | "
                  f"{r0(x['elements'])} | {x['own_bound']} |")
    runs = [r for r in json.load(open(os.path.join(root, "cad2024", "full_out.json"))) if "error" not in r]
    scored = best_of_three([r for r in json.load(open(os.path.join(root, "cad2024", "full_scored.json")))
                            if "error" not in r])
    print(f"\nown bound above par on {sum(r['sq_opt_score'] > r['par'] for r in scored)} of {len(scored)} domains")
    for key, title in SETTINGS:
        group = [r for r in runs if r["setting"] == key]
        print(f"{title}: median irregularity above its own bound, start mesh "
              f"{statistics.median(r['initial_score'] - r['opt_score'] for r in group):g}, "
              f"after the agent {statistics.median(r['score'] - r['opt_score'] for r in group):g}")


def table_blocks(root):
    heading("Appendix: blocks of the structure each mesh implies (medians)")
    rows = json.load(open(os.path.join(root, "blocks", "blocks.json")))
    print("| | blocks | elements | blocks per element | worst block | ours fewer / tied / more |")
    print("|---|---|---|---|---|---|")
    for key, name in (("ours", "Ours"), ("sq2024", "Narayanan et al. (2024)"), ("gmsh", "Gmsh quasi-structured")):
        got = [r for r in rows if r.get(key)]
        med = lambda f: statistics.median(f(r[key]) for r in got)
        cmp = ""
        if key != "ours":
            fewer = sum(r["ours"]["blocks"] < r[key]["blocks"] for r in got)
            tied = sum(r["ours"]["blocks"] == r[key]["blocks"] for r in got)
            cmp = f"{fewer} / {tied} / {len(got) - fewer - tied}"
        print(f"| {name} | {med(lambda m: m['blocks']):g} | {med(lambda m: m['elements']):g} | "
              f"{med(lambda m: m['blocks'] / m['elements']):.2f} | {med(lambda m: m['quality']):.2f} | {cmp} |")
    sq = [r for r in rows if r.get("sq2024")]
    print(f"\nNarayanan et al. (2024) meshes below the usability bar: "
          f"{sum(r['sq2024']['quality'] < BAR for r in sq)} of {len(sq)}")


def table_curved(root):
    from types import SimpleNamespace

    import utilities.curved_table2 as ct
    out = os.path.join(root, "table2")
    heading("Table 2: curved boundaries, 96 domains of 8-24 corners (curved + curved-holes)")
    ct.table_block(SimpleNamespace(label="nomask-sum", out=out, extra="released"), ["curved", "curved-holes"])
    heading("Appendix: curved boundaries by suite, with the larger domains")
    for suites in (["curved"], ["curved-holes"], ["curved-transfer"], ["curved-holes-transfer"]):
        print(f"\n*{suites[0]}*\n")
        ct.table_block(SimpleNamespace(label="nomask-sum", out=out, extra="released"), suites)


def table_selection(root):
    import utilities.procedure_tables as pt
    heading("Appendix: selection rule, 96 in-distribution straight-sided domains")
    print("| selection | agent | seeds | usable | at par |\n|---|---|---|---|---|")
    ours = agent(os.path.join(root, "paper"), "released", IN_DIST)
    print(f"| quality-first | straight-sided only | {ours['seeds']} | {g(ours['usable'])} | {g(ours['at_par'])} |")
    for sub, name in (("procedure", "quality-first"), ("procedure-regsel", "regularity-first")):
        pt.ROOT = os.path.join(root, sub)
        labels = (["curved-budget-nomask-sum-v1"] if sub == "procedure"
                  else ["released", "curved-budget-nomask-sum-v1"])
        for label in labels:
            r = pt.row(label, pt.STRAIGHT)
            who = "straight-sided only" if label == "released" else "with curved training"
            print(f"| {name} | {who} | {r['n_seeds']} | {g(r['usable'])} | {g(r['at_par'])} |")


def text_numbers(root):
    import utilities.procedure_tables as pt
    heading("Numbers quoted in the text")
    pt.ROOT = os.path.join(root, "procedure")
    for label, name in (("curved-budget-nomask-sum-v1", "curved-trained agent, training seed 0"),
                        ("curved-budget-nomask-sum-v1-seed1", "curved-trained agent, training seed 1"),
                        ("released", "released agent")):
        r = pt.row(label, pt.CURVED)
        print(f"- {name}, curved 8-24 (96), {r['n_seeds']} rollout seeds: usable {r['usable']:.1f}, "
              f"at par {r['at_par']:.1f} (with q >= 0.1: {r['at_par_cert']:.1f})")
    for label, name in (("curved-budget-nomask-sum-v1", "training seed 0"),
                        ("curved-budget-nomask-sum-v1-seed1", "training seed 1")):
        for suite in ("curved-transfer", "curved-holes-transfer"):
            files = sorted(glob.glob(os.path.join(root, "procedure-transfer", label, f"seed[0-9].{suite}.json")))
            doms = [d for f in files for d in json.load(open(f))["suites"][suite]["domains"]]
            usable = sum(d["face"] == 0 and d["quality"] >= BAR for d in doms)
            print(f"- {name}, {suite}, {len(files)} rollout seeds: usable on {100 * usable / len(doms):.1f}% "
                  f"of {len(doms)} evaluations")
    for suite in ("curved", "curved-holes", "curved-transfer", "curved-holes-transfer"):
        path = os.path.join(root, "procedure-timed", "curved-budget-nomask-sum-v1", f"seed0.{suite}.json")
        doms = json.load(open(path))["suites"][suite]["domains"]
        secs = [d["seconds"]["total"] if isinstance(d["seconds"], dict) else d["seconds"] for d in doms]
        print(f"- runtime, curved-trained agent, {suite}: median {statistics.median(secs):.1f} s, "
              f"max {max(secs):.1f} s per domain (one pass, one thread per process)")


TABLES = dict(table1=table1, gmsh=table_gmsh, ablations=table_ablations, cad2024=table_cad2024,
              blocks=table_blocks, curved=table_curved, selection=table_selection, text=text_numbers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-records", default="records")
    p.add_argument("-only", default="", help=f"comma-separated subset of {','.join(TABLES)}")
    args = p.parse_args()
    for name in (args.only.split(",") if args.only else TABLES):
        TABLES[name](args.records)


if __name__ == "__main__":
    main()
