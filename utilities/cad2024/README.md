# Comparison with the agent of Narayanan et al. (2024)

Narayanan, Pan and Persson (2024), *Learning topological operations on meshes with
application to block decomposition of polygons*, Computer-Aided Design. The paper compares
its quadrilateral agent with ours on the 96 in-distribution domains: Table 1's row, the
appendix table, Table 1's win rates, the block counts and the in-distribution gallery.

This repository does not include that agent's code or checkpoint. It includes the agent's
output on the 96 domains in `records/cad2024/`, so every number and figure that uses it
rebuilds from the records (`mkdir -p out && cp -R records/. out/` puts them where the
commands below read them):

| file (under `out/cad2024/`) | contents |
|---|---|
| `domains.json` | the 96 domains as the 2024 agent read them (`export_geo2d.py`) |
| `full_out.json`, `f4_out.json` | its meshes at a move budget of 2× and 4× the start mesh's element count |
| `full_scored.json`, `f4_scored.json` | those meshes scored on our scoreboard (`score_sq.py`) |
| `h2h/<suite>.json` | its best-of-three mesh per domain, for `head_to_head.py` (`cad2024_tables.py`) |

How the meshes were made (the appendix gives the details): each domain is triangulated
(constrained Delaunay) and every triangle split into three quadrilaterals, at three sizes
(the coarsest triangulation, and edges at most 1.0 and 0.6 in a frame where the domain spans
[-1, 1]). Each start mesh is rolled out ten times, sampled, with the agent's own
desired-degree rule, and the least irregular state over the rollouts is kept.

## Rebuilding from the records

```bash
# the domains, as exported for the 2024 agent (identical to the shipped domains.json)
venv/bin/python utilities/cad2024/export_geo2d.py -out out/cad2024/domains.json

# score its meshes on our scoreboard (par is read from our agent's records)
venv/bin/python utilities/cad2024/score_sq.py -runs out/cad2024/full_out.json \
    -released out/procedure/released -out out/cad2024/full_scored.json
venv/bin/python utilities/cad2024/score_sq.py -runs out/cad2024/f4_out.json \
    -released out/procedure/released -out out/cad2024/f4_scored.json

# Re-scoring on current code reproduces every count (all-quad, usable, at par, excess, elements)
# and every table entry. A few minimum qualities differ, all on meshes that stay below the
# usability bar, where the untangler settles at a slightly different point.

# the appendix table, the numbers quoted beside it, and the head-to-head files
venv/bin/python utilities/cad2024/cad2024_tables.py -h2h out/cad2024/h2h

# Table 1's win rates against it
venv/bin/python utilities/head_to_head.py -tag released -gmsh out/cad2024/h2h \
    -suites straight,polycube,straight-holes,polycube-holes -variants cad2024-2x,cad2024-4x
```

The block counts (`utilities/block_count.py`), the separatrix figure
(`utilities/separatrix_figure.py`) and the in-distribution gallery
(`utilities/paper_figure.py assemble`) read `domains.json`, `full_out.json` and
`full_scored.json` directly.
