# Per-domain records

The paper's own evaluation runs, one record per domain, rollout seed and method. They are
laid out as the README's commands write them under `out/`, with the same run labels, so

```bash
venv/bin/python utilities/rebuild_tables.py            # every table, from records/
```

rebuilds the paper's tables without re-scoring anything, and

```bash
mkdir -p out && cp -R records/. out/
```

hands them to the per-step scripts (`paper_tables.py`, `head_to_head.py`, `curved_table2.py`,
`procedure_tables.py`, `block_count.py`, the figure scripts) as if you had run the evaluations.

| folder | what | paper |
|---|---|---|
| `paper/released/` | released agent, evaluation procedure, rollout seeds 0-5 (96 domains) and 0-3 (64), plus a greedy pass | Table 1, Section 6.3 |
| `paper/released-no-repair/`, `paper/released-default-budget/` | the same without repair, then also at the default move budget, on the 64 | Table 1, bottom rows |
| `paper/gmsh/` | seven Gmsh configurations matched to the released agent's element counts | Table 1, Gmsh appendix |
| `paper/cold-1M-seed1/`, `paper/warm-1M-seed1/` | PPO from a fresh network, and cloning then PPO, at 1M steps | ablations |
| `paper/pinwheel{,-seed1}/`, `paper/mit{,-seed1}-2M/` | two training seeds of the pipeline, and of the configuration without its quality term | run-to-run variance |
| `procedure/released/`, `procedure/curved-budget-nomask-sum-v1/` | both agents on the curved and straight-sided suites, rollout seeds 0-5, with the seed-0 meshes | Table 2, curved appendix, selection rule |
| `procedure/curved-budget-nomask-sum-v1-seed1/` | the second training seed of the curved agent | curved results, text |
| `procedure-transfer/curved-budget-nomask-sum-v1{,-seed1}/` | the larger curved domains (25-50 corners), rollout seeds 0-2 | curved appendix |
| `procedure-regsel/` | regularity-first selection, both agents, rollout seeds 0-2 | selection rule |
| `procedure-timed/curved-budget-nomask-sum-v1/` | one timed pass of the curved agent | runtimes in the text |
| `table2/` | tangent and chord quality of both agents' seed-0 meshes, and Gmsh at the curved agent's element counts | Table 2, curved appendix |
| `cad2024/` | the agent of Narayanan et al. (2024): domains, its meshes at 2x and 4x budgets, their scores, head-to-head files | Table 1, its appendix, block counts |
| `blocks/` | block counts of the three methods, and Gmsh quasi-structured at our element counts | block-structure appendix |
| `running-example/` | the evaluation-procedure figure's trace, cut to the states it draws | Section 6.1's figure |

Every run that uses the split-and-continue repair caps each continuation at 50 moves, as in
the paper. Scores
depend on the machine: a re-run on another machine agrees in aggregate, within the
rollout-seed spread, rather than domain by domain. Two of the paper's results were scored
on a machine whose records are not part of this release: the cloning-only row of the
ablation table and the architecture ablation.

`.pkl` files (seed-0 meshes, the figure trace) are Python pickles; load them only from a
source you trust.
