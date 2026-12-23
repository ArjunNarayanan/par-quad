# par-quad

Code for **Playing to Par: Reinforcement Learning for Provably Optimal Quadrilateral Block Decompositions**
(Arjun Narayanan and Per-Olof Persson, UC Berkeley), ICLR 2027.

<p align="center"><img src="docs/media/indist.gif" width="420" alt="The agent building a block decomposition of a domain with a hole, move by move"></p>

An agent that builds quadrilateral block decompositions from a domain's bare boundary and
aims for **par**: the lower bound on vertex irregularity that the discrete Gauss–Bonnet
identity fixes from the domain's corner angles and topology alone. A mesh that reaches par
is provably optimal in its connectivity.

[Paper](https://arxiv.org/abs/2609.32146) · [Project page](https://arjunnarayanan.github.io/par-quad/) · [Trained agents](https://huggingface.co/arjunnarayanan/par-quad) · [Play Mesh Quest](https://arjunnarayanan.github.io/par-quad/play.html)

## Install

Python 3.11 or 3.12.

```bash
git clone https://github.com/ArjunNarayanan/par-quad.git
cd par-quad
python3.12 -m venv venv
# CPU-only machines: install the CPU build of torch first, which avoids a large CUDA download
venv/bin/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -r requirements.txt
```

The evaluation domains come from **geo2d**, part of the separate
[geogen](https://github.com/popersson/geogen) package. `requirements.txt` installs it, pinned
to the commit that draws exactly the paper's domains.

Check the installation with `venv/bin/python -m pytest -q test`.

## Quickstart

Two trained agents ship in `models/` (and on [Hugging Face](https://huggingface.co/arjunnarayanan/par-quad)):

| Agent | Config and checkpoint | Use it for |
|---|---|---|
| Released agent | `models/paper-2026-09-24/pinwheel-mitq-e2e-v1.config.yml`, `pinwheel-mitq-e2e-v1-4M.zip` | straight-sided domains (Table 1) |
| Agent with curved training | `models/paper-2026-11-06/curved-budget-nomask-sum-v1.config.yml`, `curved-budget-nomask-sum-v1-3M.zip` | curved boundaries (Table 2) |

Mesh one evaluation domain with the released agent and write an animation of it
(`out/demo.mp4`, `out/demo.gif`):

```bash
venv/bin/python utilities/animate_rollout.py -suite straight-holes -draw 10 -n 24 -out out -name demo
```

and a curved one with the agent with curved training:

```bash
venv/bin/python utilities/animate_rollout.py -suite curved-holes -draw 3 -n 48 -densify 45 \
    -config models/paper-2026-11-06/curved-budget-nomask-sum-v1.config.yml \
    -checkpoint models/paper-2026-11-06/curved-budget-nomask-sum-v1-3M.zip -out out -name curved
```

Score an agent on one suite under the paper's evaluation procedure (best of five attempts,
6× move budget, split-and-continue repair capped at 50 moves):

```bash
venv/bin/python utilities/score_quality_objective.py \
    -config models/paper-2026-09-24/pinwheel-mitq-e2e-v1.config.yml \
    -checkpoint models/paper-2026-09-24/pinwheel-mitq-e2e-v1-4M.zip \
    -suites straight-holes -n 24 -seed 7 -rollout_seed 0 \
    -n_samples 4 -max_steps_factor 6 -repair_rounds 3 -repair_bar 0.3 -repair_budget 50 \
    -out out/straight-holes.0.json
```

`-select regularity` keeps the usable candidate nearest par instead of the best-quality one.
Curved suites take `-n 48 -densify 45`; `utilities/score_parallel.py` splits a suite across
processes (`-chunks`) and merges the result.

## Rebuilding the tables from the records

`records/` holds the paper's own per-domain records for every table (layout and contents in
`records/README.md`). One script rebuilds every table from them, in seconds and without
re-scoring:

```bash
venv/bin/python utilities/rebuild_tables.py
```

To run the per-step scripts below on the paper's records instead of a re-run, copy them into
place first: `mkdir -p out && cp -R records/. out/`.

## Reproducing the paper

Domains are fixed by `-seed 7` and drawn by the pinned geogen. The suites are:

- **In distribution** (Table 1): `straight`, `polycube`, `straight-holes`, `polycube-holes`,
  24 domains each, 8–24 corners.
- **Larger** (Section 6.3): the same four with `-transfer` appended, 16 domains each, 25–50 corners.
- **Curved** (Table 2): `curved`, `curved-holes`, 48 domains each, 8–24 corners; and
  `curved-transfer`, `curved-holes-transfer`, 48 each, 25–50 corners (curved appendix).

Every script below documents its options at the top of the file. The full runs are long on a
laptop (hours per agent and set), and each script skips or appends to finished output.

1. **Table 1 and the larger set**, released agent, rollout seeds 0–5 (0–3 on the larger set)
   plus a greedy pass:
   ```bash
   utilities/paper_score_queue.sh released models/paper-2026-09-24/pinwheel-mitq-e2e-v1.config.yml \
       models/paper-2026-09-24/pinwheel-mitq-e2e-v1-4M.zip
   ```
2. **Gmsh** on the same domains, matched to the agent's element count:
   ```bash
   venv/bin/python utilities/gmsh_variants_suite.py -suite straight-holes \
       -agent out/paper/released/straight-holes.0.json -out out/paper/gmsh/straight-holes.json
   ```
3. **Tables and win rates:**
   ```bash
   venv/bin/python utilities/paper_tables.py -tag released -gmsh out/paper/gmsh
   venv/bin/python utilities/head_to_head.py -tag released -gmsh out/paper/gmsh -criterion quality
   venv/bin/python utilities/head_to_head.py -tag released -gmsh out/paper/gmsh -criterion regularity
   ```
4. **Curved boundaries** (Table 2 and the curved appendix). Score both agents, and the agent
   with curved training on the larger curved domains:
   ```bash
   C=models/paper-2026-11-06/curved-budget-nomask-sum-v1
   R=models/paper-2026-09-24/pinwheel-mitq-e2e-v1
   utilities/paper_procedure.sh curved-budget-nomask-sum-v1 $C.config.yml $C-3M.zip
   utilities/paper_procedure.sh released $R.config.yml $R-4M.zip
   utilities/paper_procedure_transfer.sh curved-budget-nomask-sum-v1 $C.config.yml $C-3M.zip
   ```
   Then quality on the arc tangents and on chords from the saved seed-0 meshes, Gmsh at the
   curved-trained agent's element counts, and the table:
   ```bash
   venv/bin/python utilities/curved_table2.py agent -run out/procedure/curved-budget-nomask-sum-v1 -label nomask-sum
   venv/bin/python utilities/curved_table2.py agent -run out/procedure/released -label released
   for s in curved curved-holes; do
     venv/bin/python utilities/gmsh_curved_regularity.py -suite $s -agent out/table2/nomask-sum.$s.json \
         -key agent -scales 1 -variants blossom,frontal-quad,quasi-structured,blossom-full \
         -out out/table2/gmsh.nomask-sum.$s.json
   done
   venv/bin/python utilities/curved_table2.py table -label nomask-sum -extra released
   ```
   For the larger curved rows, run the same three steps with
   `-run out/procedure-transfer/curved-budget-nomask-sum-v1 -suites curved-transfer,curved-holes-transfer`
   and `-per_suite` on the table. Six-seed means (including the curved-trained agent's
   quality-first row on straight-sided domains):
   ```bash
   venv/bin/python utilities/procedure_tables.py -labels released,curved-budget-nomask-sum-v1 \
       -names "Released agent,Agent with curved training"
   ```
5. **Selection rule** (regularity-first rows of the selection-rule table), both agents, rollout
   seeds 0–2. The quality-first rows are the runs of steps 1 and 4.
   ```bash
   utilities/paper_selection_rule.sh released $R.config.yml $R-4M.zip
   utilities/paper_selection_rule.sh curved-budget-nomask-sum-v1 $C.config.yml $C-3M.zip
   venv/bin/python utilities/procedure_tables.py -root out/procedure-regsel \
       -labels released,curved-budget-nomask-sum-v1 -names "Released agent,Agent with curved training" \
       -out out/procedure-regsel/tables.md
   ```
6. **Block structure** (separatrices and block counts, appendix). `src/separatrix.py` traces
   each mesh's separatrices and counts its blocks. The released agent's meshes are the seed-0
   meshes of step 4; the 2024 agent's meshes on these domains are in `out/cad2024/`; Gmsh
   quasi-structured is meshed at our element count:
   ```bash
   venv/bin/python utilities/gmsh_qs_matched.py -domains out/cad2024/domains.json \
       -ours out/procedure/released/seed0-meshes -out out/blocks/gmsh_qs.json
   venv/bin/python utilities/block_count.py -domains out/cad2024/domains.json \
       -ours out/procedure/released/seed0-meshes -sq2024 out/cad2024/full_out.json \
       -sq2024_scored out/cad2024/full_scored.json -gmsh out/blocks/gmsh_qs.json -out out/blocks/blocks.json
   venv/bin/python utilities/separatrix_figure.py -domains out/cad2024/domains.json \
       -ours out/procedure/released/seed0-meshes -sq2024 out/cad2024/full_out.json \
       -blocks out/blocks/blocks.json -gmsh out/blocks/gmsh_qs.json -out out/figures/fig-separatrices.pdf
   ```
7. **Figures.** `utilities/paper_figure.py` draws Figure 1 and the galleries (its docstring
   gives each step; the in-distribution gallery is `assemble` then `render -columns
   agent,cad2024,blossom,quasi-structured`). The curved gallery and Figure 1's curved row:
   ```bash
   venv/bin/python utilities/curved_agent_gallery.py -out out/figure-curved-agent \
       -rows curved:41,curved-holes:42,curved-transfer:2,curved-holes-transfer:198
   venv/bin/python utilities/paper_figure.py render -meshes out/figure-curved-agent \
       -rows curved:41,curved-holes:42,curved-transfer:2,curved-holes-transfer:198 \
       -out out/figures/fig-gallery-curved.pdf
   ```
   Without `-rows`, `curved_agent_gallery.py` picks one domain per suite by the gallery rule.
   The evaluation-procedure figure traces the released agent on one domain, with the right
   hole's slit placed by hand, then draws six stages:
   ```bash
   venv/bin/python utilities/procedure_trace.py -suite curved-holes -draw 33 -n 48 -densify 45 \
       -rollout_seeds 3 -slit "8,3:1,0" -tag .rslit -out out/running-example
   venv/bin/python utilities/running_example_procedure.py \
       -trace out/running-example/curved-holes.draw033.rslit.seed3.trace.pkl \
       -panels boundary,attempt:35,selected:pre,selected:post,repair,final -rows 2 \
       -width 5.5 -height 1.24 -hspace 0.3 -out out/figures/fig-procedure-example.pdf
   ```
   A new trace follows the same procedure, but its sampled attempts differ from the paper's
   run, so it shows a different mesh. The paper's own trace, cut to the states the figure
   draws, is in the records as
   `out/running-example/curved-holes.draw033.rslit.seed3.figure.pkl`. Pass that as `-trace`
   to the second command to redraw the paper's figure exactly.
   `utilities/find_draw.py` lists a suite's draws with a contact sheet.
   `utilities/paper_distributions.py` and `utilities/paper_certified_figure.py` draw the
   remaining figures. The par > 0 study uses `utilities/subproblem_par.py` and
   `utilities/gmsh_par_set.py` with `data/par_test_set.pkl`.

Scoring is deterministic given the domain seed and the rollout seed on a fixed machine and
library build. Sampled rollouts are not bit-identical across machines, so a re-run agrees with
the paper's tables in aggregate, within the spread across rollout seeds the paper reports.
Rollout randomness is also per process, so `score_parallel.py` results pair only with runs of
the same `-chunks`; the scripts above use the paper's chunking.

## Training

The released agent (`models/paper-2026-09-24/pinwheel-mitq-e2e-v1-4M.zip`) is behaviour
cloning on certified instances followed by four million PPO steps. The whole recipe takes
about four hours on a laptop.

```bash
# 1. certified instances and the cloned policy
#    (models/paper-2026-09-24/pinwheel-v1-seed1-clone.zip is its output)
utilities/run_arm.sh pinwheel 6 1

# 2. PPO from the clone, with certified instances mixed into the episodes
ANCHOR=mixture STEPS=4000000 \
PPO_FLAGS="-demo_generator -demo_hole_probability 0.30 -demo_pinwheel_probability 0.40 -demo_gate untangle" \
utilities/run_scale_arm.sh pinwheel-mitq-e2e-v1 models/paper-2026-09-24/pinwheel-v1-seed1-clone.zip 8
```

The agent with curved training continues from the released agent in two PPO stages on an equal
mixture of straight-sided and curved domains: 4M steps with
`experiments/self-play/quad/curved-surgery-control-v2/config.yml`, then 3M more from that run's
final checkpoint with `experiments/self-play/quad/curved-budget-nomask-sum-v1/config.yml`. Each
config's header gives its exact command; stage 2 is:

```bash
venv/bin/python workflows/train_warm_ppo.py \
    -config experiments/self-play/quad/curved-budget-nomask-sum-v1/config.yml \
    -checkpoint <stage 1's 4M checkpoint> \
    -num_envs 7 -torch_threads 24 -anchor mixture -demo_generator -demo_probability 0.35 \
    -demo_hole_probability 0.30 -demo_pinwheel_probability 0.40 -demo_gate untangle \
    -critic_warmup 40 -total_timesteps 3000000 -seed 0 -force_surgery -out <dir>
```

`-force_surgery` selects the rollout collector these runs used; the configs set
`surgery_probability: 0`, so no episode is actually forced.

## Layout

| | |
|---|---|
| `src/tiler.py` | the half-edge mesh and its edit operations |
| `envs/` | the decomposition MDP (`global_angle_env.py`), the certified-instance generator (`solved_instances.py`) |
| `src/dcel_convolution.py`, `src/convolution_feature_extractor.py`, `src/policy.py` | the policy network |
| `src/behaviour_cloning.py`, `workflows/train_bc.py`, `workflows/train_warm_ppo.py` | training |
| `envs/surgery_env.py`, `src/surgery_callback.py` | training on curved domains |
| `utilities/score_quality_objective.py`, `utilities/score_parallel.py` | the evaluation procedure |
| `src/separatrix.py` | separatrix tracing and block counts |
| `src/surgery.py`, `utilities/curved_surgery_eval.py` | the test-time repair search on curved domains from the first preprint (arXiv v1); the paper now uses the agent with curved training instead |
| `utilities/` | evaluation, the Gmsh comparison, tables and figures |
| `utilities/rebuild_tables.py`, `records/` | every table of the paper, from the paper's per-domain records |
| `utilities/cad2024/` | the comparison with Narayanan et al. (2024) |
| `game/` | Mesh Quest, the MDP as a browser game (`game/build.sh` builds `docs/play.html`) |
| `docs/` | the project page |

## Citation

```bibtex
@inproceedings{narayanan2027playing,
  title     = {Playing to Par: Reinforcement Learning for Provably Optimal
               Quadrilateral Block Decompositions},
  author    = {Narayanan, Arjun and Persson, Per-Olof},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

MIT; see [LICENSE](LICENSE).
