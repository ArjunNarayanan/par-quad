"""Scoring a FINAL mesh must untangle it. Enforced, not remembered.

This class of bug has been found three times: the generator's acceptance gate
measured the smoother rather than the topology; the Gmsh comparison untangled
only our side; candidates were ranked before untangling, which changed the
winner on 4 of 10 domains. Each fix was at a call site, and the next call site
made the mistake again.

The cause is that the untangler is attached to the WIN TEST, not to SCORING:
`EvaluatorAngleEnv.is_at_par` returns early when the mesh misses par
topologically, and `evaluate_candidate` -- which untangles -- lives past that
return. So exactly the meshes that need untangling most never get it.

Two tests: a behavioural one that `env_summary` really does untangle, and a
static one that no scorer reads element quality without going through it.
"""

import ast
import os
import sys

import numpy as np
import pytest

sys.path.append(os.getcwd())

from src.geo2d_bridge import env_summary, raw_env_summary  # noqa: E402

# Scripts whose job is to report a final mesh's quality.
SCORERS = [
    "utilities/score_suites.py",
    "utilities/compare_gmsh.py",
    "utilities/score_quality_objective.py",
    "utilities/gmsh_par_set.py",
    "utilities/evaluate_geo2d.py",
    "utilities/evaluate_holdout.py",
]
# Reading quality is allowed without untangling only where the file makes the
# before/after distinction explicitly by importing the raw form.
QUALITY_READS = ("min_element_quality", "min_quality")
UNTANGLE_MARKERS = ("resmooth_env", "resmooth_mesh", "env_summary",
                    "finish(", "resmooth=")


def _source(path):
    with open(path) as handle:
        return handle.read()


@pytest.mark.parametrize("path", [p for p in SCORERS if os.path.exists(p)])
def test_scorer_untangles_before_reporting_quality(path):
    text = _source(path)
    reads_quality = any(marker in text for marker in QUALITY_READS)
    if not reads_quality:
        pytest.skip(f"{path} does not report element quality")
    assert any(marker in text for marker in UNTANGLE_MARKERS), (
        f"{path} reports element quality but never untangles. Route it through "
        f"src.geo2d_bridge.env_summary, or call resmooth_env explicitly and say "
        f"why in a comment.")


def test_env_summary_has_no_untangle_flag():
    """The safe path must not be reachable-by-omission through a default arg."""
    import inspect
    signature = inspect.signature(env_summary)
    assert list(signature.parameters) == ["env"], (
        "env_summary must take only `env`. A boolean flag is what the previous "
        "three fixes looked like, and the next call site defaults it wrong.")


def test_env_summary_untangles_and_raw_does_not():
    """Behavioural: on a TANGLED ALL-QUAD mesh the two readings must differ.

    All-quad matters. `resmooth_env` guards its own write-back -- "optimize is
    not monotone on meshes that still hold odd faces" -- so on an INCOMPLETE
    mesh it reverts and the reading is legitimately unchanged. Testing there
    would assert the opposite of the real contract.
    """
    from copy import deepcopy
    import src.geo2d_bridge as bridge
    from src.utils import load_yaml_config
    from envs.environment_maker import initialize_environment
    from utilities.score_suites import geometries

    config = "models/paper-2026-09-24/pinwheel-mitq-e2e-v1.config.yml"
    checkpoint = "models/paper-2026-09-24/pinwheel-mitq-e2e-v1-4M.zip"
    if not (os.path.exists(config) and os.path.exists(checkpoint)):
        pytest.skip("the released agent's config or checkpoint is not present")
    settings = dict(load_yaml_config(config)["environment"])
    model = bridge.load_model(checkpoint, config,
                              template_size=settings.get("template_size", 160))

    improved = 0
    checked = 0
    for geometry in list(geometries("straight", 7, 4)):
        graph, desired = bridge.geometry_to_tiler(geometry)

        class Fixed:
            n = len(desired)

            def __call__(self):
                return deepcopy(graph), dict(desired)

        local = dict(settings)
        local.pop("initializer", None)
        local["graph_initializer"] = Fixed()
        local["resample_if_at_par"] = False
        env = initialize_environment(local)
        observation, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, done, truncated, _ = env.step(action)
            done = done or truncated
        if int(env.global_face_score) != 0:
            continue                                   # not all-quad; skip
        # tangle it deliberately: shove every interior vertex toward one corner
        rng = np.random.default_rng(0)
        for vertex in env.graph.vertex_list(tag=False):
            if env.graph.is_user_defined_vertex(vertex):
                continue
            point = np.asarray(env.graph.vertex_coordinate(vertex), dtype=float)
            env.graph.set_vertex_coordinate(vertex, point + rng.normal(0, 0.35, 2))
        env._update_half_edge_angles()
        checked += 1
        before = raw_env_summary(env)["min_quality"]
        after = env_summary(env)["min_quality"]
        assert after >= before - 1e-9, "untangling must never make it worse"
        improved += int(after > before + 1e-9)

    if not checked:
        pytest.skip("no all-quad mesh produced to tangle")
    assert improved > 0, (
        "env_summary did not improve quality on ANY deliberately tangled all-quad "
        "mesh, so it is probably not untangling at all")
