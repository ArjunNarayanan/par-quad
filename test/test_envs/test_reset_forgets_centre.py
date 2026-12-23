"""A start state alone must fix an episode's first observation.

`_sticky_center` keeps the current centre while its face is unfinished, and
`_reset_to_state` used to leave the PREVIOUS episode's centre in place. Half-edge
ids restart from zero, so the stale id often named a live half-edge of the new
mesh and was kept: the first window of an episode depended on what the env had
done before, including the constructor's own unseeded reset. That made cloning
datasets and evaluation rollouts differ run to run on identical inputs.
"""

import os
import sys
from copy import deepcopy

import numpy as np

sys.path.append(os.getcwd())

import envs.polygon_utils as utils  # noqa: E402
from envs.environment_initializers import RandomPolygon  # noqa: E402
from envs.global_angle_env import AngleEnv  # noqa: E402


def _env():
    return AngleEnv(
        face_desired_degree=4,
        graph_initializer=RandomPolygon(range(8, 14), utils.average_face_angle(4)),
        template_size=48,
        max_steps_factor=6.0,
        center_mode="sticky_face",
        deterministic_center=True,
    )


def _wander(env, rng, steps):
    observation = env._get_obs()
    for _ in range(steps):
        valid = np.flatnonzero(np.isfinite(observation["mask"]))
        observation, _, terminated, truncated, _ = env.step(int(rng.choice(valid)))
        if terminated or truncated:
            break


def _same(first, second):
    return all(np.array_equal(first[key], second[key]) for key in first)


def test_first_observation_does_not_depend_on_history():
    np.random.seed(0)
    env = _env()
    starts = []
    for _ in range(6):
        env.reset()
        starts.append((deepcopy(env.graph), dict(env.vertex_desired_degree)))

    rng = np.random.default_rng(0)
    for graph, desired in starts:
        fresh, _ = _env()._reset_to_state(deepcopy(graph), dict(desired))
        # a different history on the same env before every reset
        for other_graph, other_desired in starts:
            env._reset_to_state(deepcopy(other_graph), dict(other_desired))
            _wander(env, rng, steps=int(rng.integers(1, 12)))
            observation, _ = env._reset_to_state(deepcopy(graph), dict(desired))
            assert _same(observation, fresh)
