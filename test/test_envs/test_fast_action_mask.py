"""The fast paths behind `step` must agree with the slow ones they replace.

`_build_face_degree_mask` builds the default vocabulary's mask from one face
lookup per template slot instead of one `is_valid_action` call per action, and
`Tiler.is_half_edge` answers from the `half_edges` index instead of networkx.
Both are equalities, not approximations, so these tests hold them to the
reference implementations on live states of random episodes -- including the
digon mapping, a longer chord reach and a hole domain.
"""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.getcwd())

import envs.polygon_utils as utils  # noqa: E402
from envs.environment_initializers import RandomPolygon, SquareHole  # noqa: E402
from envs.global_angle_env import AngleEnv  # noqa: E402


def _reference_mask(env):
    """The per-action loop, which is the definition."""
    mask = np.full(env.total_num_actions_in_template, -np.inf, dtype=np.float32)
    for slot in range(len(env.index_to_half_edge)):
        for local in range(env.num_actions_per_half_edge):
            index = slot * env.num_actions_per_half_edge + local
            if env.is_valid_action(index):
                mask[index] = 0.0
    return mask


def _walk(env, rng, steps=80):
    """Yield the env at every state of random episodes."""
    observation, _ = env.reset()
    for _ in range(steps):
        yield observation
        valid = np.flatnonzero(np.isfinite(observation["mask"]))
        if not len(valid):
            break
        observation, _, terminated, truncated, _ = env.step(int(rng.choice(valid)))
        if terminated or truncated:
            observation, _ = env.reset()


def _env(initializer=None, **kwargs):
    return AngleEnv(
        face_desired_degree=4,
        graph_initializer=initializer or RandomPolygon(range(6, 14), utils.average_face_angle(4)),
        template_size=48,
        max_steps_factor=6.0,
        **kwargs,
    )


@pytest.mark.parametrize("kwargs", [
    {},
    {"allow_digon": True},
    {"max_edge_addition_steps": 5},
])
def test_fast_mask_equals_the_per_action_loop(kwargs):
    env = _env(**kwargs)
    assert env._mask_is_face_degree_only()
    rng = np.random.default_rng(0)
    for observation in _walk(env, rng, steps=150):
        np.testing.assert_array_equal(observation["mask"], _reference_mask(env))


def test_fast_mask_on_a_hole_domain():
    env = _env(SquareHole(utils.average_face_angle(4)))
    rng = np.random.default_rng(1)
    for observation in _walk(env, rng, steps=80):
        np.testing.assert_array_equal(observation["mask"], _reference_mask(env))


def test_the_slow_path_is_kept_where_validity_needs_more_than_face_degree():
    assert not _env(allow_delete=True)._mask_is_face_degree_only()
    assert not _env(mask_flat_quads=True)._mask_is_face_degree_only()


def test_half_edge_index():
    """`half_edges` holds exactly the half-edge and boundary nodes of the graph,
    which is what lets `is_half_edge` skip networkx."""
    env = _env(allow_delete=True)
    rng = np.random.default_rng(2)
    for _ in _walk(env, rng, steps=150):
        graph = env.graph
        nodes = {n for n, data in graph.nodes(data=True)
                 if data.get("type") in ("half_edge", "boundary")}
        assert nodes == set(graph.half_edges)
        for node in list(graph.half_edges) + graph.vertex_list() + graph.face_list():
            expected = graph.has_node(node) and graph.nodes[node].get("type") == "half_edge"
            assert graph.is_half_edge(node) == expected
        assert not graph.is_half_edge(None)
