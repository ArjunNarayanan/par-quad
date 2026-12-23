"""`curved_max_steps_factor` sets the budget on domains with arcs and nowhere else."""

import os
import sys
from copy import deepcopy

sys.path.append(os.getcwd())

from envs.global_angle_env import AngleEnv  # noqa: E402
from src.curved_levels import make_domain  # noqa: E402
from src.tiler import Tiler  # noqa: E402


class _Fixed:
    def __init__(self, graph, desired):
        self.graph, self.desired = graph, desired

    def __call__(self):
        return deepcopy(self.graph), dict(self.desired)


def _env(graph, desired, **kwargs):
    return AngleEnv(face_desired_degree=4, graph_initializer=_Fixed(graph, desired),
                    template_size=64, resample_if_at_par=False, max_steps_factor=3.0,
                    min_max_steps=1, **kwargs)


def _square():
    coords = {0: [0.0, 0.0], 1: [2.0, 0.0], 2: [2.0, 1.0], 3: [1.0, 1.0], 4: [1.0, 2.0], 5: [0.0, 2.0]}
    return Tiler.from_face_loops([[0, 1, 2, 3, 4, 5]], coords), {0: 2, 1: 2, 2: 2, 3: 4, 4: 2, 5: 2}


def test_curved_domain_takes_the_curved_factor():
    graph, desired = make_domain("Fingertip")(90.0)
    env = _env(graph, desired, curved_max_steps_factor=6.0)
    env.reset()
    assert env.max_steps == 6 * graph.number_of_half_edges()


def test_straight_domain_keeps_the_plain_factor():
    graph, desired = _square()
    env = _env(graph, desired, curved_max_steps_factor=6.0)
    env.reset()
    assert env.max_steps == 3 * graph.number_of_half_edges()


def test_off_by_default():
    graph, desired = make_domain("Fingertip")(90.0)
    env = _env(graph, desired)
    env.reset()
    assert env.max_steps == 3 * graph.number_of_half_edges()
