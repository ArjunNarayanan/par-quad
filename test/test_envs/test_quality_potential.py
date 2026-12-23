"""Element quality as part of the objective, not just a parting charge.

The objective this supports is "get as close to par as you can while keeping
the mesh usable", which is not the same as "reach par". It has to be different
because on some domains par is not reachable at all -- the par-0 mesh of several
curved outlines inverts, so chasing par there chases a mesh no smoother can
draw (see `utilities/build_par0_mesh.py`).
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _env(weight, **extra):
    from copy import deepcopy

    from envs.environment_initializers import SquareHole
    from envs.global_angle_env import AngleEnv

    graph, desired = SquareHole(90)()
    holder = {"g": deepcopy(graph), "d": dict(desired)}

    class Fixed:
        n = len(desired)

        def __call__(self):
            return deepcopy(holder["g"]), dict(holder["d"])

    return AngleEnv(4, Fixed(), template_size=96, resample_if_at_par=False,
                    quality_potential_weight=weight, **extra)


class TestQualityPotential(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(_env(0.0).quality_potential_weight, 0.0)

    def test_an_unfinished_mesh_is_judged_too(self):
        """Deliberate inversion of the old contract, 2026-09-22.

        This used to assert the opposite -- that a raw polygon carries no
        shortfall, because "that is not a mesh". True, but it made an
        UNFINISHED mesh score BETTER on the quality axis than a finished one,
        since a face that is not yet a quad contributed nothing. With quality
        in the potential that is a standing incentive to stall: closing a face
        buys 2/d0 of face score, and if the new quad drops the worst corner by
        more than about 2/w_q, refusing to close it pays better.

        The reflex corner the old test was protecting against is harmless in a
        potential, where only DIFFERENCES are rewarded. It is kept out of
        `initial_defect` by `_topological_potential` instead.
        """
        weighted = _env(4.0)
        weighted.reset()
        self.assertGreater(weighted.global_face_score, 0)
        self.assertGreater(weighted.quality_shortfall(), 0.0,
                           "a raw polygon has real shortfall and must be charged")

    def test_initial_defect_ignores_the_quality_term(self):
        """Otherwise the normaliser moves when quality_potential_weight does."""
        light, heavy = _env(0.0), _env(20.0)
        light.reset()
        heavy.reset()
        self.assertAlmostEqual(light.initial_defect, heavy.initial_defect, places=9,
                               msg="initial_defect must count topological defects "
                                   "only; a raw polygon now carries ~1.4 of "
                                   "shortfall and would inflate it")

    def test_it_charges_from_the_first_finished_face(self):
        """Not gated on the WHOLE mesh being done.

        Gating on `face_score == 0` made the term exactly zero until the mesh
        was already complete, so the agent got no guidance on how to finish --
        only that finishing paid. Measuring the faces that ARE quads gives the
        signal from the first one onwards and still never judges an unfinished
        face.
        """
        env = _env(3.0)
        env.reset()
        env.quality_threshold = 0.4
        # one perfect quad and one poor one: the poor corner must be felt
        env._target_face_qualities = lambda: [1.0, 1.0, 1.0, 0.1]
        env.quality_aggregate = "min"
        self.assertAlmostEqual(env.quality_shortfall(), 0.4 - 0.1, places=12)

    def test_the_aggregates_differ_as_documented(self):
        env = _env(3.0)
        env.reset()
        env.quality_threshold = 0.4
        # three fine corners and one bad one
        env._target_face_qualities = lambda: [1.0, 1.0, 1.0, 0.0]
        worst, average = 0.4, 0.4 / 4
        env.quality_aggregate = "min"
        self.assertAlmostEqual(env.quality_shortfall(), worst, places=12)
        env.quality_aggregate = "mean"
        self.assertAlmostEqual(env.quality_shortfall(), average, places=12)
        env.quality_aggregate = "min+mean"
        self.assertAlmostEqual(env.quality_shortfall(),
                               0.7 * worst + 0.3 * average, places=12)
        # and "mean" is the one that notices a SECOND poor element
        env.quality_aggregate = "mean"
        one_bad = env.quality_shortfall()
        env._target_face_qualities = lambda: [1.0, 1.0, 0.0, 0.0]
        self.assertGreater(env.quality_shortfall(), one_bad)
        env.quality_aggregate = "min"
        env._target_face_qualities = lambda: [1.0, 1.0, 1.0, 0.0]
        only_worst = env.quality_shortfall()
        env._target_face_qualities = lambda: [1.0, 1.0, 0.0, 0.0]
        self.assertAlmostEqual(env.quality_shortfall(), only_worst, places=12,
                               msg="min cannot see a second poor element, which "
                                   "is exactly why it is a weak reward")

    def test_the_terminal_charge_is_not_applied_twice(self):
        """With the shortfall in the potential, the end-of-episode charge goes."""
        import inspect

        from envs.global_angle_env import AngleEnv
        source = inspect.getsource(AngleEnv.step)
        self.assertIn("not self.quality_potential_weight", source,
                      "the terminal quality charge must be skipped when the "
                      "shortfall is already telescoping through the potential")


if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.mark.parametrize("aggregate", ["min", "min+mean", "sum"])
def test_opening_a_bad_quad_never_lowers_the_charge(aggregate):
    """The loophole, under every aggregate that carries the worst element in
    full: a 10 x 1 slab meshed as one quad (shape quality 0.198) opened by a
    vertex on its long side. The new vertex sits at a flat corner, so the open
    face is charged at least as much.

    `mean` is left out on purpose and cannot have this guarantee: splitting the
    long side genuinely improves the two corners beside it (aspect 10 -> 5,
    0.198 -> 0.385), and averaging dilutes the new flat corner, so the charge
    falls 0.202 -> 0.167. That is the same property that made a pure mean erode
    the worst element in `curved-dense-v1`; no live config uses it."""
    from copy import deepcopy
    from envs.global_angle_env import AngleEnv
    from src.tiler import Tiler

    class Slab:
        def __call__(self):
            coordinates = {0: [0.0, 0.0], 1: [10.0, 0.0], 2: [10.0, 1.0], 3: [0.0, 1.0]}
            return Tiler.from_face_loops([[0, 1, 2, 3]], coordinates), {0: 2, 1: 2, 2: 2, 3: 2}

    env = AngleEnv(face_desired_degree=4, graph_initializer=Slab(), template_size=32,
                   resample_if_at_par=False, quality_metric="shape",
                   quality_potential_weight=20.0, quality_aggregate=aggregate,
                   smooth_iterations=0)
    env.reset()
    before = env.quality_shortfall()
    assert before > 0.19
    graph = deepcopy(env.graph)
    long_side = next(h for h in graph.half_edge_list()
                     if abs(graph.vertex_coordinate(graph.target_vertex(h, tag=False))[0]
                            - graph.vertex_coordinate(graph.source_vertex(h, tag=False))[0]) > 5)
    graph.insert_vertex(long_side)
    env.graph = graph
    env._update_half_edge_angles()
    assert env.global_l1_face_score() > 0
    assert env.quality_shortfall() >= before - 1e-9
