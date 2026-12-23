"""Training-time surgery: the trigger, the seed move, the forced action, the ending.

A 10 x 1 rectangle meshed as ONE quad is the smallest trigger state there is: every
face a quad, at par (four corners wanting two), and a shape quality of
2*10 / (100 + 1) = 0.198 that no smoother can raise, since all four vertices are
pinned corners. Cutting it once across the middle gives two 5 x 1 quads at
10 / 26 = 0.385, still at par -- the usable ending.
"""

import os
import sys
import numpy as np

sys.path.append(os.getcwd())

from envs.surgery_env import SurgeryEnv  # noqa: E402
from src.tiler import Tiler  # noqa: E402

WANTS = {0: 2, 1: 2, 2: 2, 3: 2}


class _Slab:
    def __call__(self):
        coordinates = {0: [0.0, 0.0], 1: [10.0, 0.0], 2: [10.0, 1.0], 3: [0.0, 1.0]}
        return Tiler.from_face_loops([[0, 1, 2, 3]], coordinates), dict(WANTS)


def _env(**kwargs):
    return SurgeryEnv(face_desired_degree=4, graph_initializer=_Slab(), template_size=32,
                      max_steps_factor=4.0, resample_if_at_par=False, quality_metric="shape",
                      degeneracy_threshold=0.3, **kwargs)


def test_the_slab_is_not_an_ending_and_triggers():
    env = _env(surgery_probability=1.0)
    env.reset()
    assert env.global_face_score == 0 and env.is_topologically_at_par()
    assert not env.terminated, "a par mesh below the bar is not done"
    assert env._detect_trigger()
    linear = env.surgery_candidate
    assert linear is not None and env.pending_forced == linear
    assert env.next_forced_action_for_self() == linear
    assert np.isfinite(env._get_obs()["mask"][linear]), "the seed move must be a valid action"
    half_edge, local = env._linear_action_index_to_half_edge_and_action(linear)
    assert local == env._insert_vertex_action
    a = np.asarray(env.graph.vertex_coordinate(env.graph.source_vertex(half_edge, tag=False)))
    b = np.asarray(env.graph.vertex_coordinate(env.graph.target_vertex(half_edge, tag=False)))
    assert np.linalg.norm(b - a) > 5.0, "insert-long must cut the LONG side"


def test_the_forced_step_is_reported_and_opens_the_quad():
    env = _env(surgery_probability=1.0)
    env.reset()
    env._detect_trigger()
    linear = env.pending_forced
    _, _, terminated, _, info = env.step(linear)
    assert info["surgery_forced"] and info["surgery_trigger"]
    assert not info["surgery_adopted"]
    assert env.global_face_score > 0 and not terminated
    assert env.pending_forced is None and env.surgery_count == 1


def test_unforced_trigger_offers_nothing_to_force():
    env = _env(surgery_probability=0.0)
    env.reset()
    env._detect_trigger()
    assert env.surgery_candidate is not None
    assert env.next_forced_action_for_self() is None
    _, _, _, _, info = env.step(env.surgery_candidate)
    assert info["surgery_adopted"] and not info["surgery_forced"]


def test_two_squat_quads_are_the_usable_ending():
    env = _env()
    env.reset()
    coordinates = {0: [0.0, 0.0], 1: [10.0, 0.0], 2: [10.0, 1.0], 3: [0.0, 1.0],
                   4: [5.0, 0.0], 5: [5.0, 1.0]}
    graph = Tiler.from_face_loops([[0, 4, 5, 3], [4, 1, 2, 5]], coordinates)
    env._reset_to_state(graph, {**WANTS, 4: 3, 5: 3})
    assert env.is_topologically_at_par()
    assert env.terminated and env.is_at_par()


def test_the_budget_leaves_room_to_close_the_sheet():
    env = _env(surgery_probability=1.0)
    env.reset()
    env.num_steps = env.max_steps - 1
    env._detect_trigger()
    assert env.max_steps - env.num_steps >= 4


def test_no_trigger_off_par_beyond_the_window():
    env = _env(surgery_max_excess=0)
    env.reset()
    env.vertex_desired_degree = {**WANTS, 0: 3}
    env.vertex_desired_options = env._compute_desired_options()
    env._update_scores_on_reset()
    env.par = 0
    env._usable_step = None
    assert not env._detect_trigger()
    assert env.surgery_candidate is None


def test_max_per_episode_is_respected():
    env = _env(surgery_max_per_episode=1)
    env.reset()
    assert env._detect_trigger()
    env.surgery_candidate = None
    env._usable_step = None
    assert not env._detect_trigger()


def test_reset_forgets_the_last_episode():
    env = _env(surgery_probability=1.0)
    env.reset()
    env._detect_trigger()
    env.reset()
    assert env.surgery_count == 0 and env.pending_forced is None
    assert env.surgery_candidate is None


def test_curved_only_ending_leaves_straight_domains_to_par():
    env = _env(surgery_usable_ending="curved")
    env.reset()
    coordinates = {0: [0.0, 0.0], 1: [10.0, 0.0], 2: [10.0, 1.0], 3: [0.0, 1.0],
                   4: [5.0, 0.0], 5: [5.0, 1.0]}
    graph = Tiler.from_face_loops([[0, 4, 5, 3], [4, 1, 2, 5]], coordinates)
    # usable (0.385), par still 0, vertex score 2 (wants 4 and 2 where degree is 3), no arcs
    env._reset_to_state(graph, {**WANTS, 4: 4, 5: 2})
    assert env.global_face_score == 0 and not env.is_topologically_at_par()
    assert env.usable_now() and not env.terminated


def test_opening_a_bad_quad_does_not_lower_the_quality_charge():
    env = _env(open_face_shortfall=True, quality_potential_weight=20.0,
               surgery_probability=1.0)
    env.reset()
    before = env.quality_shortfall()
    assert 0.19 < before < 0.21          # 0.4 - 0.198
    env._detect_trigger()
    env.step(env.pending_forced)
    assert env.global_face_score > 0
    assert env.quality_shortfall() >= env.quality_threshold > before


def test_without_the_flag_the_base_measure_closes_the_hole():
    """The hole `open_face_shortfall` patched -- opening the only quad dropped the
    charge to 0 -- is closed in the base env now that every face is measured: the
    inserted vertex sits at a flat corner, so the open face carries the full bar."""
    env = _env(quality_potential_weight=20.0, surgery_probability=1.0)
    env.reset()
    before = env.quality_shortfall()
    env._detect_trigger()
    env.step(env.pending_forced)
    assert env.global_face_score > 0
    assert env.quality_shortfall() >= before