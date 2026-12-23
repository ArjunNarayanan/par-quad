"""Surgery at training time: seed ONE move at a badly shaped element, as if the agent took it.

Evaluation already knows how to rescue a regular but badly drawn mesh
(`src/surgery.py`, `utilities/repair_eval.py`): cut the worst element and hand the
state back to the policy, which closes the cut. Most rescues are a vertex insert on
the long side of the worst corner followed by the agent carrying a sheet through
the mesh. Every one of those moves is already in the vocabulary, so the question
this env exists for is whether PPO can learn to make them itself if it is shown,
during training, that they pay.

The env does three things, all at a TRIGGER state -- every face a quad, the vertex
score within `surgery_max_excess` of par, and the minimum shape quality of the
UNTANGLED mesh below `surgery_bar`:

  1. It turns the observation window onto the worst element. At an all-quad mesh
     the sticky-face rule centres the window on the worst VERTEX DEFECT, and on a
     regular mesh that is unrelated to where the quality problem is; on a
     densified curved domain the worst element is often not in the 64-slot window
     at all, so the policy could not act on it if it wanted to.
  2. It computes the ONE seed move at that element (`surgery_rule`) as an ordinary
     linear action index in the new window, valid under the env's own mask.
  3. With probability `surgery_probability` it offers that action as FORCED.
     `src.demo_rollouts.PPOWithDemoRollouts` asks every worker for a forced action
     before each step and, when there is one, overrides the sampled action and
     records the CURRENT policy's log-probability of it -- so the transition
     enters the buffer exactly as if the policy had sampled it, and if the return
     after it beats the critic, PPO raises its probability. Nothing else is
     forced: the agent must close the cut itself.

(1) and (2) happen at every trigger state whether or not the move is forced, so a
forced and an unforced trigger state produce the same observation, and the policy
can learn to take the move on its own where it is not forced. At evaluation
nothing is forced (`model.predict` never asks) but the window still turns.

The episode ENDS at the first all-quad mesh whose untangled minimum quality clears
`surgery_bar` (`surgery_usable_ending`), with the par bonus only if it is also at
par; `surgery_usable_ending: curved` applies that only to domains with arcs, and
straight-sided ones end at par alone. Without it, a usable mesh two off par -- the common curved outcome -- is not an
ending, the monotone vocabulary has no way to leave it alone, and the terminal
reward punishes the agent for the moves it is then forced to make: in a smoke test
of the released agent, 8 of 9 curved episodes ran to the step cap and ended on a
non-quad mesh. With it, "all-quad, near par, below the bar" is exactly the state
that is not an ending, which is the trigger.

The step budget is topped up at a trigger only as far as needed to leave room to
close a sheet through the chosen edge (two moves per quad crossed), since a seed
the agent has no moves left to close teaches nothing.

Costs: the untangler runs only at all-quad states within the excess window whose
LAPLACIAN quality is already below the bar (the untangler never returns worse, so
a Laplacian pass above the bar cannot trigger), and at most `surgery_max_checks`
times an episode beyond what the at-par gate already runs.
"""

import numpy as np

from envs.evaluator_env import EvaluatorAngleEnv

RULES = ("long_side", "auto", "short_side")


class SurgeryEnv(EvaluatorAngleEnv):
    """`EvaluatorAngleEnv` plus a quality-triggered seed move the trainer may force."""

    def __init__(self, *args, surgery_bar=0.3, surgery_max_excess=2,
                 surgery_probability=0.0, surgery_max_per_episode=3,
                 surgery_max_checks=8, surgery_rule="long_side",
                 surgery_recenter=True, surgery_budget=True, surgery_seed=None,
                 surgery_usable_ending=True, open_face_shortfall=False, **kwargs):
        self.surgery_bar = surgery_bar
        self.surgery_max_excess = surgery_max_excess
        self.surgery_probability = surgery_probability
        self.surgery_max_per_episode = surgery_max_per_episode
        self.surgery_max_checks = surgery_max_checks
        self.surgery_rule = surgery_rule
        self.surgery_recenter = surgery_recenter
        self.surgery_budget = surgery_budget
        self.surgery_usable_ending = surgery_usable_ending
        self.open_face_shortfall = open_face_shortfall
        self._surgery_rng = np.random.default_rng(surgery_seed)
        self._clear_surgery_episode()
        super().__init__(*args, **kwargs)

    @classmethod
    def from_config(cls, config):
        env = super().from_config(config)
        env.surgery_bar = config.get("surgery_bar", 0.3)
        env.surgery_max_excess = config.get("surgery_max_excess", 2)
        env.surgery_probability = config.get("surgery_probability", 0.0)
        env.surgery_max_per_episode = config.get("surgery_max_per_episode", 3)
        env.surgery_max_checks = config.get("surgery_max_checks", 8)
        env.surgery_rule = config.get("surgery_rule", "long_side")
        if env.surgery_rule not in RULES:
            raise ValueError(f"surgery_rule must be one of {RULES}")
        env.surgery_recenter = config.get("surgery_recenter", True)
        env.surgery_budget = config.get("surgery_budget", True)
        env.surgery_usable_ending = config.get("surgery_usable_ending", True)
        env.open_face_shortfall = config.get("open_face_shortfall", False)
        # the potential and the defect it is normalised by were computed at the reset
        # inside the constructor, before this flag was set
        if env.open_face_shortfall:
            env.potential = env._compute_potential()
            env.initial_defect = env._capture_initial_defect()
        return env

    # ------------------------------------------------------------------ episode state

    def _clear_surgery_episode(self):
        self.surgery_count = 0          # trigger states this episode (forced or not)
        self.surgery_forced_count = 0
        self.surgery_checks = 0         # extra untangler calls spent on detection
        self.surgery_candidate = None   # the seed move at the current state, if any
        self.pending_forced = None      # the same, when the coin said force it
        self.surgery_last = None        # description of the last trigger, for logs
        self._usable_step = None        # per-step cache of the usable test
        self._usable = False
        self._untangled_q = None        # untangled min quality at this step, if measured

    def _reset_to_state(self, graph, vertex_desired_degree):
        self._clear_surgery_episode()
        return super()._reset_to_state(graph, vertex_desired_degree)

    def next_forced_action_for_self(self):
        demo = self.next_demo_action_for_self()
        if demo is not None:
            return demo
        return self.pending_forced

    # ------------------------------------------------------------------ step

    def step(self, linear_action_index):
        candidate, forced = self.surgery_candidate, self.pending_forced
        self.surgery_candidate = self.pending_forced = None
        action = int(linear_action_index)
        observation, reward, terminated, truncated, info = super().step(action)

        info["surgery_trigger"] = candidate is not None
        info["surgery_forced"] = forced is not None and action == forced
        # the policy chose the seed move itself at a state where it was not forced
        info["surgery_adopted"] = (candidate is not None and forced is None
                                   and action == candidate)
        if forced is not None and action == forced:
            self.surgery_forced_count += 1

        if not terminated and not self.exception_occurred:
            try:
                changed = self._detect_trigger()
            except Exception:
                # detection is advisory; never let it end an episode
                changed, self.surgery_candidate, self.pending_forced = True, None, None
            if changed:
                observation = self._get_obs()
        if terminated or truncated:
            info["surgery_episode_triggers"] = self.surgery_count
            info["surgery_episode_forced"] = self.surgery_forced_count
            info["curved"] = bool(getattr(self.graph, "boundary_arcs", None))
            if not self.exception_occurred and self.global_face_score == 0:
                info["final_quality"] = float(self.min_element_quality())
        return observation, reward, terminated, truncated, info

    # ------------------------------------------------------------------ reward

    def quality_shortfall(self):
        """`AngleEnv.quality_shortfall`, with every UNFINISHED face charged as a
        failed element (`open_face_shortfall`).

        SUPERSEDED: the base measure now judges every face by its own corners,
        which closes the same hole without a flat fee. Kept only so older configs
        that set it still load; new configs leave it off.

        The parent measures only faces that are already quads, so opening a badly
        shaped quad REMOVES its charge, and leaving it open costs only the face
        term. At w_q 20 under the min aggregate, closing the last face with a quad at
        0.1 costs 20 * 0.3 = 6 units, leaving two pentagons about 2 plus a vertex
        defect: an unfinished mesh beat a finished one. Measured: by 1.0M the forced
        arm's curved completion fell 38 -> 19 of 48 while every mesh it did finish
        was usable -- and every forced seed move, which opens the worst quad, was
        paid for doing so.

        Charged at the full bar (`quality_threshold`, the shortfall of an element of
        quality zero): under `min`, the shortfall is at least the bar while any face
        is open; under `sum`, each open face adds the bar. Opening a quad then never
        lowers the charge, finishing is always paid unless the element is inverted,
        and a surgery pays exactly when it ends in a better mesh.
        """
        base = super().quality_shortfall()
        if not self.open_face_shortfall:
            return base
        target = self.face_desired_degree
        open_faces = sum(1 for f in self.graph.face_list()
                         if self.graph.face_degree(f) != target)
        if not open_faces:
            return base
        if self.quality_aggregate == "sum":
            return base + self.quality_threshold * open_faces
        return max(base, self.quality_threshold)

    # ------------------------------------------------------------------ detection

    def usable_now(self):
        """All-quad, and the minimum shape quality clears `surgery_bar` after
        untangling. Untangles IN PLACE, as the at-par gate does (the untangler never
        returns something worse than it was handed). Cached per step.

        Cheap paths first: a Laplacian mesh already above the bar is usable without
        the untangler (it can only raise the minimum); a mesh further than
        `surgery_max_excess` from par is judged on the Laplacian alone, since it
        cannot trigger a surgery either way; and beyond `surgery_max_checks` extra
        untangler calls an episode the Laplacian judges everything but par states.
        """
        if self._usable_step == self.num_steps:
            return self._usable
        self._usable_step = self.num_steps
        self._usable, self._untangled_q = False, None
        if self.exception_occurred or self.global_face_score != 0:
            return False
        if self.min_element_quality() >= self.surgery_bar:
            self._usable = True
            return True
        if abs(self.global_vertex_score - self.par) > self.surgery_max_excess:
            return False
        if self.is_topologically_at_par():
            # the at-par gate untangles this state in place (and caches its verdict)
            self.is_at_par()
        elif self.surgery_checks < self.surgery_max_checks:
            self.surgery_checks += 1
            from src.geo2d_bridge import resmooth_env
            try:
                resmooth_env(self, iters=self.untangle_iterations, method="optimize",
                             slide=self.evaluator_slide,
                             warm_start=self.warm_start_iterations)
            except Exception:
                pass
        else:
            return False
        self._untangled_q = float(self.min_element_quality())
        self._usable = self._untangled_q >= self.surgery_bar
        return self._usable

    def is_terminated(self):
        if super().is_terminated():
            return True
        if not self.surgery_usable_ending:
            return False
        if self.surgery_usable_ending == "curved" and not self.graph.boundary_arcs:
            # on a straight-sided domain only par ends the episode: par is reachable
            # at usable quality there (96/96 for the released agent), and ending at
            # the first usable mesh cut off the par one behind it -- measured, at
            # par on the straight suites fell 95 -> 74-78 of 96 by 0.5M in both arms
            return False
        return bool(self.usable_now())

    def _detect_trigger(self):
        """Set `surgery_candidate` / `pending_forced` for the state just reached
        (which `step` has already found not to be an ending).

        Returns True when the observation has to be rebuilt (the window moved)."""
        if self.surgery_count >= self.surgery_max_per_episode:
            return False
        if self.global_face_score != 0:
            return False
        if abs(self.global_vertex_score - self.par) > self.surgery_max_excess:
            return False
        self.usable_now()
        quality = self._untangled_q
        if quality is None or quality >= self.surgery_bar:
            return False
        choice = self.choose_surgery()
        if choice is None:
            return False
        half_edge, local, note = choice
        linear = self._action_in_window(half_edge, local)
        if linear is None:
            return True
        self.surgery_count += 1
        self.surgery_candidate = linear
        self.surgery_last = f"{note} q {quality:+.3f}"
        if self.surgery_budget:
            self._top_up_budget(half_edge)
        if self.surgery_probability > 0 and self._surgery_rng.random() < self.surgery_probability:
            self.pending_forced = linear
        return True

    def _action_in_window(self, half_edge, local):
        """The linear action for (half_edge, local) in the window, turning the
        window onto `half_edge` first when `surgery_recenter` is set. None when it
        cannot be expressed or the mask refuses it."""
        if self.surgery_recenter:
            self.template_center = half_edge
            self._remember_center_face()
            self._build_template()
        slot = self.half_edge_to_index.get(half_edge)
        if slot is None:
            return None
        linear = slot * self.num_actions_per_half_edge + local
        if not self.is_valid_action(linear):
            return None
        return int(linear)

    def _top_up_budget(self, half_edge):
        from src.surgery import sheet_edges
        try:
            crossed = sheet_edges(self.graph, half_edge)
        except Exception:
            crossed = None
        need = 2 * (len(crossed) if crossed else 4) + 2
        remaining = self.max_steps - self.num_steps
        if remaining < need:
            self.max_steps += need - remaining

    # ------------------------------------------------------------------ the move

    def _corner_sides(self, h):
        """(la, lb, prev): lengths of the corner's two sides at source(h)."""
        g = self.graph
        prev = g.previous_half_edge(h)
        c = np.asarray(g.vertex_coordinate(g.source_vertex(h, tag=False)), float)
        a = np.asarray(g.vertex_coordinate(g.target_vertex(h, tag=False)), float) - c
        b = np.asarray(g.vertex_coordinate(g.source_vertex(prev, tag=False)), float) - c
        return float(np.linalg.norm(a)), float(np.linalg.norm(b)), prev

    def choose_surgery(self):
        """(half_edge, local action, note) of the seed move at the worst corner.

        `long_side`: a vertex insert on the longer of the worst corner's two
        sides -- the start of a sheet through the element, which the agent has to
        carry. `short_side`: the other side. Each falls back to the other side when
        the mask refuses it, and never to a chord. `auto`: `repair_eval.forced_move`'s
        rule -- long side when the corner is thin (aspect >= 2), otherwise the
        quad's diagonal from the corner.

        Measured before training (`utilities/surgery_move_study.py`, 33 trigger
        states of the released agent on curved training-seed domains): a seed
        insert on the long side reaches a usable mesh at no worse regularity on
        23 of 33 (the far end of the same sheet, 25), the short side 21, and a
        diagonal 0 -- a chord in a quad adds four defects every time, including on
        the 8 low-aspect corners `auto` would send to it.
        """
        g = self.graph
        corners = g.corner_shape_qualities()
        if not corners:
            return None
        h = min(corners, key=corners.get)
        la, lb, prev = self._corner_sides(h)
        aspect = max(la, lb) / max(min(la, lb), 1e-12)
        long_edge, short_edge = (h, prev) if la >= lb else (prev, h)
        insert = self._insert_vertex_action
        options = []
        if self.surgery_rule == "auto" and aspect < 2.0:
            options.append((h, 0, "chord"))
        if self.surgery_rule == "short_side":
            options.append((short_edge, insert, "insert-short"))
        options += [(long_edge, insert, "insert-long"), (short_edge, insert, "insert-short")]
        for half_edge, local, note in options:
            if local < self.max_edge_addition_steps:
                if not g.is_valid_chord_insert(half_edge, self.chord_steps(local),
                                               self.min_face_degree):
                    continue
                if self.mask_flat_quads and self._chord_closes_flat_quad(
                        half_edge, self.chord_steps(local)):
                    continue
            elif self.mask_flat_quads and self._insert_closes_flat_quad(half_edge):
                continue
            return half_edge, local, f"{note} aspect {aspect:.1f}"
        return None
