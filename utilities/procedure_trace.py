"""Trace the paper's evaluation procedure on one domain, for the running-example figure.

    venv/bin/python utilities/procedure_trace.py -suite polycube -draw 4 -n 24 -rollout_seeds 0,4,5 \
        -replay_prior -out out/running-example
    venv/bin/python utilities/procedure_trace.py -suite curved-holes -draw 33 -n 48 -densify 45 \
        -rollout_seeds 0-9 -out out/running-example

The procedure is `score_quality_objective.py`'s (best of 1 greedy + 4 sampled rollouts at a 6x
budget; every all-quadrilateral state untangled and ranked quality first; split-and-continue
repair, up to 3 rounds below q 0.3), re-implemented step for step so that it can record:

* every state of every attempt, after the move's Laplace sweeps and (coordinates only) before;
* every all-quadrilateral candidate before and after the untangling smoother;
* the selected mesh, the repair move (its worst corner and any inserted vertex), the winning
  continuation, and the final mesh.

The scorer seeds the sampled rollouts once per suite run, so the domains before `-draw` consume
random numbers. `-replay_prior` runs the whole procedure on them first, which reproduces the
paper's run exactly when that run scored this suite alone (the in-distribution and larger-set
runs did; the curved runs, split across processes by `score_parallel.py`, did not). Without it, each seed is a fresh draw of
the sampled attempts. One pickle per seed: `<suite>.draw<NNN>.seed<S>.trace.pkl`.
"""
import argparse
import os
import pickle
import random
import sys
from copy import deepcopy

import numpy as np

sys.path.append(os.getcwd())

CONFIG = "models/paper-2026-09-24/pinwheel-mitq-e2e-v1.config.yml"
CHECKPOINT = "models/paper-2026-09-24/pinwheel-mitq-e2e-v1-4M.zip"

HOOK = {"on": False, "pre": None}


def install_smoothing_hook():
    """Record vertex coordinates just before every per-move Laplace smoothing call."""
    from src.tiler import Tiler
    original = Tiler.smooth_vertices
    if getattr(original, "_traced", False):
        return

    def traced(self, *a, **k):
        if HOOK["on"]:
            HOOK["pre"] = {v: np.array(self.vertex_coordinate(v), float) for v in self.vertex_list(tag=False)}
        return original(self, *a, **k)
    traced._traced = True
    Tiler.smooth_vertices = traced


def install_slit_override(specs):
    """Override where a hole's slit goes, for figures: `specs` maps a hole centroid (x, y) to a
    direction (dx, dy). That hole's slit leaves from its vertex furthest along the direction
    and runs along it to the first boundary point the ray meets: an existing boundary vertex on
    the ray, or the foot of a mid-edge split. Every other hole keeps the default placement, so
    the suite's other domains (and their draw indices) are unchanged."""
    import src.geo2d_bridge as gb
    original = gb._place_slit

    def placed(coordinates, loop, hole_ids, outer, holes, obstacles, angles=None, target_angle=90.0,
               margin=0.08, arcs=None):
        centroid = np.mean([coordinates[i] for i in hole_ids], axis=0)
        for (cx, cy), direction in specs.items():
            if np.linalg.norm(centroid - np.array([cx, cy])) > 1e-6:
                continue
            d = np.asarray(direction, float) / np.linalg.norm(direction)
            j = int(np.argmax([coordinates[i] @ d for i in hole_ids]))
            origin = coordinates[hole_ids[j]]
            options = []
            for position, vertex in enumerate(loop):
                rel = coordinates[vertex] - origin
                along = float(rel @ d)
                if along > 1e-9 and abs(rel[0] * d[1] - rel[1] * d[0]) < 1e-6 * max(along, 1.0):
                    if loop.count(vertex) == 1:
                        options.append((along, "vertex", position, None))
                after = loop[(position + 1) % len(loop)]
                entry = (arcs.get((vertex, after)) or arcs.get((after, vertex))) if arcs else None
                if entry is not None:
                    arc, start = entry
                    foot = np.asarray(arc.project(origin), float)
                    t = arc.fraction_of(foot)
                    if start != vertex:
                        t = 1.0 - t
                else:
                    foot, t = gb._foot_on_segment(origin, coordinates[vertex], coordinates[after])
                if foot is None or not (margin < t < 1 - margin):
                    continue
                rel = foot - origin
                along = float(rel @ d)
                if along > 1e-9 and abs(rel[0] * d[1] - rel[1] * d[0]) < 1e-6 * max(along, 1.0):
                    options.append((along, "split", position, foot))
            for along, kind, position, extra in sorted(options, key=lambda o: o[0]):
                a = extra if kind == "split" else coordinates[loop[position]]
                probe = a + (origin - a) * 1e-6 if kind == "split" else a
                if any(gb._segments_cross(probe, origin, c, e) for c, e in obstacles):
                    continue
                return kind, position, j, extra
            raise ValueError(f"no slit along {direction} from the hole at {(cx, cy)}")
        return original(coordinates, loop, hole_ids, outer, holes, obstacles, angles=angles,
                        target_angle=target_angle, margin=margin, arcs=arcs)
    gb._place_slit = placed


def snapshot(env, graph=None, pre=None):
    from src.geo2d_bridge import tiler_faces
    g = env.graph if graph is None else graph
    nodes, elements, index = tiler_faces(g)
    nodes = np.asarray(nodes, float)
    if pre is not None:
        nodes = nodes.copy()
        for v, i in index.items():
            if v in pre:
                nodes[i] = pre[v]
    corner = g.corner_shape_qualities()
    face_quality = []
    for face in g.face_list():
        loop = g.generate_half_edge_face_loop(g.first_face_halfedge(face))
        values = [corner[h] for h in loop if h in corner]
        face_quality.append(float(min(values)) if values else 1.0)
    all_quad = all(len(e) == 4 for e in elements)
    vertices = []
    for v, i in index.items():
        degree = int(g.vertex_degree(v))
        wants = (degree,)
        if all_quad:
            try:
                wants = tuple(int(w) for w in env.desired_degrees(v))
            except Exception:
                wants = (3,) if g.is_boundary_vertex(v) else (4,)
        vertices.append(dict(node=i, vertex=int(v), degree=degree, wants=wants))
    return dict(nodes=nodes, elements=[list(e) for e in elements], face_quality=face_quality,
                vertices=vertices, index={int(v): int(i) for v, i in index.items()})


def rollouts(env, model, n_samples, trace, start=None, wants=None, label="attempt"):
    """greedy + n_samples rollouts; returns [(excess, graph, (trial, step))] of all-quad states."""
    found = []
    for trial in range(n_samples + 1):
        if start is None:
            observation, _ = env.reset()
        else:
            s = deepcopy(start)
            observation, _ = env._reset_to_state(s, wants(s))
        states = [] if trace is not None else None
        if states is not None:
            states.append(dict(post=snapshot(env), pre=None))
        done = False
        step = 0
        while True:
            if int(env.global_face_score) == 0:
                found.append((abs(int(env.global_vertex_score) - env.par), deepcopy(env.graph), (trial, step)))
            if done:
                break
            action, _ = model.predict(observation, deterministic=(trial == 0))
            HOOK["on"] = states is not None
            HOOK["pre"] = None
            observation, _, done, truncated, _ = env.step(action)
            HOOK["on"] = False
            done = done or truncated
            step += 1
            if states is not None:
                post = snapshot(env)
                pre = snapshot(env, pre=HOOK["pre"]) if HOOK["pre"] is not None else None
                states.append(dict(post=post, pre=pre))
        if trace is not None:
            trace.setdefault(label, []).append(states)
    return found


def untangle(env, graph, wants=None):
    from src.geo2d_bridge import resmooth_env
    env.graph = graph
    env._update_half_edge_angles()
    if wants is not None:
        env.vertex_desired_degree = wants(graph)
        env.vertex_desired_options = env._compute_desired_options()
    try:
        resmooth_env(env)
    except Exception:
        pass
    return float(env.min_element_quality())


def procedure(env, model, desired, args, trace=None):
    from utilities.repair_eval import forced_move, wants_for
    candidates = rollouts(env, model, args.n_samples, trace)
    best = None
    for excess, graph, where in candidates:
        before = None
        if trace is not None:
            # degree targets for marking irregular vertices: the domain's own plus the env's rule
            # for vertices a move added (the env's table is stale across attempts); display only
            env.graph = graph
            env._update_half_edge_angles()
            env.vertex_desired_degree = wants_for(env, graph, dict(desired))
            env.vertex_desired_options = env._compute_desired_options()
            before = snapshot(env, graph)
        q = untangle(env, graph)
        key = (0, -q, excess)
        if trace is not None:
            trace.setdefault("candidates", []).append(dict(where=where, excess=excess, q=q, before=before,
                                                           after=snapshot(env)))
        if best is None or key < best[0]:
            best = (key, deepcopy(env.graph), where)
    if best is None:
        return None
    if trace is not None:
        trace["selected"] = dict(where=best[2], q=-best[0][1], excess=best[0][2])
    base = dict(desired)
    wants = lambda g: wants_for(env, g, base)
    cur_q, cur_e, cur_g = -best[0][1], best[0][2], best[1]
    rounds = 0
    for _ in range(args.repair_rounds):
        if cur_q >= args.repair_bar:
            break
        trial_graph = deepcopy(cur_g)
        corners = trial_graph.corner_shape_qualities()
        h = min(corners, key=corners.get)
        worst_vertex = trial_graph.source_vertex(h, tag=False)
        before_vertices = set(trial_graph.vertex_list(tag=False))
        before = snapshot(env, trial_graph) if trace is not None else None
        try:
            description = forced_move(env, trial_graph, 2.0)
        except Exception:
            break
        rounds += 1
        new = [int(v) for v in trial_graph.vertex_list(tag=False) if v not in before_vertices]
        record = None
        if trace is not None:
            record = dict(description=description, worst_vertex=int(worst_vertex),
                          worst_q=float(corners[h]), new_vertices=new, before=before,
                          after_move=snapshot(env, trial_graph), label=f"repair{rounds}")
        found = rollouts(env, model, args.n_samples, trace, start=trial_graph, wants=wants,
                         label=f"repair{rounds}")
        improved = None
        for e1, g1, where in found:
            q1 = untangle(env, g1, wants)
            if (q1, -e1) > (cur_q, -cur_e):
                cur_q, cur_e, cur_g = q1, e1, deepcopy(env.graph)
                improved = where
        if record is not None:
            record.update(winner=improved, q=cur_q, excess=cur_e)
            trace.setdefault("repairs", []).append(record)
    env.graph = cur_g
    env._update_half_edge_angles()
    env.vertex_desired_degree = wants(cur_g)
    env.vertex_desired_options = env._compute_desired_options()
    if trace is not None:
        trace["final"] = dict(mesh=snapshot(env), q=cur_q, excess=cur_e, par=int(env.par), rounds=rounds)
    return dict(q=cur_q, excess=cur_e, rounds=rounds, elements=int(env.graph.number_of_faces()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-suite", required=True)
    p.add_argument("-draw", required=True, type=int)
    p.add_argument("-n", default=24, type=int)
    p.add_argument("-seed", default=7, type=int)
    p.add_argument("-densify", default=0.0, type=float)
    p.add_argument("-rollout_seeds", default="0")
    p.add_argument("-replay_prior", action="store_true")
    p.add_argument("-n_samples", default=4, type=int)
    p.add_argument("-max_steps_factor", default=6.0, type=float)
    p.add_argument("-repair_rounds", default=3, type=int)
    p.add_argument("-repair_bar", default=0.3, type=float)
    p.add_argument("-config", default=CONFIG)
    p.add_argument("-checkpoint", default=CHECKPOINT)
    p.add_argument("-stop_when_found", action="store_true", help="stop at the first seed where repair fires and ends at par")
    p.add_argument("-slit", default="", help="override a hole's slit: 'cx,cy:dx,dy' (hole centroid in the "
                   "generator's frame, direction), ';'-separated; see install_slit_override")
    p.add_argument("-tag", default="", help="suffix for the trace file name")
    p.add_argument("-out", default="out/running-example")
    args = p.parse_args()

    import torch
    from envs.environment_maker import initialize_environment
    from src.geo2d_bridge import load_model
    from src.utils import load_yaml_config
    from utilities.find_draw import kept_draws
    install_smoothing_hook()
    if args.slit:
        specs = {}
        for item in args.slit.split(";"):
            c, d = item.split(":")
            specs[tuple(float(x) for x in c.split(","))] = tuple(float(x) for x in d.split(","))
        install_slit_override(specs)
    seeds = []
    for part in args.rollout_seeds.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    config = load_yaml_config(args.config)
    base_cfg = dict(config["environment"])
    base_cfg["quality_metric"] = "shape"
    base_cfg["max_steps_factor"] = args.max_steps_factor
    model = load_model(args.checkpoint, args.config, template_size=base_cfg.get("template_size", 200))
    draws = [(i, g, d) for i, g, d in kept_draws(args.suite, args.n, args.seed, args.densify) if i <= args.draw]
    if draws[-1][0] != args.draw:
        raise SystemExit(f"draw {args.draw} is not kept in {args.suite}")
    os.makedirs(args.out, exist_ok=True)

    def make_env(graph, desired):
        class Fixed:
            def __call__(self):
                return deepcopy(graph), dict(desired)
        cfg = dict(base_cfg)
        cfg.pop("initializer", None)
        cfg["graph_initializer"] = Fixed()
        cfg["resample_if_at_par"] = False
        return initialize_environment(cfg)

    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if args.replay_prior:
            for i, g, d in draws[:-1]:
                procedure(make_env(g, d), model, d, args)
        _, graph, desired = draws[-1]
        trace = {}
        result = procedure(make_env(graph, desired), model, desired, args, trace=trace)
        trace.update(suite=args.suite, draw=args.draw, seed=args.seed, rollout_seed=seed,
                     densify=args.densify, exact=bool(args.replay_prior), result=result, slit=args.slit)
        path = os.path.join(args.out, f"{args.suite}.draw{args.draw:03d}{args.tag}.seed{seed}.trace.pkl")
        pickle.dump(trace, open(path, "wb"))
        sel = trace.get("selected", {})
        print(f"seed {seed}: selected q {sel.get('q', float('nan')):+.3f} excess {sel.get('excess')} "
              f"-> {result}; repairs: {[r['description'] for r in trace.get('repairs', [])]}", flush=True)
        if args.stop_when_found and result and result["rounds"] and result["excess"] == 0 and result["q"] >= args.repair_bar:
            break


if __name__ == "__main__":
    main()
