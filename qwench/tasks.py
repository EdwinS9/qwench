"""Task families: scene-instance generators + goal specifications.

Each family mirrors a ManiSkill task type. A generator yields `Instance` objects
holding the initial scene_state (schemas/scene_state.json shape) and a goal
(list of predicates checked by World.satisfies). The solver in solver.py turns
each Instance into a verified gold plan.

When the real ManiSkill executor is wired in (Phase 1 final pass), these generators
are replaced by reading actual ManiSkill task instances; the goal/predicate format
stays the same.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any

from .dynamics import SOLVABLE_PAIRS, TRAITS, comp_family
from .world import ARTICULATED, GRASPABLE, LOCATION, RECEPTACLE, SURFACE, is_reachable

# Vocabulary the templated scenes draw from.
GRASPABLES = ["red_cube", "blue_cube", "green_cube", "yellow_block", "apple", "mug", "can"]
RECEPTACLES_IN = ["bin", "box", "basket", "drawer"]   # take relation "in"
RECEPTACLES_ON = ["plate", "tray"]                     # take relation "on"
SURFACES = ["counter", "table", "shelf"]
ARTICULATEDS = ["drawer", "cabinet", "microwave"]
LOCATIONS = ["counter", "table", "sink", "shelf", "floor"]


@dataclass
class Instance:
    family: str
    scene_state: dict[str, Any]
    goal: list[tuple]
    # human-readable slots the instruction templates fill in
    slots: dict[str, str]
    # semantic-inference split: ground truth keeps traits, but the RENDERED scene
    # (what the model sees) has them stripped — build_record handles the split.
    hide_traits: bool = False


def _surface_obj(sid: str) -> dict[str, Any]:
    return {"id": sid, "type": SURFACE}


def _base_robot(base_at: str) -> dict[str, Any]:
    return {"base_at": base_at, "gripper": {"holding": None}}


def _finalize(scene: dict[str, Any]) -> dict[str, Any]:
    """Fill informational `reachable` flags relative to the initial base pose."""
    base_at = scene["robot"]["base_at"]
    for o in scene["objects"]:
        o["reachable"] = is_reachable(base_at, o)
    return scene


# --- PickAndPlace ----------------------------------------------------------
def gen_pick_and_place(rng: random.Random) -> Instance:
    g = rng.choice(GRASPABLES)
    src = rng.choice(SURFACES)
    in_recep = rng.random() < 0.5
    recep = rng.choice(RECEPTACLES_IN if in_recep else RECEPTACLES_ON)
    recep_loc = rng.choice([x for x in LOCATIONS if x != src]) if recep != "drawer" else "counter"
    relation = "in" if in_recep else "on"
    start = rng.choice(LOCATIONS)

    objects = [
        {"id": g, "type": GRASPABLE, "at": src},
        # A drawer may start open or closed; the solver opens it when needed.
        {"id": recep, "type": ARTICULATED if recep == "drawer" else RECEPTACLE,
         "at": recep_loc,
         **({"articulation": rng.choice(["open", "closed"])} if recep == "drawer" else {})},
    ]
    for s in {src, recep_loc} & set(SURFACES):
        objects.append(_surface_obj(s))
    scene = _finalize({"objects": objects, "robot": _base_robot(start)})
    # 4-tuple goal asserts the on/in relation, not just the location.
    return Instance("pick_and_place", scene, [("at", g, recep, relation)],
                    {"object": g, "receptacle": recep, "relation": relation})


# --- Open / Close articulated ---------------------------------------------
def gen_open_close(rng: random.Random) -> Instance:
    a = rng.choice(ARTICULATEDS)
    loc = rng.choice(LOCATIONS)
    start = rng.choice(LOCATIONS)
    open_it = rng.random() < 0.5
    init_state = "closed" if open_it else "open"
    goal_state = "open" if open_it else "closed"
    verb = "open" if open_it else "close"  # the skill name, distinct from the goal state
    objects = [{"id": a, "type": ARTICULATED, "at": loc, "articulation": init_state}]
    if loc in SURFACES:
        objects.append(_surface_obj(loc))
    scene = _finalize({"objects": objects, "robot": _base_robot(start)})
    return Instance("open_close", scene, [("articulation", a, goal_state)],
                    {"object": a, "verb": verb})


# --- Push ------------------------------------------------------------------
def gen_push(rng: random.Random) -> Instance:
    g = rng.choice(GRASPABLES)
    src = rng.choice(SURFACES)
    dst = rng.choice([x for x in LOCATIONS if x != src])
    start = rng.choice(LOCATIONS)
    objects = [{"id": g, "type": GRASPABLE, "at": src}]
    for s in {src, dst} & set(SURFACES):
        objects.append(_surface_obj(s))
    if dst not in SURFACES:
        objects.append({"id": dst, "type": LOCATION})
    scene = _finalize({"objects": objects, "robot": _base_robot(start)})
    return Instance("push", scene, [("at", g, dst)], {"object": g, "target": dst})


# --- Stack / multi-object --------------------------------------------------
def gen_stack(rng: random.Random) -> Instance:
    n = rng.choice([2, 3])
    cubes = rng.sample([c for c in GRASPABLES if c.endswith("cube") or c.endswith("block")], n)
    surface = rng.choice(SURFACES)
    start = rng.choice(LOCATIONS)
    objects = [{"id": c, "type": GRASPABLE, "at": surface} for c in cubes]
    objects.append(_surface_obj(surface))
    # cubes[-1] is the base; stack upward: cubes[i] onto cubes[i+1].
    goal = [("at", cubes[i], cubes[i + 1]) for i in range(n - 1)]
    scene = _finalize({"objects": objects, "robot": _base_robot(start)})
    return Instance("stack", scene, goal, {"cubes": ", ".join(cubes), "order": cubes})


FAMILIES: dict[str, Callable[[random.Random], Instance]] = {
    "pick_and_place": gen_pick_and_place,
    "open_close": gen_open_close,
    "push": gen_push,
    "stack": gen_stack,
}


# --- Evolving-dynamics families (one per trait; see qwench/dynamics.py) ------
# Each train scene contains exactly ONE trait-bearing object so every episode
# isolates a single rule. Instructions use neutral phrasing ("move X to Y") —
# the trait, not the wording, must determine the correct mechanism.
#
# Every generator takes:
#   pool    — object-id vocabulary (default: the trait's TRAIN ids; the unseen and
#             semantic eval splits pass their own pools)
#   family  — Instance.family override (variant registration stamps split names)
#   hidden  — semantic split: ground truth keeps the trait, the rendered scene won't

def _dyn_graspable(trait: str, rng: random.Random, at: str,
                   pool: list[str] | None = None) -> dict[str, Any]:
    return {"id": rng.choice(pool or TRAITS[trait].train_objects), "type": GRASPABLE,
            "at": at, "traits": [trait]}


def _to_receptacle(rng: random.Random, src: str) -> tuple[str, str, str]:
    """(receptacle id, its location, relation) for place-into/onto episodes."""
    in_recep = rng.random() < 0.5
    recep = rng.choice(["bin", "box", "basket"] if in_recep else RECEPTACLES_ON)
    recep_loc = rng.choice([x for x in LOCATIONS if x != src])
    return recep, recep_loc, ("in" if in_recep else "on")


def _to_location(rng: random.Random, src: str) -> str:
    return rng.choice([x for x in LOCATIONS if x != src])


def _scene(objects: list[dict], rng: random.Random, *extra_surfaces: str) -> dict:
    for s in set(extra_surfaces) & set(SURFACES):
        objects.append(_surface_obj(s))
    return _finalize({"objects": objects, "robot": _base_robot(rng.choice(LOCATIONS))})


def gen_dyn_fragile(rng: random.Random, pool=None, family="dyn_fragile",
                    hidden=False) -> Instance:
    src = rng.choice(SURFACES)
    obj = _dyn_graspable("fragile", rng, src, pool)
    recep, recep_loc, relation = _to_receptacle(rng, src)
    scene = _scene([obj, {"id": recep, "type": RECEPTACLE, "at": recep_loc}],
                   rng, src, recep_loc)
    return Instance(family, scene, [("at", obj["id"], recep, relation)],
                    {"object": obj["id"], "receptacle": recep, "relation": relation},
                    hide_traits=hidden)


def gen_dyn_sealed(rng: random.Random, pool=None, family="dyn_sealed",
                   hidden=False) -> Instance:
    g = rng.choice(GRASPABLES)
    src = rng.choice(SURFACES)
    container = rng.choice(pool or TRAITS["sealed"].train_objects)
    cont_loc = rng.choice([x for x in LOCATIONS if x != src])
    scene = _scene([
        {"id": g, "type": GRASPABLE, "at": src},
        {"id": container, "type": RECEPTACLE, "at": cont_loc, "traits": ["sealed"],
         "articulation": rng.choice(["open", "closed"])},
    ], rng, src, cont_loc)
    return Instance(family, scene, [("at", g, container, "in")],
                    {"object": g, "receptacle": container, "relation": "in"},
                    hide_traits=hidden)


def _gen_dyn_to_location(trait: str, rng: random.Random, pool, family,
                         hidden) -> Instance:
    src = rng.choice(SURFACES)
    obj = _dyn_graspable(trait, rng, src, pool)
    dst = _to_location(rng, src)
    objects = [obj]
    if dst not in SURFACES:
        objects.append({"id": dst, "type": LOCATION})
    scene = _scene(objects, rng, src, dst)
    return Instance(family, scene, [("at", obj["id"], dst)],
                    {"object": obj["id"], "target": dst}, hide_traits=hidden)


def gen_dyn_hot(rng: random.Random, pool=None, family="dyn_hot", hidden=False):
    return _gen_dyn_to_location("hot", rng, pool, family, hidden)


def gen_dyn_heavy(rng: random.Random, pool=None, family="dyn_heavy", hidden=False):
    src = rng.choice(SURFACES)
    obj = _dyn_graspable("heavy", rng, src, pool)
    recep, recep_loc, relation = _to_receptacle(rng, src)
    scene = _scene([obj, {"id": recep, "type": RECEPTACLE, "at": recep_loc}],
                   rng, src, recep_loc)
    return Instance(family, scene, [("at", obj["id"], recep, relation)],
                    {"object": obj["id"], "receptacle": recep, "relation": relation},
                    hide_traits=hidden)


def gen_dyn_slippery(rng: random.Random, pool=None, family="dyn_slippery", hidden=False):
    return _gen_dyn_to_location("slippery", rng, pool, family, hidden)


DYN_FAMILIES: dict[str, Callable[[random.Random], Instance]] = {
    "dyn_fragile": gen_dyn_fragile,
    "dyn_sealed": gen_dyn_sealed,
    "dyn_hot": gen_dyn_hot,
    "dyn_heavy": gen_dyn_heavy,
    "dyn_slippery": gen_dyn_slippery,
}


# --- Composition families (eval-only; solvable pairs from dynamics.COMP_PAIRS) ---
# Object ids come from SEEN train pools with both traits explicit, so composition
# is the only new factor (no unseen-name confound).

def make_comp_generator(a: str, b: str) -> Callable[[random.Random], Instance]:
    family = comp_family(a, b)

    def gen(rng: random.Random) -> Instance:
        src = rng.choice(SURFACES)
        if "sealed" in (a, b):
            other = b if a == "sealed" else a
            obj = _dyn_graspable(other, rng, src)
            container = rng.choice(TRAITS["sealed"].train_objects)
            cont_loc = rng.choice([x for x in LOCATIONS if x != src])
            scene = _scene([obj, {"id": container, "type": RECEPTACLE, "at": cont_loc,
                                  "traits": ["sealed"],
                                  "articulation": rng.choice(["open", "closed"])}],
                           rng, src, cont_loc)
            return Instance(family, scene, [("at", obj["id"], container, "in")],
                            {"object": obj["id"], "receptacle": container,
                             "relation": "in"})
        # both traits on the moved object
        pool = TRAITS[a].train_objects + TRAITS[b].train_objects
        obj = {"id": rng.choice(pool), "type": GRASPABLE, "at": src,
               "traits": sorted((a, b), key=lambda t: TRAITS[t].round)}
        if "slippery" in (a, b):
            # location goal so the no-push rule is load-bearing
            dst = _to_location(rng, src)
            objects = [obj]
            if dst not in SURFACES:
                objects.append({"id": dst, "type": LOCATION})
            scene = _scene(objects, rng, src, dst)
            return Instance(family, scene, [("at", obj["id"], dst)],
                            {"object": obj["id"], "target": dst})
        recep, recep_loc, relation = _to_receptacle(rng, src)
        scene = _scene([obj, {"id": recep, "type": RECEPTACLE, "at": recep_loc}],
                       rng, src, recep_loc)
        return Instance(family, scene, [("at", obj["id"], recep, relation)],
                        {"object": obj["id"], "receptacle": recep, "relation": relation})

    return gen


COMP_FAMILIES: dict[str, Callable[[random.Random], Instance]] = {
    comp_family(a, b): make_comp_generator(a, b) for a, b in SOLVABLE_PAIRS
}

# Eval-split variants: unseen-object and semantic-inference, per trait.
DYN_EVAL_FAMILIES: dict[str, Callable[[random.Random], Instance]] = {}
for _t in TRAITS.values():
    _base = DYN_FAMILIES[_t.family]
    DYN_EVAL_FAMILIES[f"{_t.family}_unseen"] = partial(
        _base, pool=[_t.unseen_object], family=f"{_t.family}_unseen")
    DYN_EVAL_FAMILIES[f"{_t.family}_semantic"] = partial(
        _base, pool=list(_t.semantic_objects), family=f"{_t.family}_semantic",
        hidden=True)

ALL_FAMILIES = {**FAMILIES, **DYN_FAMILIES, **DYN_EVAL_FAMILIES, **COMP_FAMILIES}


def generate_instances(family: str, n: int, seed: int) -> Iterator[Instance]:
    rng = random.Random(seed)
    gen = ALL_FAMILIES[family]
    for _ in range(n):
        yield gen(rng)
