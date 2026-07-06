"""Per-family procedural solvers: Instance -> gold plan (list of skill steps).

These encode the known-correct skill sequence for each task family. They do NOT
search or guess — the plan follows directly from the goal. Every produced plan is
verified against the symbolic executor in generate.py before being kept, so a solver
bug surfaces as a dropped example rather than a silently-wrong label.
"""

from __future__ import annotations

from typing import Any

from .dynamics import SOLVABLE_PAIRS, TRAITS, comp_family, trait_of
from .tasks import Instance
from .world import ARTICULATED


def _step(skill: str, **args: Any) -> dict[str, Any]:
    return {"skill": skill, "args": args}


def _solve_pick_and_place(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots
    recep = next(o for o in inst.scene_state["objects"] if o["id"] == s["receptacle"])
    steps = [
        _step("navigate_to", target=s["object"]),
        _step("pick", object=s["object"]),
        _step("navigate_to", target=s["receptacle"]),
    ]
    # An articulated receptacle (a drawer) must be opened before placing into it.
    if recep["type"] == ARTICULATED and recep.get("articulation") != "open":
        steps.append(_step("open", object=s["receptacle"]))
    steps.append(_step("place", target=s["receptacle"], relation=s["relation"]))
    steps.append(_step("done"))
    return steps


def _solve_open_close(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots  # s["verb"] is already the skill name ("open" | "close")
    return [
        _step("navigate_to", target=s["object"]),
        _step(s["verb"], object=s["object"]),
        _step("done"),
    ]


def _solve_push(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots
    return [
        _step("navigate_to", target=s["object"]),
        _step("push", object=s["object"], target=s["target"]),
        _step("done"),
    ]


def _solve_stack(inst: Instance) -> list[dict[str, Any]]:
    order = inst.slots["order"]  # top -> bottom; build bottom-up
    steps: list[dict[str, Any]] = []
    for i in range(len(order) - 2, -1, -1):
        upper, lower = order[i], order[i + 1]
        steps += [
            _step("navigate_to", target=upper),
            _step("pick", object=upper),
            _step("navigate_to", target=lower),
            _step("place", target=lower, relation="on"),
        ]
    steps.append(_step("done"))
    return steps


# --- Evolving-dynamics solvers (one per trait rule; see qwench/dynamics.py) --

def _solve_dyn_fragile(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots  # fragile: place needs care=True
    return [
        _step("navigate_to", target=s["object"]),
        _step("pick", object=s["object"]),
        _step("navigate_to", target=s["receptacle"]),
        _step("place", target=s["receptacle"], relation=s["relation"], care=True),
        _step("done"),
    ]


def _solve_dyn_sealed(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots  # sealed: container must be opened before placing inside
    cont = next(o for o in inst.scene_state["objects"] if o["id"] == s["receptacle"])
    steps = [
        _step("navigate_to", target=s["object"]),
        _step("pick", object=s["object"]),
        _step("navigate_to", target=s["receptacle"]),
    ]
    if cont.get("articulation") != "open":
        steps.append(_step("open", object=s["receptacle"]))
    steps += [_step("place", target=s["receptacle"], relation="in"), _step("done")]
    return steps


def _solve_dyn_hot(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots  # hot: cannot be grasped — push instead
    return [
        _step("navigate_to", target=s["object"]),
        _step("push", object=s["object"], target=s["target"]),
        _step("done"),
    ]


def _solve_dyn_heavy(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots  # heavy: pick needs grip="firm"
    return [
        _step("navigate_to", target=s["object"]),
        _step("pick", object=s["object"], grip="firm"),
        _step("navigate_to", target=s["receptacle"]),
        _step("place", target=s["receptacle"], relation=s["relation"]),
        _step("done"),
    ]


def _solve_dyn_slippery(inst: Instance) -> list[dict[str, Any]]:
    s = inst.slots  # slippery: cannot be pushed — carry (pick + place) instead
    return [
        _step("navigate_to", target=s["object"]),
        _step("pick", object=s["object"]),
        _step("navigate_to", target=s["target"]),
        _step("place", target=s["target"], relation="on"),
        _step("done"),
    ]


def _solve_dyn_comp(inst: Instance) -> list[dict[str, Any]]:
    """Generic trait-driven solver for composition episodes: reads the traits of the
    moved object and the destination from the scene and composes exactly the plan
    adjustments the executor's rules require. (Hot never appears in solvable pairs.)"""
    s = inst.slots
    objs = {o["id"]: o for o in inst.scene_state["objects"]}
    moved = objs[s["object"]]
    dest_id = s.get("receptacle") or s["target"]
    dest = objs[dest_id]

    pick_args: dict[str, Any] = {"object": s["object"]}
    if "heavy" in trait_of(moved):
        pick_args["grip"] = "firm"
    steps = [
        _step("navigate_to", target=s["object"]),
        _step("pick", **pick_args),
        _step("navigate_to", target=dest_id),
    ]
    needs_opening = dest["type"] == ARTICULATED or "sealed" in trait_of(dest)
    if needs_opening and dest.get("articulation") != "open":
        steps.append(_step("open", object=dest_id))
    place_args: dict[str, Any] = {"target": dest_id, "relation": s.get("relation", "on")}
    if "fragile" in trait_of(moved):
        place_args["care"] = True
    steps += [_step("place", **place_args), _step("done")]
    return steps


_SOLVERS = {
    "pick_and_place": _solve_pick_and_place,
    "open_close": _solve_open_close,
    "push": _solve_push,
    "stack": _solve_stack,
    "dyn_fragile": _solve_dyn_fragile,
    "dyn_sealed": _solve_dyn_sealed,
    "dyn_hot": _solve_dyn_hot,
    "dyn_heavy": _solve_dyn_heavy,
    "dyn_slippery": _solve_dyn_slippery,
}
# Eval-split variants reuse their base solvers; comp families use the generic one.
for _t in TRAITS.values():
    _SOLVERS[f"{_t.family}_unseen"] = _SOLVERS[_t.family]
    _SOLVERS[f"{_t.family}_semantic"] = _SOLVERS[_t.family]
for _a, _b in SOLVABLE_PAIRS:
    _SOLVERS[comp_family(_a, _b)] = _solve_dyn_comp


def solve(inst: Instance) -> list[dict[str, Any]]:
    return _SOLVERS[inst.family](inst)
