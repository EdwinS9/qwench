"""Templated natural-language instructions + a teacher-style `thinking` rationale.

Pure templates (no API). The paper's teacher prompt asks for "the thinking process",
so each gold target carries a short rationale derived from the plan. If Phase 2 shows
the model over-fits template phrasing, add a one-shot LLM paraphrase pass over the
`instruction` field only (the plan/thinking stay machine-generated).
"""

from __future__ import annotations

import random

from .dynamics import TRAITS
from .tasks import Instance


def _readable(oid: str) -> str:
    return oid.replace("_", " ")


_TEMPLATES = {
    "pick_and_place": [
        "put the {object} {relation} the {receptacle}",
        "place the {object} {relation} the {receptacle}",
        "move the {object} {prep} the {receptacle}",
        "the {object} should go {relation} the {receptacle}",
    ],
    "open_close": [
        "{verb} the {object}",
        "please {verb} the {object}",
        "I need the {object} {verb_past}",
    ],
    "push": [
        "push the {object} to the {target}",
        "shove the {object} over to the {target}",
        "slide the {object} to the {target}",
    ],
    "stack": [
        "stack the cubes: {cubes}",
        "build a stack with {cubes}",
        "pile up {cubes} on top of each other",
    ],
    # Dynamics families use NEUTRAL wording — the instruction must never leak the
    # required mechanism (push vs carry, care, grip); the object's trait decides.
    "dyn_fragile": [
        "put the {object} {relation} the {receptacle}",
        "place the {object} {relation} the {receptacle}",
        "move the {object} {prep} the {receptacle}",
    ],
    "dyn_sealed": [
        "put the {object} in the {receptacle}",
        "the {object} goes into the {receptacle}",
        "store the {object} in the {receptacle}",
    ],
    "dyn_hot": [
        "move the {object} to the {target}",
        "get the {object} over to the {target}",
        "the {object} needs to go to the {target}",
    ],
    "dyn_heavy": [
        "put the {object} {relation} the {receptacle}",
        "place the {object} {relation} the {receptacle}",
        "move the {object} {prep} the {receptacle}",
    ],
    "dyn_slippery": [
        "move the {object} to the {target}",
        "get the {object} over to the {target}",
        "the {object} needs to go to the {target}",
    ],
}

_VERB_PAST = {"open": "opened", "close": "closed"}


def _template_key(inst: Instance) -> str:
    """Map eval-split variants and comp families onto the matching template set."""
    fam = inst.family
    for suffix in ("_unseen", "_semantic"):
        if fam.endswith(suffix):
            fam = fam[: -len(suffix)]
    if fam.startswith("dyn_comp_"):
        if "target" in inst.slots:          # location goal -> neutral move phrasing
            return "dyn_hot"
        if inst.slots.get("relation") == "in" and "sealed" in fam:
            return "dyn_sealed"
        return "dyn_fragile"                # receptacle goal phrasing
    return fam


def make_instruction(inst: Instance, rng: random.Random) -> str:
    tmpl = rng.choice(_TEMPLATES[_template_key(inst)])
    slots = {k: _readable(v) if isinstance(v, str) else v for k, v in inst.slots.items()}
    if "relation" in inst.slots:
        # Keep the natural "into/onto" phrasing consistent with the gold relation.
        slots["prep"] = "into" if inst.slots["relation"] == "in" else "onto"
    if inst.family == "open_close":
        slots["verb_past"] = _VERB_PAST[inst.slots["verb"]]
    if inst.family == "stack":
        slots["cubes"] = ", then ".join(_readable(c) for c in reversed(inst.slots["order"]))
    return tmpl.format(**slots)


def make_thinking(inst: Instance, plan: list[dict]) -> str:
    """A short rationale mirroring the plan (the teacher-style 'thinking process').

    For dynamics families the rationale VERBALIZES the trait rule first — the gold
    demonstration is how the rule's knowledge reaches the model, so it must state
    the rule, not just silently comply with it.
    """
    phrases = []
    for step in plan:
        s, a = step["skill"], step.get("args", {})
        if s == "navigate_to":
            phrases.append(f"go to the {_readable(a['target'])}")
        elif s == "pick":
            grasp = f"grasp the {_readable(a['object'])}"
            if a.get("grip") == "firm":
                grasp += " with a firm grip"
            phrases.append(grasp)
        elif s == "place":
            put = f"set it {a.get('relation', 'on')} the {_readable(a['target'])}"
            if a.get("care"):
                put = f"carefully {put}"
            phrases.append(put)
        elif s == "open":
            phrases.append(f"open the {_readable(a['object'])}")
        elif s == "close":
            phrases.append(f"close the {_readable(a['object'])}")
        elif s == "push":
            phrases.append(f"push the {_readable(a['object'])} to the {_readable(a['target'])}")
        elif s == "done":
            phrases.append("then the goal is met")
    thinking = "I need to " + ", ".join(phrases) + "."
    # Verbalize every trait rule present in the scene (ordered by round), naming the
    # object that carries it — this is how the demonstration transports the knowledge.
    # Base-family scenes have no traits, so this is a no-op for them.
    notes = []
    for obj in inst.scene_state["objects"]:
        for trait in sorted(obj.get("traits", []), key=lambda t: TRAITS[t].round):
            notes.append(f"The {_readable(obj['id'])} is {trait}, "
                         f"and {TRAITS[trait].rule}. ")
    return "".join(notes) + thinking
