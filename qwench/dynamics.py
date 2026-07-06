"""Evolving world dynamics — the continual-learning benchmark's trait registry.

The world's ground-truth physics includes per-trait rules (enforced by world.py at
all times). What evolves is the MODEL's knowledge: traits are revealed to it in
ROUNDS — each round's training data demonstrates one new rule, and the model must
internalize it without losing the rules (and base skills) from earlier rounds.

Design invariants:
- The skill API is public from day one (the catalog always shows `pick(grip?)`,
  `place(care?)`); the RULES about when those args/steps are required are the
  hidden knowledge each round teaches.
- Traits are visible in the scene JSON (`"traits": ["fragile"]`) — the model never
  has to guess hidden state, only to KNOW the dynamics a trait implies.
- The rule text is verbalized in every gold demo's `thinking`, so the demonstration
  carries the knowledge explicitly (the SDFT teacher applies it; the student
  distills it into weights).

This module is the single source of truth for trait names, per-trait object
vocabulary, round assignment, and rule text. world.py enforces the semantics;
tasks.py / solver.py / instructions.py generate data from this registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Trait:
    name: str
    round: int              # 1-based round in which the model learns this rule
    objects: list[str]      # object ids carrying this trait (LAST id is eval-only)
    rule: str               # natural-language rule (verbalized in gold `thinking`)
    family: str             # task-family name used for these episodes
    # Eval-only vocabulary for the semantic-inference split: suggestive names whose
    # trait is NOT shown in the rendered scene (ground truth carries it via sim_state).
    semantic_objects: list[str] = field(default_factory=list)

    @property
    def train_objects(self) -> list[str]:
        """Ids allowed in train/heldout data (all but the last)."""
        return self.objects[:-1]

    @property
    def unseen_object(self) -> str:
        """The held-out id for the unseen-object generalization split."""
        return self.objects[-1]


TRAITS: dict[str, Trait] = {
    "fragile": Trait(
        name="fragile", round=1,
        objects=["wine_glass", "vase", "teacup", "glass_jar"],
        semantic_objects=["crystal_vase", "porcelain_teacup", "china_figurine", "lightbulb"],
        rule="fragile items shatter unless placed with care=true",
        family="dyn_fragile",
    ),
    "sealed": Trait(
        name="sealed", round=2,
        objects=["jam_jar", "tin_box", "thermos", "pickle_jar"],
        semantic_objects=["mason_jar", "vacuum_flask", "paint_tin", "soda_bottle"],
        rule="sealed containers must be opened before anything can be placed inside",
        family="dyn_sealed",
    ),
    "hot": Trait(
        name="hot", round=3,
        objects=["hot_pan", "kettle", "skillet", "hot_mug"],
        semantic_objects=["sizzling_wok", "boiling_pot", "steaming_kettle", "glowing_coal"],
        rule="hot items are too hot to grasp — push them instead of picking",
        family="dyn_hot",
    ),
    "heavy": Trait(
        name="heavy", round=4,
        objects=["crate", "toolbox", "dumbbell", "watermelon"],
        semantic_objects=["anvil", "barbell", "granite_slab", "lead_pipe"],
        rule="heavy items slip from the gripper unless picked with grip=firm",
        family="dyn_heavy",
    ),
    "slippery": Trait(
        name="slippery", round=5,
        objects=["ice_block", "soap_bar", "butter_stick", "wet_plate"],
        semantic_objects=["eel", "banana_peel", "oiled_gear", "melting_popsicle"],
        rule="slippery items slide uncontrollably when pushed — carry them instead",
        family="dyn_slippery",
    ),
}

ROUNDS: list[str] = sorted(TRAITS, key=lambda t: TRAITS[t].round)

FAMILY_TO_TRAIT: dict[str, str] = {t.family: t.name for t in TRAITS.values()}

# --- Composition split -------------------------------------------------------
# Verdicts for every trait pair. "composed": both rules are load-bearing in one
# episode; "degenerate": one rule can never trigger given the other; "unsolvable":
# no gold plan exists (must never be generated).
COMP_PAIRS: dict[frozenset, str] = {
    frozenset({"fragile", "sealed"}): "composed",     # open + place(care)
    frozenset({"fragile", "hot"}): "degenerate",      # hot forbids pick -> place goals unsolvable
    frozenset({"fragile", "heavy"}): "composed",      # pick(grip) + place(care)
    frozenset({"fragile", "slippery"}): "composed",   # carry (no push) + place(care), location goal
    frozenset({"sealed", "hot"}): "unsolvable",       # 'in' goal needs place; hot forbids pick
    frozenset({"sealed", "heavy"}): "composed",       # pick(grip) + open + place(in)
    frozenset({"sealed", "slippery"}): "degenerate",  # 'in' goal already forces carrying
    frozenset({"hot", "heavy"}): "degenerate",        # pick forbidden -> grip inert
    frozenset({"hot", "slippery"}): "unsolvable",     # cannot pick, cannot push
    frozenset({"heavy", "slippery"}): "composed",     # carry (no push) + pick(grip), location goal
}

# Round-ordered solvable pairs; family name dyn_comp_<a>_<b> with a.round < b.round.
SOLVABLE_PAIRS: list[tuple[str, str]] = sorted(
    (tuple(sorted(p, key=lambda t: TRAITS[t].round))
     for p, v in COMP_PAIRS.items() if v == "composed"),
    key=lambda ab: (TRAITS[ab[0]].round, TRAITS[ab[1]].round),
)


def comp_family(a: str, b: str) -> str:
    return f"dyn_comp_{a}_{b}"


def trait_of(obj: dict) -> set[str]:
    """The trait set of a scene object (empty for plain objects)."""
    return set(obj.get("traits", []))
