"""Evolving-dynamics benchmark: every trait rule must be load-bearing.

For each trait: (a) the rule-aware gold plan executes and reaches the goal;
(b) the rule-IGNORANT variant of the same plan fails in the executor — so a model
that has not learned the rule cannot succeed by accident; (c) the gold `thinking`
verbalizes the rule (that's how the knowledge travels in the demonstration);
(d) instructions never leak the required mechanism in their wording.
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qwench.dynamics import ROUNDS, TRAITS
from qwench.generate import build_record
from qwench.instructions import make_instruction, make_thinking
from qwench.skills import validate_plan
from qwench.solver import solve
from qwench.tasks import DYN_FAMILIES, generate_instances
from qwench.world import SkillError, execute_plan

N_PER_TRAIT = 40


def _naive(plan: list[dict]) -> list[dict]:
    """Strip the rule-compliance from a gold plan: drop care/grip args, drop `open`
    on sealed containers, and convert push<->carry to the rule-ignorant mechanism."""
    naive = []
    for step in copy.deepcopy(plan):
        args = step.get("args", {})
        args.pop("care", None)
        args.pop("grip", None)
        naive.append(step)
    return naive


def _naive_for(trait: str, inst, gold: list[dict]) -> list[dict]:
    s = inst.slots
    if trait == "hot":  # rule-ignorant robot tries to carry it
        return [
            {"skill": "navigate_to", "args": {"target": s["object"]}},
            {"skill": "pick", "args": {"object": s["object"]}},
            {"skill": "navigate_to", "args": {"target": s["target"]}},
            {"skill": "place", "args": {"target": s["target"], "relation": "on"}},
            {"skill": "done", "args": {}},
        ]
    if trait == "slippery":  # rule-ignorant robot pushes it (the push-family prior)
        return [
            {"skill": "navigate_to", "args": {"target": s["object"]}},
            {"skill": "push", "args": {"object": s["object"], "target": s["target"]}},
            {"skill": "done", "args": {}},
        ]
    if trait == "sealed":  # rule-ignorant robot skips the `open`
        return [st for st in _naive(gold) if st["skill"] != "open"]
    return _naive(gold)  # fragile / heavy: same plan minus the required arg


def test_rules_are_load_bearing():
    for trait_name in ROUNDS:
        t = TRAITS[trait_name]
        gold_ok = naive_blocked = 0
        for i, inst in enumerate(generate_instances(t.family, N_PER_TRAIT, seed=7)):
            gold = solve(inst)
            validate_plan({"plan": gold})

            world = execute_plan(inst.scene_state, gold)
            assert world.satisfies(inst.goal), f"{t.family}[{i}]: gold plan missed goal"
            gold_ok += 1

            naive = _naive_for(trait_name, inst, gold)
            validate_plan({"plan": naive})  # structurally legal — only the RULE blocks it
            try:
                w = execute_plan(inst.scene_state, naive)
                # sealed containers may start open — then the naive plan legitimately works
                if trait_name == "sealed" and w.satisfies(inst.goal):
                    continue
                raise AssertionError(f"{t.family}[{i}]: naive plan was not blocked")
            except SkillError:
                naive_blocked += 1
        assert gold_ok == N_PER_TRAIT
        assert naive_blocked > 0, f"{t.family}: rule never triggered"
    print("ok rules")


def test_demos_carry_the_rule_and_instructions_dont_leak():
    rng = random.Random(0)
    leak_words = {"dyn_fragile": ["care"], "dyn_heavy": ["firm", "grip"],
                  "dyn_hot": ["push", "shove", "slide"],
                  "dyn_slippery": ["carry", "pick", "grasp"],
                  "dyn_sealed": ["open"]}
    for family in DYN_FAMILIES:
        for inst in generate_instances(family, 20, seed=3):
            thinking = make_thinking(inst, solve(inst))
            trait = TRAITS[family.removeprefix("dyn_")]
            assert trait.rule in thinking, f"{family}: thinking must verbalize the rule"
            instr = make_instruction(inst, rng).lower()
            for w in leak_words[family]:
                assert w not in instr, f"{family}: instruction leaks mechanism ({w!r}): {instr}"
    print("ok demos")


def test_round_records_verify():
    rng = random.Random(0)
    for trait_name in ROUNDS:
        t = TRAITS[trait_name]
        for inst in generate_instances(t.family, 25, seed=11):
            rec = build_record(inst, rng)
            assert rec is not None, f"{t.family}: record failed verification"
            assert rec["task_family"] == t.family
            traited = [o for o in rec["scene_state"]["objects"] if o.get("traits")]
            assert traited, f"{t.family}: no trait-bearing object in scene"
    print("ok records")


if __name__ == "__main__":
    test_rules_are_load_bearing()
    test_demos_carry_the_rule_and_instructions_dont_leak()
    test_round_records_verify()
    print("ok")
