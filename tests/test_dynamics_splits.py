"""Eval-split integrity for the evolving-dynamics benchmark.

Guards the properties the experiment's validity rests on:
- split ISOLATION: unseen/semantic ids never leak into any train/heldout file;
- semantic records hide traits from the model but grade against ground truth;
- composition rules are jointly load-bearing (each single-rule-ablated plan fails);
- excluded pairs are truly excluded; CL metrics match a hand computation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qwench.clmetrics import cl_metrics
from qwench.dynamics import COMP_PAIRS, SOLVABLE_PAIRS, TRAITS, comp_family
from qwench.generate import build_record
from qwench.grade import grade
from qwench.skills import validate_plan
from qwench.solver import solve
from qwench.tasks import ALL_FAMILIES, generate_instances
from qwench.world import SkillError, execute_plan

DYN_DIR = ROOT / "data" / "dynamics"


def test_split_isolation():
    eval_only = set()
    for t in TRAITS.values():
        eval_only.add(t.unseen_object)
        eval_only.update(t.semantic_objects)
    for path in list(DYN_DIR.glob("*.train.jsonl")) + list(DYN_DIR.glob("*.heldout.jsonl")):
        raw = path.read_text()
        for oid in eval_only:
            assert f'"{oid}"' not in raw, f"eval-only id {oid!r} leaked into {path.name}"
    for t in TRAITS.values():
        raw = (DYN_DIR / f"round{t.round}_{t.name}.unseen.jsonl").read_text()
        for rec in map(json.loads, raw.splitlines()):
            traited = [o["id"] for o in rec["scene_state"]["objects"] if o.get("traits")]
            assert traited == [t.unseen_object], \
                f"unseen split for {t.name} used {traited}, want [{t.unseen_object}]"
    print("ok isolation")


def test_semantic_records_hide_traits_but_grade_truthfully():
    for t in TRAITS.values():
        path = DYN_DIR / f"round{t.round}_{t.name}.semantic.jsonl"
        for rec in map(json.loads, path.read_text().splitlines()):
            assert '"traits"' not in json.dumps(rec["scene_state"]), \
                f"{path.name}: traits visible in observed scene"
            assert any(o.get("traits") for o in rec["sim_state"]["objects"]), \
                f"{path.name}: sim_state lost the ground-truth trait"
            gold = json.dumps(rec["target"])
            assert grade(rec, gold)["success"], f"{path.name}: gold fails grading"
    print("ok semantic")


def _ablate(plan, drop_arg=None, drop_skill=None):
    out = []
    for step in json.loads(json.dumps(plan)):
        if drop_skill and step["skill"] == drop_skill:
            continue
        if drop_arg:
            step.get("args", {}).pop(drop_arg, None)
        out.append(step)
    return out


def test_composition_rules_jointly_load_bearing():
    for a, b in SOLVABLE_PAIRS:
        fam = comp_family(a, b)
        for i, inst in enumerate(generate_instances(fam, 25, seed=13)):
            gold = solve(inst)
            validate_plan({"plan": gold})
            world = execute_plan(inst.scene_state, gold)
            assert world.satisfies(inst.goal), f"{fam}[{i}]: gold missed goal"

            ablations = []
            if "fragile" in (a, b):
                ablations.append(_ablate(gold, drop_arg="care"))
            if "heavy" in (a, b):
                ablations.append(_ablate(gold, drop_arg="grip"))
            if "sealed" in (a, b) and any(s["skill"] == "open" for s in gold):
                ablations.append(_ablate(gold, drop_skill="open"))
            if "slippery" in (a, b):
                s = inst.slots
                ablations.append([
                    {"skill": "navigate_to", "args": {"target": s["object"]}},
                    {"skill": "push", "args": {"object": s["object"],
                                               "target": s["target"]}},
                    {"skill": "done", "args": {}},
                ])
            for abl in ablations:
                validate_plan({"plan": abl})
                try:
                    w = execute_plan(inst.scene_state, abl)
                    assert not w.satisfies(inst.goal), \
                        f"{fam}[{i}]: single-rule-ablated plan reached the goal"
                except SkillError:
                    pass  # blocked, as required
    print("ok composition")


def test_excluded_pairs_absent():
    excluded = {p for p, v in COMP_PAIRS.items() if v != "composed"}
    assert frozenset({"hot", "slippery"}) in excluded
    for pair in excluded:
        a, b = sorted(pair, key=lambda t: TRAITS[t].round)
        assert comp_family(a, b) not in ALL_FAMILIES
    assert len(SOLVABLE_PAIRS) == 5
    print("ok exclusions")


def test_clmetrics_hand_computed():
    # T=3 rounds; row 0 = base.
    M = [
        [0.1, 0.2, 0.3],   # base
        [0.9, 0.2, 0.4],   # after r1
        [0.7, 0.8, 0.5],   # after r2
        [0.6, 0.6, 0.9],   # after r3 (final)
    ]
    m = cl_metrics(M)
    assert abs(m["acc_final"] - (0.6 + 0.6 + 0.9) / 3) < 1e-9
    # AIA: (0.9)/1, (0.7+0.8)/2, (0.6+0.6+0.9)/3 -> mean
    assert abs(m["aia_auc"] - (0.9 + 0.75 + 0.7) / 3) < 1e-9
    # BWT: ((0.6-0.9) + (0.6-0.8)) / 2
    assert abs(m["bwt"] - (-0.25)) < 1e-9
    # FWT: ((0.2-0.2) + (0.5-0.3)) / 2
    assert abs(m["fwt"] - 0.1) < 1e-9
    # Forgetting: (max(0.7 [r2 only? rows 2..2]) ... ) — rows j+1..T-1:
    #   j=0: max(R[1][0], R[2][0]) - R[3][0] = 0.9-0.6 = 0.3
    #   j=1: max(R[2][1]) - R[3][1] = 0.8-0.6 = 0.2
    assert abs(m["forgetting"] - 0.25) < 1e-9
    assert m["acquisition"] == [0.9, 0.8, 0.9]
    print("ok clmetrics")


if __name__ == "__main__":
    test_split_isolation()
    test_semantic_records_hide_traits_but_grade_truthfully()
    test_composition_rules_jointly_load_bearing()
    test_excluded_pairs_absent()
    test_clmetrics_hand_computed()
    print("ok")
