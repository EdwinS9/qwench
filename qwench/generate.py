"""Phase 1 data generation.

Pipeline per task family:
    1. generate scene instances (tasks.py)
    2. construct the gold plan (solver.py)
    3. structurally validate the plan against the schemas (skills.py)
    4. EXECUTE the plan in the symbolic world and confirm it reaches the goal (world.py)
       -- only verified examples are kept; a failure is logged and dropped.
    5. attach a templated instruction + thinking rationale (instructions.py)

Output: JSONL records, split into train / heldout. The heldout split feeds the
Phase 2 teacher-beats-student gate and the Phase 5 comparison.

    python -m qwench.generate --per-family 200 --out data/

When the ManiSkill executor lands, step 4 calls it instead of the symbolic World;
everything else is unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import copy

from .dynamics import ROUNDS, SOLVABLE_PAIRS, TRAITS, comp_family
from .instructions import make_instruction, make_thinking
from .skills import PlanInvalid, validate_plan
from .solver import solve
from .tasks import FAMILIES, Instance, generate_instances
from .world import SkillError, execute_plan


def _strip_traits(scene: dict[str, Any]) -> dict[str, Any]:
    """Observed scene for the semantic split: ground-truth traits removed."""
    out = copy.deepcopy(scene)
    for o in out["objects"]:
        o.pop("traits", None)
    return out


def build_record(inst: Instance, rng: random.Random) -> dict[str, Any] | None:
    """Return a verified training record, or None if the plan fails validation/execution."""
    plan = solve(inst)
    try:
        validate_plan({"plan": plan})
    except PlanInvalid as e:
        print(f"  [drop] {inst.family}: invalid plan ({e})")
        return None
    try:
        world = execute_plan(inst.scene_state, plan)
    except SkillError as e:
        print(f"  [drop] {inst.family}: execution failed ({e})")
        return None
    if not world.satisfies(inst.goal):
        print(f"  [drop] {inst.family}: plan did not reach goal {inst.goal}")
        return None
    rec = {
        "task_family": inst.family,
        "instruction": make_instruction(inst, rng),
        "scene_state": inst.scene_state,
        "target": {"thinking": make_thinking(inst, plan), "plan": plan},
        "goal": [list(p) for p in inst.goal],  # kept for sim grading at eval time
    }
    if inst.hide_traits:
        # Semantic split: the model OBSERVES scene_state (no traits); the grader
        # EXECUTES sim_state (ground truth). See grade.py.
        rec["sim_state"] = inst.scene_state
        rec["scene_state"] = _strip_traits(inst.scene_state)
    return rec


def _write_split(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows):5d} -> {path}")


def _generate_families(families: list[str], per_family: int, heldout_frac: float,
                       seed: int, rng: random.Random) -> tuple[list, list, int]:
    train, heldout, dropped = [], [], 0
    for fi, family in enumerate(families):
        print(f"[{family}] generating {per_family} instances...")
        for inst in generate_instances(family, per_family, seed=seed + fi):
            rec = build_record(inst, rng)
            if rec is None:
                dropped += 1
                continue
            (heldout if rng.random() < heldout_frac else train).append(rec)
    return train, heldout, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SDFT skill-planning data.")
    ap.add_argument("--per-family", type=int, default=200)
    ap.add_argument("--heldout-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--dynamics", action="store_true",
                    help="generate the evolving-dynamics rounds (data/dynamics/round<r>_*) "
                         "instead of the base four-family task data")
    ap.add_argument("--per-eval-split", type=int, default=25,
                    help="examples per unseen/semantic/composition eval file")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    total_dropped = 0

    if args.dynamics:
        def _eval_rows(family: str, n: int, seed: int) -> list[dict[str, Any]]:
            rows = []
            for inst in generate_instances(family, n, seed=seed):
                rec = build_record(inst, rng)
                if rec is None:
                    raise SystemExit(f"ERROR: eval-split example failed ({family})")
                rows.append(rec)
            return rows

        # One train/heldout pair PER ROUND (train pools = 3 seen ids) plus the
        # unseen-object and semantic-inference eval splits — the CL stream.
        for trait_name in ROUNDS:
            t = TRAITS[trait_name]
            train, heldout, dropped = _generate_families(
                [t.family], args.per_family, args.heldout_frac,
                args.seed + 100 * t.round, rng)
            total_dropped += dropped
            base = args.out / "dynamics" / f"round{t.round}_{t.name}"
            _write_split(train, base.with_suffix(".train.jsonl"))
            _write_split(heldout, base.with_suffix(".heldout.jsonl"))
            _write_split(_eval_rows(f"{t.family}_unseen", args.per_eval_split,
                                    args.seed + 100 * t.round + 1),
                         base.with_suffix(".unseen.jsonl"))
            _write_split(_eval_rows(f"{t.family}_semantic", args.per_eval_split,
                                    args.seed + 100 * t.round + 2),
                         base.with_suffix(".semantic.jsonl"))
        # Composition eval files (one per solvable pair, eval-only)
        for i, (a, b) in enumerate(SOLVABLE_PAIRS):
            _write_split(_eval_rows(comp_family(a, b), args.per_eval_split,
                                    args.seed + 1000 + i),
                         args.out / "dynamics" / f"comp_{a}_{b}.eval.jsonl")
    else:
        train, heldout, dropped = _generate_families(
            list(FAMILIES), args.per_family, args.heldout_frac, args.seed, rng)
        total_dropped += dropped
        _write_split(train, args.out / "train.jsonl")
        _write_split(heldout, args.out / "heldout.jsonl")

    if total_dropped:
        raise SystemExit(
            f"ERROR: {total_dropped} examples failed verification — fix solver/world.")


if __name__ == "__main__":
    main()
