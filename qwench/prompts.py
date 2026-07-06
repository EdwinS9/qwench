"""Prompt construction for student and teacher, shared by the gate eval and training.

- **Student** sees only the instruction + scene state.
- **Teacher** sees the SAME query plus the example's own gold demonstration, following
  the paper's template ("This is an example for a response to the question: ... Now
  answer with a response of your own, including the thinking process.").

The demonstration is the expert response *for the current example* — the paper's
dataset is pairs (x_i, c_i) where c_i demonstrates x_i (Alg. 1; confirmed by the
official implementation, github.com/idanshen/Self-Distillation `main.py`). This is
the whole information pathway of SDFT: the demo content reaches the weights only
through the teacher's demo-conditioned distribution. An earlier revision of this
module picked a *different* same-family example to "avoid leaking the gold target";
that severed the pathway and left the teacher barely better than the student.

Keeping this in one module guarantees the gate eval and the SDFT trainer build
identical prompts — the whole method depends on the teacher/student prompts differing
ONLY by the in-context demonstration.
"""

from __future__ import annotations

import json
from typing import Any

from .skills import load_skills


def _skill_catalog() -> str:
    """Render the skill API with argument DOMAINS, not just names — a model that has
    never seen `grip` must still know its legal values are normal|firm, or it guesses
    (observed: `grip: true`) and fails schema validation. The API is public knowledge;
    only the dynamics RULES about when to use these args are learned."""
    lines = []
    for name, spec in load_skills().items():
        def fmt(p: str, optional: bool) -> str:
            suffix = "?" if optional else ""
            if p in spec["enums"]:
                return f"{p}{suffix}: {'|'.join(spec['enums'][p])}"
            if spec["types"].get(p) == "boolean":
                return f"{p}{suffix}: true|false"
            return f"{p}{suffix}"
        args = ", ".join([fmt(p, False) for p in spec["required"]]
                         + [fmt(o, True) for o in spec["optional"]])
        lines.append(f"- {name}({args})")
    return "\n".join(lines)


SYSTEM = (
    "You are a robot task planner. Given an instruction and the current scene state, "
    "output a plan as a single JSON object with two fields: `thinking` (a brief rationale) "
    "and `plan` (an ordered list of steps, each {\"skill\": name, \"args\": {...}}). "
    "Use only these skills:\n"
    f"{_skill_catalog()}\n"
    "Every plan must end with a `done` step. Output ONLY the JSON object, no prose."
)


def _user_block(instruction: str, scene_state: dict[str, Any]) -> str:
    return (
        f"Instruction: {instruction}\n"
        f"Scene state:\n{json.dumps(scene_state, indent=2)}"
    )


def student_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _user_block(example["instruction"], example["scene_state"])},
    ]


def teacher_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    """Teacher prompt: the query, its own gold demonstration, then the paper's cue.

    The paper notes this cue "is sufficient to prevent the policy from outputting c
    verbatim and instead elicits a response that reflects the model's understanding
    of the intent behind the demonstration".
    """
    user = (
        _user_block(example["instruction"], example["scene_state"])
        + "\nThis is an example for a response to the question:\n"
        + json.dumps(example["target"])
        + "\nNow answer with a response of your own, including the thinking process."
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


def render_chat(tok, messages: list[dict[str, str]]) -> str:
    """Render messages for generation with Qwen3 'thinking' mode disabled.

    Qwen3 defaults to emitting a `<think>...</think>` block before its answer. We want
    the model's reasoning inside the JSON `thinking` field instead — a separate think
    block would break strict JSON parsing and waste rollout tokens. `enable_thinking` is
    a Qwen-specific template kwarg; it is harmlessly ignored by non-Qwen templates.

    Single source of truth for prompt rendering, so the gate, SFT, and SDFT all tokenize
    student/teacher prompts identically.
    """
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
