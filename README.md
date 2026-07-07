# qwench

**Self-Distillation Fine-Tuning (SDFT) of Qwen3-8B for robot skill planning.**

`qwench` is a faithful, from-the-paper reimplementation of SDFT — *Self-Distillation
Enables Continual Learning* (Shenfeld, Damani, Hübotter & Agrawal,
[arXiv:2601.19897](https://arxiv.org/abs/2601.19897)) — applied to a high-level robot
**skill-planning** task: an LLM that maps a natural-language instruction and a scene
description to a sequence of robot skill calls. It exists to learn the method on a
useful, auto-gradable task and to study whether it holds at the 8B scale.

The headline question SDFT answers: *how do you teach a model a new skill from
demonstrations without it forgetting everything else?*

---

## What SDFT is

Ordinary supervised fine-tuning (SFT) on new demonstrations causes **catastrophic
forgetting** — the model gains the new skill but degrades elsewhere. On-policy RL avoids
this but needs a reward function you usually don't have. **SDFT recovers on-policy-style
learning from demonstrations alone, with no reward model**, by making the model its own
teacher:

- **Student** `π_θ(y | x)` — the model answering from the instruction + scene `x` alone.
- **Teacher** `π(y | x, c)` — the *same* model, additionally shown the example's **own
  gold demonstration** `c` in context (the paper's dataset is `(x_i, c_i)` pairs). It is
  better only because it can see the worked answer — and that demo content reaches the
  weights *only* through the teacher's demo-conditioned distribution.

SDFT distills the teacher's in-context-boosted behavior back into the weights so the
student no longer needs the example. Because the student only ever imitates a slightly
better version of *itself*, it stays close to what it already knew — which is what
curbs forgetting.

Per training step:

1. **Rollout** — the student samples its own plan for `x` (on-policy, pure temp-1.0
   sampling, no top-p/top-k truncation).
2. **Dual scoring** — those response tokens are scored under both the student and the
   teacher (same model + the example's gold demonstration in the prompt).
3. **Loss** — analytic per-token **forward** KL `D_KL(π(·|x,c) ‖ π_θ(·|x))` over the
   response tokens (`qwench/sdft_loss.py`). The paper's Eq. 1 writes the reverse KL,
   but the official implementation's README clarifies the published results used the
   per-token forward KL — mass-covering, with bounded cross-entropy-like gradients.
4. **EMA teacher** — the teacher tracks an exponential moving average of the student
   (`α = 0.01`/step), updated after each optimizer step.

A short **go/no-go gate** precedes training: confirm that the demonstration-conditioned
teacher clearly out-plans the bare student. If it doesn't, SDFT has nothing to distill.

---

## Task: LLM-as-planner

- **Input** — a natural-language instruction plus a JSON description of the scene state.
- **Output** — an ordered list of **skill calls** from a fixed API
  ([`schemas/skills.json`](schemas/skills.json)): `navigate_to, pick, place, open,
  close, push, detect, done`.
- **Grader** — a symbolic world model (`qwench/world.py`) executes the plan and checks
  the goal condition, so every plan is auto-graded (parse → schema → execution → goal).
  A ManiSkill-backed executor is the planned drop-in for physical fidelity; the plan
  format and goal checks are unchanged.

This mirrors the paper's strongest result (tool use), retargeted to robot primitives,
and follows the LLM-as-planner pattern of SayCan / Code-as-Policies.

---

## The evolving-dynamics continual-learning benchmark

The repo's centerpiece: a benchmark where continual learning is genuinely *necessary*
— the world's physics grows one rule per round (fragile items shatter without
`care=true`; hot items must be pushed, never grasped; …), each rule is enforced by the
executor and provably load-bearing, and the model must absorb the stream into its
weights exemplar-free without losing earlier rounds. Eval splits probe how knowledge
is stored: unseen-object (trait vs token binding), semantic-inference (concept binding,
trait hidden), and composition (two rules in one plan).

Three learning strategies at Qwen3-4B, all with perfect per-round acquisition:

| arm | final acc | BWT | MMLU | composition (merged/best) |
|---|---|---|---|---|
| sequential SFT | 0.20 | −1.00 | −13.5 pts | 0.00 |
| adapter-per-round + routing | **1.00** | **0.00** | frozen | **0.00** merged |
| SDFT | 0.56 | −0.55 | flat | **1.00** at best |

**Isolation wins retention; consolidation wins composition.** Full analysis, matrices,
and reproduction commands: **[REPORT.md](REPORT.md)**. Benchmark design:
`qwench/dynamics.py` + SPEC.md; sequential driver: `training/forget_rounds.py`.

### Where the data comes from

Each example is `(instruction, scene_state) → gold_plan`, generated procedurally with no
hand-labeling and no API dependency — the world model is both the source and the grader:

- **scene_state** — a symbolic scene ([`schemas/scene_state.json`](schemas/scene_state.json)).
- **gold_plan** — constructed from the task's `(initial state → goal)` by a small
  per-family solver, then **executed and kept only if it reaches the goal**.
- **instruction** — templated phrasings of the goal (relation-consistent with the plan).

Four task families: PickAndPlace · Open/Close articulated · Push · Stack. Regenerate with
`python -m qwench.generate` (writes `data/train.jsonl` and `data/heldout.jsonl`).

---

## Layout

```
schemas/        Skill API + plan + scene-state JSON schemas
qwench/         data generation, symbolic world/executor, grader, shared prompts
  world.py        symbolic executor + goal checker (enforces the dynamics rules)
  dynamics.py     trait-rule registry: rounds, vocab, eval-split pools, comp pairs
  tasks.py        scene + goal generators per family (incl. dynamics + splits)
  solver.py       procedural gold-plan construction (incl. generic comp solver)
  skills.py       plan validation against the schemas
  prompts.py      student / teacher message construction (paper template)
  grade.py        stage-aware plan grader (sim_state-aware for the semantic split)
  sdft_loss.py    analytic per-token forward/reverse-KL objective
  clmetrics.py    ACC / AIA / BWT / FWT / forgetting from the round matrix
  generate.py     generate → validate → execute/verify → split (+ --dynamics)
data/           generated train/heldout JSONL + data/dynamics/ round files
eval/gate.py    teacher-beats-student go/no-go gate (Modal or direct)
training/       SFT + SDFT trainers, sequential-rounds driver (forget_rounds.py)
deploy/         RunPod launch/watch/resume scripts (detached runs, auto-teardown)
tests/          world rules, validator, grader stages, KL loss, split isolation
```

The SDFT trainer (`training/sdft.py`) is a custom subclass of HF `transformers.Trainer`
implementing the rollout → dual-forward → analytic reverse-KL → EMA loop by hand. (TRL's
`GKDTrainer` was the conceptual reference but is not used; `trl` is only the SFT
baseline's dependency.)

**Reproduction, hyperparameters, GPU notes, and run commands live in [SPEC.md](SPEC.md).**

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Citation

This project reimplements the method from:

```bibtex
@misc{shenfeld2026selfdistillation,
  title         = {Self-Distillation Enables Continual Learning},
  author        = {Shenfeld, Idan and Damani, Mehul and H\"ubotter, Jonas and Agrawal, Pulkit},
  year          = {2026},
  eprint        = {2601.19897},
  archivePrefix = {arXiv}
}
```

See [CITATION.cff](CITATION.cff) to cite this repository.
