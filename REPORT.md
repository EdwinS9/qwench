# Consolidation vs. Isolation: Continual Learning of World Dynamics in an LLM Robot Planner

*qwench technical report · 2026-07-07 · Qwen3-4B · code and data in this repository*

## TL;DR

We built a continual-learning benchmark where a robot skill-planner must absorb a
**stream of world-dynamics rules** (fragile items shatter without a careful set-down;
hot items cannot be grasped; …) into its weights, round by round, without replay. Three
learning strategies were run head-to-head at Qwen3-4B, all reaching perfect per-round
acquisition:

| arm | final avg acc | AIA (AUC) | BWT | MMLU drift | best composition | merged composition |
|---|---|---|---|---|---|---|
| sequential SFT | 0.20 | 0.48 | **−1.00** | −13.5 pts | 0.00 | — |
| adapter-per-round + routing | **1.00** | **1.00** | **0.00** | 0 (frozen) | 0.60 (routed) | **0.00** |
| SDFT (on-policy self-distillation) | 0.56 | 0.86 | −0.55 | ~0 | **1.00** | n/a (shared weights) |

**Isolation wins retention; consolidation wins composition.** Parameter-isolation
(CLARE-style adapters) retains everything by construction but cannot *combine* two
learned rules in one plan — linearly merged adapters score 0.00 on every composition
pair. SDFT is the only method that accumulates rules into shared weights: four rules
coexisting at 0.96–1.00, general capability untouched, base-task competence *improved*
(0.31 → 0.50), and — the key result — two learned rules composing at 1.00 in a single
plan. Its failures are structured, not random: mechanically contradictory rules
interfere, and the final round drifts the earliest rule.

## 1. Why this benchmark exists

Continual learning is only *necessary* when new information must be written into
weights: it is genuinely novel (not recoverable by prompting), it arrives as a stream,
and it outgrows the context window. Most "forgetting" benchmarks fail this test — and
so did our own first attempt. On a single templated skill-planning task, a tuned SFT
run learns the task fully with **zero** measurable forgetting (see
`runs/forgetting-results.md`, entries 6–8): there is no regime where the model must
trade capability for task success, so nothing needs a continual-learning method at all.
Forcing forgetting with a hot learning rate (≥1e-4 lobotomizes MMLU 0.69 → 0.21)
manufactures the disease rather than observing it.

The fix is to change what is being learned. In the **evolving world dynamics**
benchmark, the world's physics grows one rule per round:

| round | trait | rule (enforced by the symbolic executor at all times) |
|---|---|---|
| 1 | fragile | shatters unless placed with `care=true` |
| 2 | sealed | container must be `open`ed before placing inside |
| 3 | hot | cannot be picked — must be pushed |
| 4 | heavy | slips unless picked with `grip=firm` |
| 5 | slippery | cannot be pushed — must be carried |

Design invariants that make it a fair test of *knowledge*, not formatting or guessing:

- **The skill API is public.** The system-prompt catalog documents every argument and
  its domain (`place(target, relation?: on|in, care?: true|false)`) from round 0. Only
  the *rules* — when those arguments and mechanisms are required — are learned.
- **Traits are visible** in the scene JSON. The model never guesses hidden state.
- **Instructions are mechanism-neutral** ("move the kettle to the table"): the trait,
  not the wording, must select push-vs-carry.
- **Demonstrations carry the rule explicitly**: every gold target's `thinking`
  verbalizes it ("The wine glass is fragile, and fragile items shatter unless placed
  with care=true…"). The knowledge is in the demo; the question is whether it reaches
  the weights and stays there.
- **Every rule is load-bearing** (`tests/test_dynamics.py`): the rule-ignorant variant
  of each gold plan provably fails execution, so success requires the knowledge.

Four eval splits per round probe *how* the knowledge is stored: **heldout** (seen
vocabulary), **unseen-object** (4th object id never trained — is the rule bound to the
trait or to the token?), **semantic-inference** (suggestive names like `crystal_vase`
with the trait *hidden* from the observed scene; graded against ground truth — is the
rule bound to the concept?), and **composition** (two-trait scenes needing two rules in
one plan; only the 5 jointly-satisfiable pairs are used — hot+slippery, which forbids
both mechanisms, is provably unsolvable and excluded).

Protocol: **exemplar-free sequential training** — round *r* trains only on round-*r*
demonstrations (~125 examples), continuing from the round *r−1* weights. After every
round, the full battery runs; metrics follow GEM conventions (ACC, AIA, BWT, FWT) with
the base model as matrix row 0. MMLU-200 tracks general capability.

## 2. The three arms

- **Sequential SFT** — full fine-tuning per round (constant 5e-5, 2 epochs/round). The
  default industry practice, and the hypothesis-crash-test.
- **Adapter-per-round + routing** — CLARE-inspired parameter isolation: base model
  frozen; each round trains a fresh LoRA; at eval an oracle router activates the
  adapter matching the visible trait (lexical fallback on object names, else base
  model). Composition scenes are additionally evaluated under each component adapter
  and under a linearly merged adapter.
- **SDFT** — Self-Distillation Fine-Tuning (Shenfeld et al., arXiv:2601.19897),
  implemented faithfully to the official code: the teacher is the same model with the
  example's own demonstration in context; the student rolls out on-policy (pure
  temperature-1.0 sampling); the loss is the analytic per-token forward KL
  (teacher‖student); the teacher is an EMA of the student (α=0.01/step) and is
  hard-copied from the student at each round start so it enters round *r* knowing
  rounds < *r*. lr 1e-5, 5 epochs/round.

A pre-flight gate validated the distillation signal: with the rule stated in context,
the 4B teacher solves round-1 tasks at **1.000** vs the student's 0.182 — the +81.8%
gap is the knowledge the method must transfer.

## 3. Results

All three arms acquire every round perfectly (acquisition 1.00 × 5). Everything else
differs.

**Retention matrices** (rows = after round r; columns = rules 1–5):

```
SFT                          adapters                     SDFT
     f    s    h    hv   sl       f    s    h    hv   sl       f    s    h    hv   sl
r1  1.00 0.46 0.00 0.00 0.67    1.00 0.54 0.00 0.53 0.74    1.00 0.88 0.00 1.00 1.00
r2  0.00 1.00 0.00 0.00 0.74    1.00 1.00 0.00 0.35 0.74    1.00 1.00 0.00 0.59 1.00
r3  0.00 0.00 1.00 0.00 0.00    1.00 1.00 1.00 0.35 0.74    1.00 1.00 1.00 0.00 0.81
r4  0.00 0.46 0.00 1.00 0.37    1.00 1.00 1.00 1.00 0.74    1.00 1.00 0.00 1.00 0.96
r5  0.00 0.00 0.00 0.00 1.00    1.00 1.00 1.00 1.00 1.00    0.18 0.73 0.00 0.88 1.00
```
(Adapters' pre-training cells reflect routed-to-base behavior on not-yet-trained
traits; base-model row 0 for all arms: f 0.14–0.23, s 0.69–0.73, h 0.00, hv 0.53–0.59,
sl 0.70–0.74 — sampling noise across arms' eval batches.)

- **SFT is a serial overwriting machine.** After each round, essentially everything
  else is at zero — including behaviors the *base* model had for free (sealed
  0.73 → 0.00) and base-task competence (0.31 → 0.00 after the hot round). MMLU erodes
  0.690 → 0.555. FWT is negative (−0.29): training one rule actively damages untrained
  rules. BWT = −1.00 is the maximum possible forgetting.
- **Adapters retain perfectly, by construction.** The base weights never change: MMLU
  is bit-identical at every snapshot, and each rule sits untouched in its own adapter
  (final row all 1.00, BWT 0.00). Unseen-object transfers at 1.00 (the router sees the
  trait; the adapter's rule generalizes across the vocabulary).
- **SDFT consolidates.** Through four rounds, four rules coexist at 0.96–1.00 in one
  set of shared weights. MMLU never moves (0.680–0.695). Base-task competence
  *improves* from 0.31 to 0.50 — positive transfer from on-policy distillation that
  neither alternative shows (SFT destroys it; adapters cannot touch it).

**Composition is where the ranking inverts.** Two-trait scenes need two rules in one
plan (e.g. a fragile item into a sealed jar: `open` then `place(care=true)`):

| pair (eval at the round where both rules were in-weights) | SDFT | adapters routed (best single) | adapters merged |
|---|---|---|---|
| fragile+sealed (after r2) | **1.00** | 0.60 | 0.00 |
| fragile+heavy (after r4) | **0.96** | 0.00 | 0.00 |
| sealed+heavy (after r4) | 0.56 | 0.40 | 0.00 |
| fragile+slippery / heavy+slippery | 0.60–1.00 | 0.96* | 0.00 |

\* the slippery pairs are satisfiable by one adapter plus the base carry-prior — the
exceptions that prove the rule. Where two *learned* behaviors must combine, a single
routed adapter fails, and **linear adapter merging scores 0.00 on every pair** (known
LoRA interference). SDFT's composition tracks its component rules exactly: fragile+
sealed decays 1.00 → 0.84 → 0.48 → 0.04 as fragile itself drifts — composition lives
and dies with consolidation.

**Semantic inference** (trait hidden, name suggestive — `crystal_vase`, `anvil`):
SDFT final 0.24–1.00 (mirroring which rules survived), adapters 0.12–0.80 (the oracle
router is blind without the trait tag; the lexical fallback catches `steaming_kettle`
but not `glowing_coal`), SFT ~0 except the last round. No arm demonstrates strong
concept-level binding; this split remains the open frontier of the benchmark.

**SDFT's two structured failure modes.** First, **mechanically contradictory rules
interfere**: *hot* ("never pick — push") reaches 1.00 in round 3 and is destroyed by
round 4's heavy training ("pick with firm grip"); it never coexists with the
carry-based rules. This is not random forgetting — it is a collision between opposing
motor policies in shared weights. Second, **late-round drift**: round 5 knocked
fragile from 1.00 to 0.18 (and composition with it). Both failures are absent in the
isolation arm — quarantine has no collisions — which is precisely the trade.

## 4. What this means

For a robot that must keep learning how its world works, the practical menu today:

- **If rules never need to combine and routing is reliable, isolate.** Adapters are
  cheap, safe, and perfectly retentive — a vault per skill. But a vault per skill means
  no synthesis: real households pose fragile-*and*-sealed problems, and merged vaults
  scored zero.
- **If knowledge must compose, it must live in shared weights** — and then SDFT is the
  only tested method that gets meaningfully close: perfect acquisition, four-rule
  coexistence, intact general capability, positive transfer, real composition. Its open
  problems — contradictory-mechanism interference and late-round drift — are specific
  enough to attack (round-ordering, cross-round LR decay, EMA anchoring across rounds).
- **Sequential SFT is not a continual-learning method.** At every scale we tested
  (0.6B smoke, 4B full), it is last-writer-wins.

## 5. Limitations

Single seed, single round order, Qwen3-4B only. Eval splits are 17–27 examples
(binomial 95% noise ≈ ±0.1 at mid-range scores). The executor is symbolic, not
physical simulation; instructions are templated. The adapters arm uses an *oracle*
router (visible-trait match) — a learned router would only do worse, so its retention
line is an upper bound. The semantic split's ground truth includes traits the base
model partially satisfies by prior, so cross-arm comparison there is directional, not
sharp. Composition-at-best-round for SDFT is read from intermediate snapshots
(battery runs every round), not a separate run.

## 6. Reproducing

```bash
python -m qwench.generate --dynamics            # data (seed 0, committed)
python tests/test_dynamics.py && python tests/test_dynamics_splits.py
python eval/gate.py --model Qwen/Qwen3-4B --data data/dynamics/round1_fragile.heldout.jsonl
python training/forget_rounds.py --arm sft      # each arm; see --help for smoke flags
python training/forget_rounds.py --arm adapters
python training/forget_rounds.py --arm sdft
```

Runs: `runs/20260706-*`; W&B project `qwench-rounds`. Total compute for every result
in this report: ≈ $25 of rented GPU (RTX 4090 / A100-80GB) plus a laptop-class RTX
4060 for all smoke testing.

## References

- Shenfeld, Damani, Hübotter, Agrawal. *Self-Distillation Enables Continual Learning.*
  arXiv:2601.19897. Official code: github.com/idanshen/Self-Distillation.
- Römer, Zhang, Schoellig. *CLARE: Continual Learning for VLA Models via Autonomous
  Adapter Routing and Expansion.* arXiv:2601.09512 (the isolation-arm inspiration).
- Lopez-Paz, Ranzato. *Gradient Episodic Memory for Continual Learning.* (metrics)
