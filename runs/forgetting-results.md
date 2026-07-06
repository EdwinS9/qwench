# Forgetting experiments — results log

Durable record of the SFT-vs-SDFT forgetting runs (the raw logs lived on ephemeral
cloud pods; this captures the numbers). MMLU = general-capability probe (200 questions
unless noted); plan-success = symbolic-grader held-out.

## 1. LoRA (Modal) — no forgetting
- Setup: LoRA SDFT/SFT, Qwen3-8B, ~1–2 epochs.
- Result: MMLU ≈0.71 for base, SFT, and SDFT — **no measurable forgetting** (drop ≈0).
- Reason: LoRA trains ~1% of params → inherently forgetting-resistant. Can't distinguish
  SFT vs SDFT on the forgetting axis.

## 2. Full-FT premise (4B, lr=1e-5, 3 epochs) — still no forgetting
- base mmlu 0.698 → full-FT SFT mmlu 0.688 (drop +0.01, noise); plan 0.30 → 1.00.
- Conclusion: mild training even at full-FT doesn't forget on our small data.

## 3. Forget sweep (4B, lr=5e-5, full-FT, per-epoch) — forgetting ACHIEVED
- base mmlu 0.69 (W&B `qwench-forget-sweep`; an earlier draft of this entry said 0.73 —
  wrong) → SFT mmlu 0.505 by epoch 2 (step 334), held ~0.505–0.52 through epoch 20+.
- **~19-point MMLU drop** while plan-success = 1.00. This is the regime where forgetting
  appears (hot LR + over-training past convergence). The run was cut by a network blip
  at epoch 14, but the signal is clear. **Caveat: does not reproduce under the July
  library stack — see entry 6.**

## 4. H2H (4B, lr=5e-5, full-FT, 30 epochs) — SFT forgets, SDFT COLLAPSED
- base mmlu 0.690, plan 0.30
- **SFT**: mmlu 0.485 (−0.205), plan 0.985 — forgot ~20 pts, kept the task.
- **SDFT**: held mmlu ~0.62 / plan ~0.44 for epochs 1–4, then **diverged at epoch 5**
  → mmlu 0.29 (≈ random), plan 0.00. Training instability, NOT a real finding.
- Diagnosis: self-referential reverse-KL target (teacher = student's own EMA) with no
  ground-truth anchor, run at lr=5e-5 / no-warmup / fast-EMA → feedback loop → runaway.
  Possibly compounded by the 4B in-context teacher being below the ~7B ICL threshold.

## 5. Faithfulness audit vs paper + official code (2026-07-03) — method was NEVER run
Audited against arXiv:2601.19897 and github.com/idanshen/Self-Distillation. Two
first-order divergences in our implementation (both fixed; see SPEC.md "Corrections"):
- **Demo pairing**: paper conditions the teacher on the example's OWN gold demonstration
  (`(x_i, c_i)` pairs); we picked a different same-family example ("leak avoidance"),
  severing the distillation pathway. With the fix, the 4B gate gap jumped to **+29.5%**
  (student 0.311 / teacher 0.606, n=132, runs/20260703-095258) vs ~15% before.
- **KL direction**: paper Eq. 1 writes reverse KL, but the official README clarifies the
  published results used per-token FORWARD KL (official default alpha=0). Reverse KL's
  mode-seeking gradients match the June-24 collapse signature (grad-norm spike at
  step ~1670 ≈ epoch 20 — not "epoch 5": the old spe was computed from micro-batches,
  4x off). Also fixed: pure temp-1.0 rollouts (Qwen3 generation_config silently injects
  top_k=20), EMA α=0.01/step (official value), optimizer-step epoch accounting.

## 6. H2H paper protocol (4B, 2 epochs, runs/20260703-100312) — SDFT stable, no forgetting
- base: mmlu 0.690, plan 0.303.
- **SFT** (bs4, constant 5e-5): plan 1.000, mmlu 0.680 (−0.010).
- **SDFT** (paper recipe: own-demo teacher, forward KL, temp-1.0 rollouts, eff. batch 32,
  cosine+warmup, EMA 0.01): plan 0.303→**0.712**, mmlu 0.690→**0.690 (±0.000)**;
  best snap 0.700 (+0.010). Stable end-to-end — no collapse, healthy rollouts.
  The old cross-demo/reverse-KL variant needed ~16 epochs to reach 0.44 and then diverged.
- **Library-drift caveat**: SFT no longer forgets at 2 epochs under the July stack
  (0.680 vs June's 0.505 at the same step count/config — current TRL/transformers changed
  training dynamics, likely loss normalization/prompt masking). Entry-3's cliff moved.

## 7. H2H 8 epochs (4B, runs/20260703-125059) — SFT still flat; SDFT format-collapse at sustained 5e-5
- **SFT**: 8 epochs @ constant 5e-5 → mmlu 0.680–0.695 the entire run (plan 1.000 from
  epoch 1). Confirms entry-6 caveat: the June forgetting cliff does not exist under the
  July stack even at 4x the training. The forgetting baseline needs hotter settings.
- **SDFT** (paper recipe, sdft_lr=5e-5): healthy at step 10 (plan 0.652), plan 0.000 by
  step 20; collapse guard stopped the arm (saved ~3h GPU). NEW failure mode vs June:
  mmlu UNCHANGED (0.690), KL ~0.04, grad-norm 1–2, rollout len ~120 (no degeneracy) —
  the *output format* drifted until nothing parsed/graded. Trigger: with 8 epochs,
  warmup_ratio 0.1 = 17 steps, so the run sat at peak 5e-5 from step 18 (the successful
  2-epoch run only touched 5e-5 for ~2 steps before cosine decay). Sustained 5e-5 is too
  hot for full-FT SDFT; suspected mechanism is the paper's §4.5 artifact (student inherits
  the teacher's demo-conditioned preamble -> strict-JSON parse fails). snap() now logs the
  failure-stage mix + a sample generation on collapse to confirm next time.

## 8. Cliff hunt + SDFT stable envelope (4B, runs/20260703-h2h-chain) — frontier mapped
- **SFT @ 1e-4, 4 ep**: mmlu 0.690 -> 0.205 by epoch 0.5 (below chance), plan 1.000 by
  epoch 1.5. **SFT @ 2e-4, 4 ep**: same (0.215-0.220). With 5e-5 flat (entry 7), the SFT
  frontier on the July stack is: <=5e-5 no forgetting + full task; >=1e-4 catastrophic.
  There is NO regime on this task where SFT must trade capability for task success —
  tuned SFT simply wins, so single-task H2H contrasts here are inherently artificial.
- **SDFT @ 1e-5, 8 ep (killed by choice at step ~110/168, epoch ~5.3)**: stable through
  5+ epochs at sustained peak LR (the regime that killed 5e-5 within 3 steps), mmlu flat
  0.675-0.690 throughout, plan 0.53 -> 0.65 then PLATEAUED at 0.62-0.65 for 70+ steps
  ≈ the teacher's own ceiling (gate: teacher-with-gold-demo = 0.606). Failure-stage mix
  (execution ~32%) mirrors the teacher's — the student converged onto the teacher's
  distribution, error profile included. This quantifies the paper's <7B warning: at 4B
  the demo-conditioned teacher re-derives its own gold plan wrong 40% of the time, and
  SDFT can't exceed that. Fix = scale (8B) or a task where the demo is USED not
  re-derived (knowledge injection).

## Data version note (2026-07-04)
`data/dynamics/` regenerated with the v2 benchmark: train/heldout pools shrink to 3 of 4
ids per trait (4th id = unseen-object eval split), plus new eval-only files per round
(`.unseen.jsonl`, `.semantic.jsonl` — traits hidden from the observed scene, graded via
`sim_state`) and 5 composition files (`comp_<a>_<b>.eval.jsonl`). Numbers on pre-v2 round
files are not comparable. Seed 0 throughout.

## 9. Three-arm sequential rounds, Qwen3-4B (2026-07-06) — the benchmark delivers
Gate (fixed prompts, round-1 fragile): student 0.182, teacher **1.000** (+81.8%) — with
argument domains documented in the catalog, a 4B teacher applies a stated rule perfectly.
All arms: 5 rounds, exemplar-free, acquisition 1.00 on every round. Logs:
runs/20260706-{145438 adapters, 164010 sft, 164022 sdft}; W&B project qwench-rounds.

| arm | acc_final | AIA | BWT | FWT | MMLU drift | comp (at best) | comp (merged) |
|---|---|---|---|---|---|---|---|
| SFT | 0.200 | 0.480 | **-1.000** | -0.292 | 0.690->0.555 | 0.00 | — |
| adapters | **1.000** | **1.000** | **0.000** | -0.088 | none (frozen) | 0.4-0.96 routed | **0.00** |
| SDFT | 0.559 | 0.862 | -0.551 | -0.038 | none (0.68-0.695) | **1.00** (frag+sealed @r2), 0.96 (frag+heavy @r4) | n/a (shared) |

- **SFT = serial overwriting**: after each round, everything else is ~0 — including
  behaviors the base had for free and base-task competence (0.305->0.000 after the hot
  round). MMLU erodes 13.5 pts. FWT negative: training one rule damages the others.
- **Adapters = perfect isolation, zero synthesis**: retention 1.00 by construction,
  MMLU exactly frozen; but linear-merged adapters score 0.00 on every composition pair,
  and semantic-split routing falls to the base model. Knowledge is quarantined.
- **SDFT = consolidation, with structured interference**: held fragile/sealed/heavy/
  slippery at 0.96-1.00 through four rounds in ONE set of weights; MMLU flat; base-task
  competence IMPROVED 0.305->0.50 (positive transfer). Two failure modes, both
  structured: (a) mechanically CONTRADICTORY rules interfere — hot ("push, don't pick")
  is destroyed by heavy/slippery training ("pick and carry") and never coexists;
  (b) late-round drift — round 5 knocked fragile 1.00->0.18. Crucially, **learned rules
  COMPOSE**: fragile+sealed = 1.00 once both were in-weights, fragile+heavy = 0.96 —
  where adapter-merging gives 0.00. Composition decays exactly as its component rules
  drift (1.00->0.84->0.48->0.04).

Headline: **isolation wins retention, consolidation wins composition** — the crossover
the benchmark was built to expose. SDFT is the only arm that accumulates knowledge into
shared weights at all (AIA 0.86), preserves general capability, and synthesizes rules;
its open problems are conflicting-mechanism interference and late-round drift.

Follow-ups: copy-teacher ablation (isolate the protection mechanism), interference
study (round-order permutations; is hot-vs-carry a fundamental limit?), rehearsal-free
drift mitigations (lower late-round LR, EMA anchoring), 8B scale.

## Direction (2026-07-03): single-task forgetting H2Hs are exhausted on this benchmark.
Next: household knowledge-injection task — facts streamed over rounds, plans that require
stored facts, retention measured per round. There, context genuinely must be distilled
into weights (can't ride in the prompt forever), the teacher applies facts instead of
re-deriving plans (no ICL-ceiling tax), and forgetting = losing earlier facts (task-level,
no MMLU heat required). Ablation worth running alongside: copy-permitted teacher
(on-policy states + ~gold targets) to isolate where SDFT's forgetting protection lives.
