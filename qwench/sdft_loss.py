"""The SDFT objective: analytic per-token KL on on-policy rollouts.

The student π_θ(·|x) is trained to match the teacher π(·|x,c) on the student's own
(on-policy) response tokens. At each visited prefix the full-vocabulary KL is computed
analytically (marginalize over the vocab rather than a sampled scalar) — the paper's
lowest-variance estimator.

Direction: the paper's Eq. 1 writes the *reverse* KL, D_KL(π_θ ‖ π(·|x,c)), but the
official implementation (github.com/idanshen/Self-Distillation, `distil_trainer.py`,
default alpha=0) computes the per-token *forward* KL, D_KL(teacher ‖ student), and the
README clarifies the published results used exactly that: on-policy sampling + per-token
forward KL. Forward KL is mass-covering with bounded, cross-entropy-like gradients — no
mode-seeking sharpening pressure — which matters for stability when the teacher is an
EMA of the student. We default to "forward" to match the published results and keep
"reverse" available for ablation.

Aggregation matches the official code: per-sequence mean over masked tokens (the caller
averages across the batch).

This module is pure torch and CPU-testable; the trainers import it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def analytic_token_kl(
    student_logits: torch.Tensor,   # [B, T, V] — requires grad
    teacher_logits: torch.Tensor,   # [B, T, V] — detached (EMA teacher)
    mask: torch.Tensor,             # [B, T] — 1 on response tokens, 0 elsewhere
    direction: str = "forward",
) -> torch.Tensor:
    """Mean over masked tokens of the per-position KL, differentiable in student.

    direction="forward": KL(teacher_t ‖ student_t) = Σ_v q_v (log q_v − log p_v)
        (official-code default; what produced the paper's results)
    direction="reverse": KL(student_t ‖ teacher_t) = Σ_v p_v (log p_v − log q_v)
        (the paper's Eq. 1 as written; mode-seeking, collapse-prone)
    """
    log_p = F.log_softmax(student_logits, dim=-1)
    log_q = F.log_softmax(teacher_logits.detach(), dim=-1)
    if direction == "forward":
        kl_per_token = (log_q.exp() * (log_q - log_p)).sum(dim=-1)  # [B, T]
    elif direction == "reverse":
        kl_per_token = (log_p.exp() * (log_p - log_q)).sum(dim=-1)  # [B, T]
    else:
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    denom = mask.sum().clamp_min(1.0)
    return (kl_per_token * mask).sum() / denom
