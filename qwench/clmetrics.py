"""Standard continual-learning metrics from a round-by-round accuracy matrix.

Conventions follow GEM (Lopez-Paz & Ranzato 2017) with the row-0-base extension used
by CLARE (Römer et al. 2026): the matrix has T+1 rows and T columns, where

    matrix[i][j] = accuracy on round-(j+1)'s eval set after training through round i,
    and row 0 is the BASE model (before any round) — the FWT baseline.

Pure python, torch-free, so it runs anywhere (CPU tests, the rog box, pods).
"""

from __future__ import annotations

from collections.abc import Sequence


def cl_metrics(matrix: Sequence[Sequence[float]]) -> dict:
    """Compute ACC / AIA (AUC) / BWT / FWT / forgetting from the (T+1) x T matrix."""
    T = len(matrix[0])
    if len(matrix) != T + 1:
        raise ValueError(f"matrix must be (T+1) x T; got {len(matrix)} x {T}")
    R = [list(map(float, row)) for row in matrix]

    # Final average accuracy over all rounds after the last round of training.
    acc = sum(R[T][j] for j in range(T)) / T
    # Average incremental accuracy (iCaRL-style AUC): after each round i, average
    # over the rounds seen so far.
    aia = sum(sum(R[i][j] for j in range(i)) / i for i in range(1, T + 1)) / T
    # Backward transfer (GEM): negative values = forgetting.
    bwt = (sum(R[T][j] - R[j + 1][j] for j in range(T - 1)) / (T - 1)) if T > 1 else 0.0
    # Forward transfer (GEM): accuracy on round j BEFORE training it, vs the base model.
    fwt = (sum(R[j][j] - R[0][j] for j in range(1, T)) / (T - 1)) if T > 1 else 0.0
    # Forgetting (Chaudhry et al.): peak-minus-final per round.
    fgt = (sum(max(R[i][j] for i in range(j + 1, T)) - R[T][j]
               for j in range(T - 1)) / (T - 1)) if T > 1 else 0.0

    return {
        "acc_final": acc,
        "aia_auc": aia,
        "bwt": bwt,
        "fwt": fwt,
        "forgetting": fgt,
        "acquisition": [R[j + 1][j] for j in range(T)],
        "matrix": R,
    }
