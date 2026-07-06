"""Verify analytic_token_kl matches a reference KL computation. Skips without torch."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import torch
except ModuleNotFoundError:
    print("skip (no torch) — run on the Modal image")
    sys.exit(0)

from qwench.sdft_loss import analytic_token_kl


def _ref_kl(a, b):
    """KL(softmax(a) ‖ softmax(b)) per position: Σ p (log p − log q)."""
    log_p = torch.log_softmax(a, -1)
    log_q = torch.log_softmax(b, -1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def test_matches_reference_and_masks():
    torch.manual_seed(0)
    B, T, V = 2, 5, 17
    s = torch.randn(B, T, V, requires_grad=True)
    t = torch.randn(B, T, V)
    mask = torch.ones(B, T)
    mask[0, 3:] = 0  # mask out some tokens

    # forward (default): KL(teacher ‖ student) — the official-code setting
    got_fwd = analytic_token_kl(s, t, mask)
    ref_fwd = (_ref_kl(t, s) * mask).sum() / mask.sum()
    assert torch.allclose(got_fwd, ref_fwd, atol=1e-5), (got_fwd.item(), ref_fwd.item())

    # reverse: KL(student ‖ teacher) — paper Eq. 1 as written
    got_rev = analytic_token_kl(s, t, mask, direction="reverse")
    ref_rev = (_ref_kl(s, t) * mask).sum() / mask.sum()
    assert torch.allclose(got_rev, ref_rev, atol=1e-5), (got_rev.item(), ref_rev.item())

    # both directions are non-negative, zero iff identical distributions
    assert got_fwd.item() >= 0 and got_rev.item() >= 0
    same = analytic_token_kl(s, s.detach().clone(), mask)
    assert same.item() < 1e-6

    # gradients flow to the student in both directions
    got_fwd.backward(retain_graph=True)
    assert s.grad is not None and torch.isfinite(s.grad).all()
    s.grad = None
    got_rev.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()

    # invalid direction rejected
    try:
        analytic_token_kl(s, t, mask, direction="sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for bad direction")
    print("ok")


if __name__ == "__main__":
    test_matches_reference_and_masks()
