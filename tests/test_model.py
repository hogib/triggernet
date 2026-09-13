"""The residual formulation, and the masking that made it trainable."""
import numpy as np
import pytest
import torch

from triggernet.features import N_CHANNELS
from triggernet.model import TriggerNet, event_nll


def prior_and_support(batch=3, size=16, n_masked=20):
    support = torch.ones(batch, size, size, dtype=torch.bool)
    support.view(batch, -1)[:, :n_masked] = False
    p = support.float()
    p = p / p.flatten(1).sum(1)[:, None, None]
    return torch.log(p.clamp(min=1e-30)), support


def test_untrained_model_reproduces_the_prior_exactly():
    """Zero-initialised head means the correction starts at zero, so training
    departs from a forecast already worth +0.48 nats over uniform rather than
    from noise."""
    m = TriggerNet()
    log_prior, support = prior_and_support()
    out = m(torch.randn(3, N_CHANNELS, 16, 16), log_prior, support)
    expected = torch.log_softmax(
        log_prior.masked_fill(~support, float("-inf")).flatten(1), dim=1)
    assert torch.allclose(out, expected, atol=1e-6)


def test_the_correction_is_zero_at_initialisation():
    m = TriggerNet()
    assert torch.all(m.correction(torch.randn(2, N_CHANNELS, 16, 16)) == 0)


def test_a_trained_correction_moves_the_forecast():
    m = TriggerNet()
    torch.nn.init.normal_(m.head.weight, std=0.5)
    log_prior, support = prior_and_support()
    out = m(torch.randn(3, N_CHANNELS, 16, 16), log_prior, support)
    expected = torch.log_softmax(
        log_prior.masked_fill(~support, float("-inf")).flatten(1), dim=1)
    assert not torch.allclose(out, expected, atol=1e-3)


def test_output_is_a_distribution_over_the_support():
    m = TriggerNet()
    torch.nn.init.normal_(m.head.weight, std=0.3)
    log_prior, support = prior_and_support()
    out = m(torch.randn(3, N_CHANNELS, 16, 16), log_prior, support)
    assert torch.allclose(out.exp().sum(1), torch.ones(3), atol=1e-5)
    assert torch.all(out.exp().flatten()[~support.flatten()] == 0)


def test_fully_convolutional_across_grid_sizes():
    """The model is trained pooled across regions and must apply unchanged to
    crust it never saw, including at a different grid size."""
    m = TriggerNet(width=8, depth=2)
    for size in (8, 16, 24):
        log_prior, support = prior_and_support(batch=2, size=size, n_masked=3)
        assert m(torch.randn(2, N_CHANNELS, size, size),
                 log_prior, support).shape == (2, size * size)


def test_padded_events_do_not_poison_the_loss():
    """Padding indexes cell 0, which may be outside the support and therefore
    -inf. Masking by multiplication gives -inf * 0 = NaN; this must not."""
    log_probs = torch.log_softmax(torch.randn(2, 64), dim=1)
    log_probs[:, 0] = float("-inf")            # cell 0 unsupported
    cells = torch.tensor([[5, 9, 0], [7, 0, 0]])
    counts = torch.tensor([2, 1])
    loss, n = event_nll(log_probs, cells, counts)
    assert torch.isfinite(loss) and n == 3


def test_loss_counts_only_the_real_events():
    log_probs = torch.log_softmax(torch.zeros(1, 16), dim=1)
    loss, n = event_nll(log_probs, torch.tensor([[3, 0, 0]]), torch.tensor([1]))
    assert n == 1
    assert float(loss) == pytest.approx(np.log(16))


def test_gradients_reach_the_first_layer():
    m = TriggerNet(width=8, depth=2)
    torch.nn.init.normal_(m.head.weight, std=0.1)
    log_prior, support = prior_and_support(batch=2)
    lp = m(torch.randn(2, N_CHANNELS, 16, 16), log_prior, support)
    loss, _ = event_nll(lp, torch.tensor([[30], [40]]), torch.tensor([1, 1]))
    loss.backward()
    first = m.body[0].weight
    assert first.grad is not None and first.grad.abs().sum() > 0
