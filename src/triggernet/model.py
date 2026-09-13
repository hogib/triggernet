"""The network: a learned correction to smoothed seismicity.

Not a runnable script -- imported only.

**The model does not predict a map. It predicts a correction to one.**

    logits = log(long_term_map) + f(inputs)
    forecast = softmax(logits over the support)

This is the single most important decision in the repo and it follows directly
from what was already measured: the long-term map is worth +0.48 nats per event
over uniform, and a network asked to produce a map from scratch would spend its
capacity rediscovering that before it could add anything. Starting from it
instead means the model only ever has to learn the *deviation* -- which is the
triggering kernel, the thing that is actually unknown.

Two consequences make this trainable on a catalogue this size.

**It starts at the baseline, exactly.** The final convolution is initialised to
zero, so `f` is identically zero and the model's first forward pass reproduces
smoothed seismicity. Training can only move away from a strong forecast, and any
improvement is visible as a departure from zero.

**It cannot collapse.** The failure mode of the earlier conv attempt in this
project was a near-constant output, which here would mean `f = 0`, which is the
baseline rather than chance.

The architecture is deliberately small and fully convolutional. Fully
convolutional because the model is trained pooled across regions and has to
apply the same kernel to crust it has never seen; a dense layer would tie
parameters to absolute position and destroy that. Small because even pooled
across regions this is ~10^4 training events, not 10^6.
"""
import torch
import torch.nn as nn

from triggernet.features import N_CHANNELS


class TriggerNet(nn.Module):
    """Predicts a per-cell log-intensity correction to the long-term map.

    Fully convolutional, so it applies unchanged to any grid size and to
    regions it was not trained on.
    """

    def __init__(self, in_channels=N_CHANNELS, width=32, depth=3, dropout=0.1):
        """Initializes the network.

        Args:
            in_channels: Input channels (see `features.channel_names`).
            width: Filters per hidden convolution.
            depth: Hidden convolution blocks.
            dropout: Dropout applied after each block.
        """
        super().__init__()
        layers, c = [], in_channels
        for _ in range(depth):
            layers += [nn.Conv2d(c, width, kernel_size=3, padding=1),
                       nn.GroupNorm(1, width),
                       nn.GELU(),
                       nn.Dropout2d(dropout)]
            c = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, 1, kernel_size=1)
        # Zero init: the correction starts identically zero, so the untrained
        # model reproduces the long-term map exactly rather than noise.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def n_parameters(self):
        """Trainable parameters.

        Returns:
            The count as an int.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def correction(self, x):
        """The log-intensity correction for one batch.

        Args:
            x: Standardised input stack, (batch, channels, size, size).

        Returns:
            (batch, size, size) correction in log space. Zero everywhere at
            initialisation.
        """
        return self.head(self.body(x)).squeeze(1)

    def forward(self, x, log_prior, support):
        """Forecast log-probabilities over the support.

        Args:
            x: Standardised input stack, (batch, channels, size, size).
            log_prior: Log of the long-term map, (batch, size, size).
            support: Boolean support mask, (batch, size, size).

        Returns:
            (batch, size * size) log-probabilities, normalised over the
            support, with unsupported cells at -inf.
        """
        logits = log_prior + self.correction(x)
        logits = logits.masked_fill(~support, float("-inf"))
        return torch.log_softmax(logits.flatten(1), dim=1)


def event_nll(log_probs, event_cells, event_counts):
    """Negative log-likelihood of the observed events.

    This is the evaluation metric, used directly as the loss: the model is
    trained on exactly the quantity it is scored by, so a lower loss is an
    information gain and nothing is lost in translation between them.

    Args:
        log_probs: (batch, size * size) log-probabilities from `forward`.
        event_cells: (batch, max_events) padded cell indices of the observed
            events.
        event_counts: (batch,) how many entries of each row are real.

    Returns:
        Tuple of (summed negative log-likelihood, total events). Dividing the
        first by the second gives the per-event figure the metric uses.
    """
    batch, max_events = event_cells.shape
    idx = torch.arange(max_events, device=event_cells.device)
    valid = idx.unsqueeze(0) < event_counts.unsqueeze(1)
    gathered = log_probs.gather(1, event_cells.clamp(min=0))
    # torch.where, not multiplication by the mask. Padded entries index cell 0,
    # which may be outside the support and therefore -inf, and -inf * 0 is NaN
    # rather than 0. Masking has to exclude those values, not scale them.
    gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
    return -gathered.sum(), int(event_counts.sum().item())
