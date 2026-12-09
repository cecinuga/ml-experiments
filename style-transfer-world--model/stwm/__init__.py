"""STWM, the Style Transfer World Model: attention-free video style transfer.

Frozen open-weight convolutional encoder -> clip-level Gaussian optimal transport in
latent space (zero weights, one knob) -> causal convolutional decoder trained by
reconstruction. No attention, no labels, no paired data.
"""

__version__ = "0.1.0"
