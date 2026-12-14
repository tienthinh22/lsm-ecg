"""Correction 1 (3.4): the Gamma distribution as [1] describes it."""
import torch


class GammaShapeScale(torch.distributions.Gamma):
    """PyTorch's Gamma distribution taking a scale instead of a rate as its second argument.

    [1] passes the mean mu as PyTorch's second argument, which is the rate. Read as a scale, as [1] intends:
    Gamma(shape k, scale mu / k), mean mu.

    Use it only through construction.gammaAsDescribed(), which puts it in place of torch.distributions.Gamma while
    the authors' class builds a liquid of [1].

    Contract: the same as torch.distributions.Gamma(concentration, 1 / scale): its samples, mean (concentration x
    scale) and random stream are PyTorch's own."""

    def __init__(self, concentration, scale, validate_args = None):
        """Gamma(concentration, rate = 1 / scale)."""
        super().__init__(concentration, 1.0 / torch.as_tensor(scale, dtype = torch.float32), validate_args)
