"""Conditional Predictive Alignment. Only the cross moment is residualized."""

import torch
from .mh_peira import MHPEIRALoss, _validate, second_moments, energy_from_moments
from .residual_projection import basis, full_rank_basis


def conditional_moments(z, features, *, full_rank=False, fraction=1.0):
    _validate(z, (1,))
    if features.shape[:-1] != z[..., :-1, :].shape[:-1] or features.device != z.device:
        raise ValueError(
            "need one conditioning row per adjacent pair, on latent device"
        )
    with torch.autocast(device_type=z.device.type, enabled=False):
        u, rank = full_rank_basis(features) if full_rank else basis(features)
        z = z if z.dtype == torch.float64 else z.float()
        u = u.to(z.dtype)
        x, y = (v.flatten(-3, -2) for v in (z[..., :-1, :], z[..., 1:, :]))
        raw, n = second_moments(z, 1)
        a, b = u.mT @ x, u.mT @ y
        removed = a.mT @ b
        s = raw - fraction * (removed + removed.mT) / x.shape[-2]
        with torch.no_grad():
            stats = dict(
                rank=rank,
                pairs=x.shape[-2],
                projected_fraction=(a.square().sum((-1, -2)) + b.square().sum((-1, -2)))
                / (x.square().sum((-1, -2)) + y.square().sum((-1, -2))).clamp_min(
                    1e-20
                ),
            )
        return s, n, stats


def direct_residual_energy(z, features, reg=0.1):
    if not 0 < reg < float("inf"):
        raise ValueError("positive finite ridge required")
    s, n, _ = conditional_moments(z, features)
    return energy_from_moments(s, n, reg)["energy"]


class ResidualH1(MHPEIRALoss):
    """Pass z trimmed to eligible source/target pairs and fixed design features."""

    def __init__(self, latent_dim, *, full_rank=False, fraction=1.0, **kwargs):
        super().__init__(latent_dim, horizons=(1,), **kwargs)
        self.full_rank = full_rank
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must lie in [0,1]")
        self.register_buffer(
            "fraction", torch.tensor(float(fraction), dtype=torch.double)
        )

    def forward(self, z, features, *, update_ema=None):
        with torch.autocast(device_type=z.device.type, enabled=False):
            s, n, stats = conditional_moments(
                z, features, full_rank=self.full_rank, fraction=self.fraction
            )
            result = self._forward_full_precision(
                z, update_ema=update_ema, moments_fn=lambda *_: (s, n)
            )
            return {**result, **stats}
