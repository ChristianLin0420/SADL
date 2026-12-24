"""Matched-backbone Slow SVReg variant, including its inference-time gate."""

import torch
from shared_model import SharedJEPA


def slowness(z):
    b = z[..., -24:].float()
    return b.diff(dim=1).square().sum(-1).mean() / (
        2 * b.var(dim=(0, 1), correction=0).sum()
    ).clamp_min(1e-8)


class SlowJEPA(SharedJEPA):
    def __init__(self, **kw):
        super().__init__(**kw)
        assert not self.predict_residual
        self.gate = torch.nn.Parameter(torch.full((192,), 0.1))

    def predict(self, embedding, action_embedding):
        return embedding + self.gate * super().predict(embedding, action_embedding)
