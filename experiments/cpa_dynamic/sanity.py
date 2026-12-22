"""Lightweight test of the episodic objective and its gradients on training data."""

from .targets import *
from .certificate import choose


def main(s):
    b, parts, allowed = start(s, "sanity")
    r = runner(s, b, allowed)
    r.restore(R / f"{s}_warm.pt")
    target = Targets(s)
    loss = target.loss(r)
    loss.backward()
    g = torch.nn.utils.clip_grad_norm_(
        r.model.parameters(), 1.0, error_if_nonfinite=True
    )
    assert g > 0
    x = target.risks(r)
    assert all(np.isfinite(v).all() for v in x.values())
    z, u = target.moments(r)
    diag, _ = choose(z, u)
    record = dict(
        gradient=float(g),
        loss=loss.item(),
        warm=diag,
        risks={k: float(v.mean()) for k, v in x.items()},
        peak=torch.cuda.max_memory_allocated(),
    )
    atomic_json(T / f"{s}_sanity.json", record)
    print("sanity", s, record["gradient"], record["peak"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
