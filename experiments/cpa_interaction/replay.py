"""Compare exact state restoration and gradient budget on identical real batches."""

from .train import *
import copy


def check(s):
    receipt(s, "replay")
    r = Learner(s)
    rows = {}

    def advance():
        r.step("rescue")
        r.extra.finish()
        grads = [
            p.grad.norm() for p in r.model.encoder.parameters() if p.grad is not None
        ]
        return dict(
            model=arch_hash(r.model),
            aux=arch_hash(r.aux),
            readout=arch_hash(r.extra.net),
            row=r.logs[-1],
            encoder=float(torch.stack(grads).norm()),
        )

    for key in ("C", "F"):
        r.restore(cp(s, "B"))
        r.extra = Aux(s, key)
        before = arch_hash(r.aux)
        first = advance()
        assert first["aux"] != before
        live = F / f"{s}_replay.pt"
        r.save(live)
        opt = copy.deepcopy(r.extra.opt.state_dict())
        head = copy.deepcopy(r.extra.net.state_dict())
        second = advance()
        r.restore(live)
        r.extra = Aux(s, key)
        r.extra.net.load_state_dict(head)
        r.extra.opt.load_state_dict(opt)
        repeated = advance()
        assert second == repeated
        recorded = read(J / f"{s}_{key}.json")["logs"]
        assert first["row"] == recorded[0] and second["row"] == recorded[1]
        # Independent loss gradients on the next matched intervention batch.
        term, m = r.extra(r)
        grads = torch.autograd.grad(
            term, list(r.model.encoder.parameters()), allow_unused=True
        )
        grad = float(torch.stack([g.norm() for g in grads if g is not None]).norm())
        assert grad > 0
        rows[key] = dict(
            initial=before, first=first, second=second, exact=True, aux_encoder=grad
        )
    write(J / f"{s}_replay.json", rows)
    print("verified", s, flush=True)


if __name__ == "__main__":
    check(int(sys.argv[1]))
