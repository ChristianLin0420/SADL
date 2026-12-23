import experiments.cpa_continue.screen as scr
from experiments.cpa_continue.screen import *
from experiments.cpa_continue.transition import Model, opt, update

T = R / "repair"
scr.T = T


def rows(r):
    return torch.cat([r, 1280 + torch.stack([2 * r, 2 * r + 1], 1).flatten()])


def subset(d, i):
    return {k: v[i] for k, v in d.items()}


def avg(p):
    return p.mean(1, keepdim=True)


def contrast(p):
    return p - avg(p)


def score(net, d, p):
    s, h = net(inputs({**d, "p": p}, "base")).sigmoid().unbind(-1)
    return h + (1 - h) * s


def save(path, **kw):
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            **{
                k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                for k, v in kw.items()
            }
        )
    path.with_suffix(".tmp").replace(path)


def restore(path, d):
    state, head = torch.load(path, map_location="cuda", weights_only=True)
    m = Model().cuda()
    m.load_state_dict(state)
    net = Net(inputs(d, "base")).cuda()
    net.load_state_dict(head)
    return m.eval().requires_grad_(False), net.eval().requires_grad_(False)
