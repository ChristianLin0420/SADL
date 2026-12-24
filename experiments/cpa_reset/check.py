import torch
from mh_peira_svreg.conditional_alignment import scores, whiten


def verify():
    torch.manual_seed(3)
    ep = torch.tensor([1, 2, 1, 4, 6, 7], device="cuda")

    def draw(n, t=4):
        return torch.randn(6, t, n, device="cuda", dtype=torch.double)

    for mode in [
        "random",
        "zero",
        "repeat",
        "constant",
        "swap",
        "shuffle",
        "singular",
        "identical",
    ]:
        z, f, q = draw(4), draw(7), draw(3, 3)
        if mode == "zero":
            z.zero_()
        if mode == "constant":
            q.fill_(1)
        if mode == "swap":
            z = z.flip(1)
        if mode == "shuffle":
            q = q.roll(2, 0)
        if mode == "singular":
            z[:, :, 1:] = z[:, :, :1].clone()
        if mode == "identical":
            f = z.clone()
        if mode == "repeat":
            z[2] = z[0]
        z.requires_grad_()
        for name in ["J", "S", "forward"]:

            def fun(x, ref=False):
                return scores(whiten(x), f.to(x), q.to(x), ep, ref)[name]

            y = fun(z)
            g = torch.autograd.grad(y, z)[0]
            y2 = fun(z, True)
            torch.testing.assert_close(y, y2)
            torch.testing.assert_close(g, torch.autograd.grad(y2, z)[0])
            if mode == "random":
                v = draw(4)
                torch.testing.assert_close(
                    ((fun(z + 1e-6 * v) - fun(z - 1e-6 * v)) / 2e-6),
                    (v * g).sum(),
                    atol=1e-6,
                    rtol=1e-6,
                )
                t = z.detach().float().requires_grad_()
                torch.testing.assert_close(
                    torch.autograd.grad(fun(t), t)[0], g.float(), atol=2e-5, rtol=2e-4
                )
            torch.testing.assert_close(
                y,
                scores(
                    whiten(z).repeat(2, 1, 1),
                    f.repeat(2, 1, 1),
                    q.repeat(2, 1, 1),
                    ep.repeat(2),
                )[name],
            )
        print(mode, "ok")
    for args in [(z, f, q, ep * 0), (z, f, q[:, :1], ep)]:
        try:
            scores(*args)
        except ValueError:
            continue
        raise AssertionError
    print("validations ok")


if __name__ == "__main__":
    verify()
