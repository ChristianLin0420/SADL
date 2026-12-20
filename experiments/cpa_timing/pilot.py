from .core import *


def main():
    b = init("pilot")
    results = []
    for s in [7310, 7311]:
        r = Runner(b, s)
        f = R / f"{s}_warm.pt"
        if not f.exists():
            r.run(256)
            r.calibrate()
            r.save(f)
        for k in ["H", "C"]:
            r.restore(f)
            r.branch(k)
            first = r.update(monitor=True)
            restart = R / f"restart{s}.pt"
            r.save(restart)
            row = r.update(monitor=True)
            check = {
                p: x.detach().cpu().clone() for p, x in r.model.state_dict().items()
            }
            r.restore(restart)
            replay = r.update(monitor=True)
            assert row == replay and all(
                torch.equal(x.cpu(), check[p]) for p, x in r.model.state_dict().items()
            )
            r.run(272)
            mid = r.logs[-1]
            r.branch("H")
            r.run(288)
            results.append(
                dict(
                    seed=s,
                    k=k,
                    first=first,
                    second=row,
                    mid=mid,
                    last=r.logs[-1],
                    change=first.get("dz", 0) / first["gb"],
                    resume=True,
                    peak=torch.cuda.max_memory_allocated(),
                )
            )
            atomic_json(D / "pilot.json", results)
        assert results[-1]["first"]["pred"] == results[-2]["first"]["pred"]
        del r
    assert max(x["change"] for x in results) > 1e-8, "conditioning signal absent"
    print("pilot passes", flush=True)


if __name__ == "__main__":
    main()
