from .report import *

rows = []
for i, dom in enumerate(["paired", "native"]):
    data = np.load(W / f"bank{i}.npz")
    yy = data["y"]
    old = own(Q.reshape(3, -1, 16))[0] if i == 0 else truth[0, 300:]
    y = np.broadcast_to(yy, (3, 512, 8))
    mismatch = int((old[:, 0] != yy[:, 0]).sum())
    for arm in ["cpa", "mse", "rank", "setloss", "frozen"]:
        s = np.stack([data[arm + str(t)] for t in seeds])
        for k, m in [("raw", 0), ("selected", lock[dom]["decision"][arm]["margin"])]:
            idx = choose(s, m)
            ret = val(y, idx)
            info = dict(
                success=ret.mean(1),
                switched=(idx > 0).sum(1),
                gained=(ret > y[..., 0]).sum(1),
                lost=(ret < y[..., 0]).sum(1),
            )
            rows += per(
                info,
                arm,
                domain=dom,
                mode=k,
                bank_oracle=yy.max(1).mean(),
                ref=yy[:, 0].mean(),
                ref_mismatch=mismatch,
            )
write("learned", rows)
write(
    "fixed_actors",
    [
        dict(domain=dom, actor=k, success=t)
        for i, dom in enumerate(["paired", "native"])
        for f in [np.load(W / f"bank{i}.npz")]
        for k, t in zip(f["keys"], f["y"].mean(0))
    ],
)
