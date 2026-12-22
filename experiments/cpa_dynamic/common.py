"""Immutable input partitions and paired visual-training states."""

import os, sys
from experiments.cpa_timing import core, probes
from experiments.cpa_timing.core import (
    Runner,
    OLD,
    read,
    sha,
    atomic_json,
    atomic_torch,
    extract,
    torch,
    np,
    hashlib,
    Path,
)
from experiments.pusht_confirm.device import verify
from experiments.pusht.design import windows

T = Path("docs/mh_peira/conditional/dynamic")
R = Path("runs/dynamic")
DEVICE = int(os.environ["CUDA_VISIBLE_DEVICES"])
UUID = [
    "GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d",
    "GPU-4f8bb35c-ac71-b8a7-65fb-9814090084c8",
]
DEV = [7510, 7511]


def start(seed, stage):
    r = verify(DEVICE)
    assert r["cuda_uuid"] == UUID[DEVICE]
    r.pop("process_listing")
    r.update(
        torch=str(torch.__version__),
        python=sys.version,
        card=torch.cuda.get_device_name(0),
    )
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    T.mkdir(exist_ok=True, parents=True)
    R.mkdir(exist_ok=True, parents=True)
    atomic_json(T / f"{seed}_{stage}_gpu.json", r)
    print(seed, stage, r, flush=True)
    core.D = T
    probes.D = T / f"gpu{DEVICE}"
    probes.R = R
    b = core.Bank(dev=True)
    visual = read(T.parent / "pusht/evidence/split.json")["episodes"]
    decision = read(T.parent / "decision/evidence/tasks.json")["episodes"]
    assert not set(visual) & set(decision)
    skip = set(visual + decision)
    old = np.load(OLD / "data.npz")["ids"]
    np.testing.assert_array_equal(old, visual)
    extra = [
        int(e)
        for e in np.random.default_rng(751012).permutation(b.ids["train"])
        if e not in skip and b.lengths[e] >= 41
    ][:512]
    assert len(extra) == 512
    ids = sorted(set(b.ids["train"]) - skip - set(extra))
    eligible = windows(b.lengths, ids)
    assert len(eligible) > 0
    parts = dict(
        mask=visual[:512],
        diagnostics=visual[512:768],
        check=visual[768:1024],
        anchor=visual[1024:1280],
        branches=extra[:256],
        guard=extra[256:384],
        head_fit=extra[384:],
        head=decision[:768],
        training=ids,
        eligible=int(len(eligible)),
        total=int(len(b.starts)),
    )
    assert sum(len(v) for v in parts.values() if isinstance(v, list)) == len(
        set(x for v in parts.values() if isinstance(v, list) for x in v)
    )
    atomic_json(T / f"gpu{DEVICE}/partition.json", parts)
    return b, parts, eligible


def runner(seed, b, eligible):
    r = Runner(b, seed)
    # Retain exact step and batch counts. Draw a second permutation when needed.
    g = np.random.default_rng(seed)
    r.order = np.r_[g.permutation(eligible), g.permutation(eligible)][: len(b.starts)]
    assert len(r.order) == len(b.starts)
    return r


def save_measurement(r, bank):
    row = probes.measure(r, bank)
    r.curve.append(row)
    atomic_json(T / f"{r.seed}_prefix.json", r.curve)


def prefix(seed):
    b, parts, allowed = start(seed, "prefix")
    r = runner(seed, b, allowed)
    bank = probes.prepare(b)
    warm = R / f"{seed}_warm.pt"
    fork = R / f"{seed}_fork.pt"
    cp = R / f"{seed}_prefix.pt"
    if fork.exists():
        r.restore(fork)
        assert r.i == 2304
        return
    if cp.exists():
        r.restore(cp)
    if r.i < 256:
        r.run(256)
        r.calibrate()
        save_measurement(r, bank)
        r.save(warm)
        r.branch("H")
        r.save(cp)

    def hook(r):
        if r.i % 512 == 256:
            save_measurement(r, bank)
        if r.i % 256 == 0:
            r.save(cp)

    r.run(2304, hook)
    assert r.i == 2304 and len(r.curve) == 5
    r.save(fork)
    atomic_json(
        T / f"{seed}_fork.json",
        dict(
            sha=sha(fork),
            warm=sha(warm),
            peak=torch.cuda.max_memory_allocated(),
            order=hashlib.sha256(r.order.tobytes()).hexdigest(),
        ),
    )
    print("prefix complete", seed, flush=True)


if __name__ == "__main__":
    prefix(int(sys.argv[1]))
