from experiments.cpa_interaction.base import (
    Learner,
    core,
    torch,
    np,
    write,
    digest,
    verify,
    DEVICE,
    UUID,
)
import sys, time, json
from pathlib import Path

D = Path("runs/encoder_dynamics")
O = Path("docs/mh_peira/conditional/encoder_dynamics")


def setup(tag):
    rec = verify(DEVICE)
    assert rec["cuda_uuid"] == UUID[DEVICE]
    rec.pop("process_listing", None)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    write(O / f"{tag}_device.json", dict(**rec, torch=str(torch.__version__)))
    print(rec, flush=True)


def run(s):
    setup(f"{s}_A")
    r = Learner(s)
    p = D / f"{s}_A.pt"
    if p.exists():
        r.restore(p)
    start = time.time()
    while r.i < 768:
        r.train_to(min(768, r.i + 128), "acquire", "A")
        r.save(p)
        write(
            O / f"{s}_A.json",
            dict(
                seed=s,
                steps=r.i,
                seconds=time.time() - start,
                peak=torch.cuda.max_memory_allocated(),
                logs=r.logs,
                sha=digest(p),
            ),
        )


if __name__ == "__main__":
    run(int(sys.argv[1]))
