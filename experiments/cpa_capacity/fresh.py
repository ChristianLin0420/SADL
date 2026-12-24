"""Four independent visual seeds under the previous controlled curriculum."""

import time, sys
from .common import *
from experiments.cpa_interaction.base import Learner, core, slowness
from experiments.cpa_interaction.cache import digest


def run(s):
    assert s in range(7530, 7534)
    setup(f"{s}_train")
    r = Learner(s)
    for key, end, phase in [
        ("A", 768, "acquire"),
        ("B", 1024, "competition"),
        ("H", 1280, "rescue"),
        ("S", 1280, "rescue"),
    ]:
        path = D / f"{s}_{key}.pt"
        if key == "S":
            r.restore(D / f"{s}_B.pt")
            r.slow = True
            r.model.gate = torch.nn.Parameter(torch.full((192,), 0.1, device="cuda"))
            r.opt.add_param_group({"params": [r.model.gate]})
        if path.exists():
            if key in ["A", "B"]:
                r.restore(path)
            continue
        sec = r.train_to(end, phase, key)
        if key in ["A", "B"]:
            r.save(path)
        else:
            core.atomic_torch(path, dict(model=r.model.state_dict(), i=r.i))
        (O / f"{s}_{key}_train.json").write_text(
            json.dumps(
                dict(
                    seed=s,
                    phase=phase,
                    steps=r.i,
                    seconds=sec,
                    sha=digest(path),
                    peak=torch.cuda.max_memory_allocated(),
                    logs=r.logs[-(768 if key == "A" else 256) :],
                )
            )
        )
        print("saved", key, sec, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
