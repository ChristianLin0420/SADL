"""Keep the frozen parents, trained models and heads on the server across RAM cache loss."""

from pathlib import Path
from .cache import F, R, J, write, read, digest
import shutil, time, sys, torch


def archive():
    torch.set_num_threads(1)
    dst = R / "checkpoints"
    dst.mkdir(exist_ok=True)
    todo = [
        f"{s}_{k}"
        for s in range(7520, 7524)
        for k in "A B EC EF TEC TEF H F C P Q N W Y D S U V K RC RF".split()
    ]
    files = {}

    def copy(p):
        loc = dst / p.name
        if not loc.exists():
            shutil.copyfile(p, loc)
        assert digest(loc) == digest(p)
        files[p.name] = digest(loc)

    while todo:
        for name in list(todo):
            if not (J / f"{name}.json").exists():
                continue
            p = F / f"{name}.pt"
            assert digest(p) == read(J / f"{name}.json")["sha"]
            if shutil.disk_usage(dst).free < 4 * 2**30:
                raise OSError("storage reserve reached")
            if name.split("_")[1] in ("A", "B"):
                copy(p)
            else:
                state = torch.load(p, map_location="cpu", weights_only=False)["model"]
                model = dst / f"{name}_weights.pt"
                if not model.exists():
                    torch.save(state, model)
                restored = torch.load(model, map_location="cpu", weights_only=True)
                assert all(torch.equal(restored[k], w) for k, w in state.items())
                files[model.name] = digest(model)
            if (F / f"{name}_readout.pt").exists():
                copy(F / f"{name}_readout.pt")
            todo.remove(name)
            print(name, len(todo), flush=True)
        if todo:
            time.sleep(15)
    for s in range(7520, 7524):
        copy(F / f"{s}_head.pt")
    write(J / "server_archive.json", files)


if __name__ == "__main__":
    archive()
