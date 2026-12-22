"""Server-side integrity check of inputs, treatment coverage and persisted checkpoints."""

from .cache import *
import platform, subprocess, importlib.metadata


def main():
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,driver_version,memory.total",
        "--format=csv",
    ]
    gpu = subprocess.check_output(cmd, text=True).strip().splitlines()
    code = [
        p
        for p in Path("experiments/cpa_interaction").glob("*.py")
        if p.name not in ("analysis.py", "figures.py", "tables.py")
    ]
    code += [
        Path(p)
        for p in [
            "src/mh_peira_svreg/interaction.py",
            "src/mh_peira_svreg/direction.py",
            "src/engine.py",
            "experiments/cpa_timing/core.py",
            "experiments/cpa_timing/probes.py",
            "experiments/cpa_decision/fit.py",
            "experiments/cpa_decision/tasks.py",
            "experiments/cpa_dynamic/common.py",
            "experiments/cpa_interaction/exec.sh",
        ]
    ]
    packages = [
        "torch",
        "numpy",
        "scipy",
        "timm",
        "transformers",
        "h5py",
        "pygame",
        "pymunk",
        "stable-worldmodel",
        "hydra-core",
        "einops",
        "torchvision",
    ]
    versions = {}
    for k in packages:
        try:
            versions[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            versions[k] = "unregistered"
    inputs = list(R.glob("*.npz")) + [
        R / "pixels.npy",
        Path("docs/mh_peira/conditional/decision/evidence/fit.npz"),
        Path("runs/gate2a/episodes.json"),
    ]
    for k in ["train", "rotation", "translation"]:
        assert digest(R / f"{k}.npz") == read(J / f"{k}.json")["sha"]
    assert len(read(J / "server_archive.json")) >= 84
    for name, sha in read(J / "server_archive.json").items():
        assert digest(R / "checkpoints" / name) == sha
    for s in range(7520, 7524):
        for key in "A B EC EF TEC TEF C F N W P Q V U Y H D S K RC RF".split():
            assert digest(F / f"{s}_{key}.pt") == read(J / f"{s}_{key}.json")["sha"]
        assert all(v["exact"] for v in read(J / f"{s}_replay.json").values())
    write(
        J / "provenance.json",
        dict(
            base="6c102183b3cbc398165c73eee29fe33b9206adf5",
            gpu=gpu,
            python=platform.python_version(),
            versions=versions,
            code={str(p): digest(p) for p in sorted(code)},
            inputs={str(p): digest(p) for p in sorted(inputs)},
            native={
                p.name: digest(p) for p in sorted((J / "score").glob("*_native.npy"))
            },
        ),
    )


if __name__ == "__main__":
    main()
