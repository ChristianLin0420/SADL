"""Parallel independent seeds on the second L20Y. Leave downstream scoring on GPU 0."""

import sys
from .train import *
from experiments.pusht_confirm.device import verify as verify_gpu


def main():
    gpu = verify_gpu(1)
    gpu.pop("process_listing")
    assert gpu["cuda_uuid"] == "GPU-4f8bb35c-ac71-b8a7-65fb-9814090084c8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gpu.update(
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(0),
        python=sys.version,
    )
    primary = read(D / "train_gpu.json")
    assert primary["physical_gpu"] == 0 and all(
        primary[k] == gpu[k] for k in ("device", "torch", "python")
    )
    atomic_json(D / "second_gpu.json", gpu)
    print("second", gpu, flush=True)
    b = Bank(dev=True)
    prior = read(D / "probes.json")
    bank = prepare(b)
    assert prior == read(D / "probes.json")
    for seed in range(7406, 7410):
        train(seed, b, bank)
        assert all(verify(seed, k) for k in PAIR)
        atomic_json(D / f"device_{seed}.json", gpu)
    print("second worker complete", flush=True)


if __name__ == "__main__":
    main()
