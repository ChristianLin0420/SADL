from pathlib import Path
import torch, numpy as np, json, os

D = Path("runs/capacity")
O = Path("docs/mh_peira/conditional/capacity")
M = Path("runs/margin")


def setup(tag):
    from experiments.pusht_confirm.device import verify

    k = int(os.environ["CUDA_VISIBLE_DEVICES"])
    proof = verify(k)
    proof.pop("process_listing")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(tag, proof, flush=True)
    (O / f"{tag}_gpu.json").write_text(json.dumps(proof))


def T(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")
