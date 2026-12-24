import torch, numpy as np, os, json, time
from pathlib import Path
from experiments.pusht_confirm.device import verify

D = Path("runs/compatibility")
O = Path("docs/mh_peira/conditional/compatibility")


def setup(tag):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    rec = verify(gpu)
    rec.pop("process_listing", None)
    rec.update(torch=str(torch.__version__), tag=tag)
    (O / f"{tag}_gpu.json").write_text(json.dumps(rec))
    print(rec, flush=True)
    return gpu


def project(u, R=0.25):
    # u shape (...,1+d,in,out), Euclidean projection onto sum of two Frobenius norms
    n = u[..., 0, :, :].norm(dim=(-2, -1))
    m = u[..., 1:, :, :].flatten(-3).norm(dim=-1)
    t = torch.maximum((n + m - R) * 0.5, torch.maximum(n, m) - R).relu()
    f = lambda a: (1 - t / a.clamp_min(1.0e-24)).relu()
    return torch.cat(
        [
            u[..., :1, :, :] * f(n)[..., None, None, None],
            u[..., 1:, :, :] * f(m)[..., None, None, None],
        ],
        -3,
    )
