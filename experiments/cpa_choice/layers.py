"""Time-resolved probes on saved ordinary hosts. Same episode groups as reset."""

from experiments.cpa_reset.probe import readings, labels
from experiments.cpa_reset.host import (
    Data,
    T,
    model,
    get,
    batch,
    receive,
    pilot_predict,
)
import numpy as np, torch, sys, os, json, time
from pathlib import Path

B = Path(os.environ["B"])


def forecast(m, z, a):
    out = [z[:, 0:1]]
    for j in range(a.size(1)):
        q = torch.cat(out, 1)
        out.append(
            m.predict(q[:, -3:], m.action_encoder(a[:, : j + 1])[:, -3:])[:, -1:]
        )
    return torch.cat(out, 1)


def layers(m, x):
    v = m.encoder(x, interpolate_pos_encoding=True, output_hidden_states=True)
    out = {}
    for k in (3, 6, 9, 12):
        h = v.hidden_states[k]
        out[f"cls{k}"] = h[:, 0]
        out[f"pool{k}"] = h[:, 1:].mean(1)
    out["enc"] = v.last_hidden_state[:, 0]
    out["code"] = m.projector(out["enc"])
    return out


@torch.no_grad()
def main(j, n):
    receive("choice_layers" + str(j))
    d = Data()
    m = model(9530).eval()
    ids = np.r_[d.probe, d.val]
    idx = d.offset[ids] + np.random.default_rng(9530).integers(d.l[ids] - 39)
    y = labels(d, idx)
    fit = len(d.probe)
    start = time.time()
    for pos, (s, k) in enumerate(
        (s, k) for k in [100, 0, 2, 5, 10, 20, 40, 60, 80] for s in [9501, 9502, 9503]
    ):
        path = B / f"latent{s}_{k}.npz"
        if pos % n != j or path.exists():
            continue
        m.load_state_dict(
            torch.load(
                T / f"models/{s}_host_normal/m{k}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        rows = []
        for p in range(0, len(idx), 32):
            x, a, _ = get(batch(d, idx[p : p + 32]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = layers(m, x[:, -1])
                z = m.encode(dict(pixels=x))["emb"]
                r["teacher"] = pilot_predict(m, z, a[:, 1:8])[:, -1]
                for h in [1, 3, 5]:
                    r[f"free{h}"] = forecast(m, z[:, 7 - h :], a[:, 8 - h : 8])[:, -1]
            rows.append({key: v.float().clone() for key, v in r.items()})
        Z = {key: torch.cat([v[key] for v in rows]) for key in rows[0]}
        scores = readings(Z, y, fit)
        path.with_suffix(".json").write_text(json.dumps(scores, allow_nan=False))
        np.savez(
            B / f"temp{j}.npz",
            **{key: v.cpu().numpy() for key, v in Z.items()},
            y=y.cpu().numpy(),
            ids=ids,
            fit=fit,
            idx=idx,
        )
        (B / f"temp{j}.npz").replace(path)
        print(s, k, scores["code_block"], scores["code_arm"], time.time() - start)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
