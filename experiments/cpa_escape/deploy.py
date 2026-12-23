# Append to a temporary model copy. This wrapper scores eight candidates.
import sys, os, time

sys.path.append(os.environ["ESC_ROOT"])
from experiments.cpa_escape.update import (
    T,
    R,
    keys,
    np,
    json,
    roll,
    plan,
    mean,
    std,
    alternatives,
    loadhead,
)


class SharedJEPA(SharedJEPA):
    @torch.inference_mode()
    def get_action(self, info, horizon=1, prefix_actions=None):
        a = super().get_action(info, horizon, prefix_actions)
        if getattr(self, "_done", False):
            return a
        self._done = True
        n = len(a)
        assert horizon == 5 and n == 100
        seed = int(os.environ["ESC_SEED"])
        k = int(os.environ["ESC_K"])
        tag = f"{seed}_{k}"
        key = json.loads((T / "selection.json").read_text())[str(k)][
            os.environ["ESC_WHICH"]
        ]
        net = loadhead(tag, "base" if "_" in key else key)
        info = {key: v.to(a.device) for key, v in info.items() if torch.is_tensor(v)}
        z = torch.stack(
            [self.encode(info.copy())["emb"][:, -1], self._encode_goal(info)], 1
        )
        rgb = torch.cat([info["pixels"][:, -1:], info["goal"][:, -1:]], 1)
        img = (
            rgb * a.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
            + a.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
        )
        im = (
            F.avg_pool2d(img.reshape(-1, 3, 224, 224), 14)
            .permute(0, 2, 3, 1)
            .reshape(n, 2, 768)
        )
        x = a.reshape(n, 25, 2) * a.new_tensor(std) + a.new_tensor(mean)
        plans = [x.cpu().numpy()]
        torch.cuda.synchronize()
        t = time.time()
        if k:
            import copy

            m = copy.deepcopy(self)
            prev = info["action"][:, -1].reshape(n, 5, 2).cpu().numpy() * std + mean
            for arm in keys[1:]:
                m.load_state_dict(
                    torch.load(
                        R / f"hf/adapt3072_{arm}/weights_epoch_1.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                h = m.encode(info.copy())["emb"][:, -1]
                plans.append(plan(m, h, m._encode_goal(info), prev))
            bank = np.stack(plans, 1)
        else:
            bank = alternatives(plans[0])
        b = a.new_tensor(bank)
        add = 0
        if "_" in key:
            arm, tau = key.rsplit("_", 1)
            tau = float(tau)
            pars = {
                h: a.new_tensor(w)
                for h, w in np.load(T / "scores" / f"{tag}.npz").items()
            }
            dx = F.normalize((im[:, 0] - pars["c"]) @ pars["L"], dim=-1) @ pars[arm].T
            if arm == "scorer":
                add = tau * dx
            else:
                z[:, 0] += tau * dx @ pars["N"].T
        p = roll(self, z[:, :1].expand(-1, 8, -1), b)
        score = 6 * net(z, im, b, p)[0] + add
        ix = score.argmax(1)
        out = torch.where(
            (ix == 0)[:, None, None],
            a,
            (
                (b[torch.arange(n), ix] - a.new_tensor(mean)) / a.new_tensor(std)
            ).reshape_as(a),
        )
        torch.cuda.synchronize()
        with open(os.environ["ESC_LOG"], "a") as f:
            f.write(
                json.dumps(dict(key=key, ix=ix.tolist(), seconds=time.time() - t))
                + "\n"
            )
        return out
