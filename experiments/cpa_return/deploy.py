# Appended to a temporary copy of shared_model.py under the unchanged evaluator.
import sys, os, time

sys.path.append(os.environ["RETURN_ROOT"])
from experiments.cpa_return.distill import (
    actor,
    features,
    T,
    Net,
    mean,
    std,
    alternatives,
    np,
    json,
)


class SharedJEPA(SharedJEPA):
    @torch.inference_mode()
    def get_action(self, info, horizon=1, prefix_actions=None):
        a = super().get_action(info, horizon, prefix_actions)
        if getattr(self, "_done", False):
            return a
        self._done = True
        n = len(a)
        assert horizon == 5 and n == 100, (a.shape, horizon)
        seed = int(os.environ["RETURN_SEED"])
        arm = os.environ["RETURN_ARM"]
        mode = os.environ["RETURN_MODE"]
        net = actor() if mode == "direct" else Net(arm)
        where = (
            T / f"direct_{seed}_{arm}.pt"
            if mode == "direct"
            else T / "models" / f"{seed}_{arm}.pt"
        )
        net.load_state_dict(torch.load(where, map_location="cpu", weights_only=True))
        net.cuda().eval()
        torch.cuda.synchronize()
        start = time.perf_counter()
        info = {k: v.to(a.device) for k, v in info.items() if torch.is_tensor(v)}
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
        if mode == "direct":
            ix = net(features(z, im, x)).argmax(-1)
            perp = x.flip(-1) * a.new_tensor([1, -1])
            ramp = torch.linspace(1, -1, 25, device=x.device)[None, :, None]
            val = lambda t: a.new_tensor(t)[ix, None, None]
            b = x * val([1, 0.78, 1.22, 1, 1, 1, 1, 0.48]) + perp * (
                val([0, 0, 0, 0.23, -0.23, 0, 0, 0])
                + ramp * val([0, 0, 0, 0, 0, 0.34, -0.34, 0])
            )
            b = b.clamp(-1, 1)
        else:
            from experiments.cpa_return.cache import predict

            bank = alternatives(x.cpu().numpy())
            p = predict(self, z.cpu().numpy(), bank)
            k = a.new_tensor(bank)
            s = net(z, im, k, a.new_tensor(p))[0]
            threshold = (
                json.loads((T / "select.json").read_text())["native"]["decision"][arm][
                    "margin"
                ]
                if mode == "margin"
                else 0
            )
            ix = s.argmax(-1) * ((s.max(-1).values - s[:, 0]) > threshold)
            b = k[torch.arange(n), ix]
        out = torch.where(
            (ix == 0)[:, None, None],
            a,
            ((b - a.new_tensor(mean)) / a.new_tensor(std)).reshape_as(a),
        )
        torch.cuda.synchronize()
        log = dict(
            n=n, ix=ix.tolist(), elapsed=time.perf_counter() - start, mode=mode, arm=arm
        )
        with open(os.environ["RETURN_LOG"], "a") as f:
            f.write(json.dumps(log) + "\n")
        return out
