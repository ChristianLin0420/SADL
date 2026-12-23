"""Secondary development panel. Reuse only the public protocol implementation."""

from pathlib import Path
import json, sys, hashlib, numpy as np, os, subprocess
from .cache import T

ROOT = Path.cwd().parent / "repo_sadl"
MODEL = ROOT / "src" / "model"
sys.path.insert(0, str(ROOT / "eval"))
import planners


def split():
    d = np.load(T / "split.npz")
    length = np.load(T / "meta.npz")["ep_len"].reshape(-1).astype("int64")
    official = json.loads((T / "out/rel3072_seed0/evaluation.txt.json").read_text())[
        "eval_episodes"
    ]
    rest = np.setdiff1d(d["val"], official)
    dev = np.random.default_rng(9521).choice(rest, 100, replace=False)
    val = np.setdiff1d(np.r_[d["probe"], d["val"]], dev)
    data = {
        "version": 1,
        "dataset_name": "pusht_expert_train",
        "seed": 9521,
        "num_episodes": len(length),
        "episode_lengths_sha256": hashlib.sha256(length.tobytes()).hexdigest(),
        "splits": dict(train=d["train"].tolist(), val=val.tolist(), test=dev.tolist()),
    }
    p = T / "secondary.json"
    if p.exists():
        assert json.loads(p.read_text()) == data
    else:
        p.write_text(json.dumps(data))
    return p


def evaluate(name, mode, n=100):
    n = int(n)
    manifest = split()
    dir = T / "models" / name
    if name == "smoke":
        dir = T.parent / "hf/checkpoints/intact/single_task/seed3072/pusht"
    tag = "secondary_" + name + "_" + mode
    dest = T / "out" / f"{tag}.json"
    work = T / "out" / f"{tag}_seed0"
    cache = work / "cache"
    policy = cache / "checkpoints" / "model"
    policy.parent.mkdir(parents=True, exist_ok=True)
    if not policy.exists():
        policy.symlink_to(dir)
    link = cache / "datasets"
    link.mkdir(exist_ok=True)
    source = Path("/root/shared_wm_data/hf/datasets/pusht_expert_train.h5")
    if not (link / source.name).exists():
        (link / source.name).symlink_to(source)
    spec = dict(
        history=dict(n_blocks=1, block_size=5) if mode == "direct" else None,
        no_history_placeholder="nan",
        action_scaler=None,
        source_roots=[str(MODEL)],
    )
    (work / "spec.json").write_text(json.dumps(spec))
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("INVERSE_", "INTACT_"))
    }
    env.update(
        MUJOCO_EGL_DEVICE_ID=env["CUDA_VISIBLE_DEVICES"],
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        STABLEWM_HOME=str(cache),
        EVAL_SPEC=str(work / "spec.json"),
        PYTHONPATH=str(MODEL),
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    if mode == "direct":
        env.update(
            INVERSE_QUERY_CONDITION_SOURCE="goal", INVERSE_DIRECT_TARGET_MODE="query"
        )
    cmd = [
        sys.executable,
        str(ROOT / "eval/protocol.py"),
        f"--config-path={MODEL}/config/eval",
        "--config-name=pusht",
        "policy=model/weights_epoch_1.pt",
        *planners.hydra_overrides(mode),
        "plan_config.receding_horizon=5",
        f"eval.num_eval={n}",
        "seed=0",
        f"cache_dir={cache}",
        f"output.filename={work}/evaluation.txt",
        "++eval.save_video=false",
        f"hydra.run.dir={work}/hydra",
        f"++eval.episode_manifest={manifest}",
        "++eval.episode_split=test",
    ]
    with (work / "evaluation.log").open("w") as fp:
        subprocess.run(
            cmd, cwd=MODEL, env=env, stdout=fp, stderr=subprocess.STDOUT, check=True
        )
    side = json.loads((work / "evaluation.txt.json").read_text())
    assert len(side["episodes"]) == n and set(side["eval_episodes"]) <= set(
        json.loads(manifest.read_text())["splits"]["test"]
    )
    assert side["actor_warmstart_effective"] == (mode == "direct")
    dest.write_text(
        json.dumps(
            dict(
                planner=mode,
                success_rate=100 * sum(r["success"] for r in side["episodes"]) / n,
            )
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        split()
    else:
        evaluate(*sys.argv[1:])
