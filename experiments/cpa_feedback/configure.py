"""Translate published configs for stable-worldmodel 0.1.0 without changing weights."""

import json, yaml, sys
from pathlib import Path

p = Path(sys.argv[1]) / "checkpoints"
for path in p.rglob("config.yaml"):
    a = yaml.safe_load(path.read_text())
    path.with_suffix(".json").write_text(json.dumps(a))
src = p / "intact/single_task/seed3072/pusht"
b = json.loads((src / "config.json").read_text())
for k in [
    "core_depth",
    "core_heads",
    "actor_hidden",
    "actor_experts",
    "task_action_dim",
    "downstream",
]:
    b.pop(k)
b.update(
    _target_="jepa.JEPA", encoder_sdpa_layers="all_math", predictor_sdpa_backend="math"
)
for d in p.glob("intact_goal_pusht_*"):
    (d / "config.json").write_text(json.dumps(b))
