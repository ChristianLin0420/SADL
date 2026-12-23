"""Only rename Hugging Face ViT parameters to the installed API."""

from .common import *
import shutil

src = R / "hf/lewm"
dest = R / "hf/lewm_import"
dest.mkdir(exist_ok=True)
weights = src / "weights.pt"
assert (
    hashlib.sha256(weights.read_bytes()).hexdigest()
    == "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"
)
rules = {
    "encoder.encoder.layer.": "encoder.layers.",
    "attention.attention.query": "attention.q_proj",
    "attention.attention.key": "attention.k_proj",
    "attention.attention.value": "attention.v_proj",
    "attention.output.dense": "attention.o_proj",
    "intermediate.dense": "mlp.fc1",
    "output.dense": "mlp.fc2",
}
sd = torch.load(weights, weights_only=True, map_location="cpu")
converted = {}
for k, v in sd.items():
    if k.startswith("encoder.encoder.layer."):
        for a, b in rules.items():
            k = k.replace(a, b)
    assert k not in converted
    converted[k] = v
shutil.copy(src / "config.json", dest / "config.json")
m = instantiate(json.loads((dest / "config.json").read_text()))
m.load_state_dict(converted, strict=True)
torch.save(converted, dest / "weights_epoch_1.pt")
