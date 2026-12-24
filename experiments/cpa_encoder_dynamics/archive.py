"""Retain inference weights independently of the RAM-backed optimizer snapshots."""

from pathlib import Path
import torch, json, hashlib, time

O = Path("docs/mh_peira/conditional/encoder_dynamics")
D = Path("runs/encoder_dynamics")
keys = [
    str(s) + "_" + k
    for s in range(7540, 7544)
    for k in ["000", "001", "010", "011", "110", "111", "H"]
]
keys += [
    "7540_" + a + "_" + j
    for a in "base weak fixed learn direct directlearn replay unproj random distill grid shuffle".split()
    for j in ("on", "off")
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    (D / "models").mkdir(exist_ok=True)
    while keys:
        for name in list(keys):
            f = O / (name + ".json")
            if not f.exists():
                continue
            src = D / "cache" / (name + ".pt")
            assert sha(src) == json.loads(f.read_text())["sha"]
            dest = D / "models" / (name + ".pt")
            if not dest.exists():
                tmp = dest.with_suffix(".tmp")
                torch.save(
                    torch.load(src, map_location="cpu", weights_only=False)["model"],
                    tmp,
                )
                tmp.replace(dest)
            print(name, sha(dest), flush=True)
            keys.remove(name)
        if keys:
            time.sleep(5)


if __name__ == "__main__":
    main()
