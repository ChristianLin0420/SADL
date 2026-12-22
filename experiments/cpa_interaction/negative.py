"""Pusher-only visual negative control. Same feature and readout sizes, repeated xy."""

from . import train, score
import sys


def target(d):
    return train.np.tile((d["rgb"][..., :2] - d["target"][:, None, None, :2]) / 100, 4)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train.response = target
        train.main(int(sys.argv[2]), ["K"])
    else:
        score.KEYS = ["K"]
        score.main(int(sys.argv[2]))
