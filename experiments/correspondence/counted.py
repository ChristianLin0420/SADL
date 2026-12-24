"""Count reporting amendment. Validate bfloat16 telemetry against the exact replay."""

import sys
import torch
from . import run


def check(rows, pairs):
    sizes = [len(i) for i, j in pairs]
    rounded = torch.tensor(sizes, dtype=torch.bfloat16).float().tolist()
    for row, exact, value in zip(rows, sizes, rounded, strict=True):
        assert row.get("reported_pairs", row["pairs_h1"]) == value
        row.update(reported_pairs=value, pairs_h1=exact)


class Counted(run.Training):
    def step(self, rgb):
        r = super().step(rgb)
        if self.i == self.total:
            check(self.logs, self.matched)
        return r


if __name__ == "__main__":
    original = run.bind

    def bind(t, mode, data):
        t.matched = data
        return original(t, mode, data)

    run.Training = Counted
    run.bind = bind
    run.main(int(sys.argv[1]))
