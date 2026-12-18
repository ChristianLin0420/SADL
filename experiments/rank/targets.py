import sys
import experiments.use.targets as base
from .screen import E

if __name__ == "__main__":
    base.ROOT = E
    for case in sys.argv[1:]:
        base.run(case, 11200, 16)
