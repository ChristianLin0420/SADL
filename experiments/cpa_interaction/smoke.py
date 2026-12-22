from .train import *


def main(s):
    receipt(s, "smoke")
    r = Learner(s)
    r.branch("H")
    r.i = 768
    r.extra = Aux(s, "C")
    r.step("competition")
    r.extra.finish()
    print(r.logs[-1])
    assert r.logs[-1]["feature_grad"] > 0
    print("passed", s, torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
