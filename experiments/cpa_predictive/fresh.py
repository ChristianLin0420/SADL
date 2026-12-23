from .cache import *


def run(s):
    setup(f"fresh_{s}")
    x = np.load(R / "fresh.npz")["x"].reshape(-1, 224, 224, 3)
    for k in ["101", "100", "A", "H"]:
        save(s, k, load(s, k), "fresh", x)


if __name__ == "__main__":
    run(int(sys.argv[1]))
