from .pilot import run
import sys

if __name__ == "__main__":
    run(*map(int, sys.argv[1:]), feedback=True)
