from . import screen
import sys

if __name__ == "__main__":
    screen.run(*map(int, sys.argv[1:]), rich=True)
