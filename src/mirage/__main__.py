import sys

from mirage.cli import dispatch

if __name__ == "__main__":
    raise SystemExit(dispatch(sys.argv[1:]))
