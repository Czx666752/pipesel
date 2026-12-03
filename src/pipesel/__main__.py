# -*- coding: utf-8 -*-
"""`python -m pipesel` -> same entry point as the `pipesel` console script."""
import multiprocessing as mp
import sys


def _main():
    from .cli import main
    return main(sys.argv[1:])


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(_main())
