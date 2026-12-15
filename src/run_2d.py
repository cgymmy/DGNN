"""Compatibility launcher; prefer ``python3 -m src.run --equation poisson2d``."""

import sys

from .run import main


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if "--equation" not in arguments:
        arguments = ["--equation", "poisson2d", *arguments]
    raise SystemExit(main(arguments))
