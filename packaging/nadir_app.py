"""Entry point of the packaged app: no arguments opens the window, arguments run the CLI
(`Nadir.app/Contents/MacOS/Nadir run photos -o out`), which is also how the app runs jobs."""

import multiprocessing
import os
import sys
from pathlib import Path


def main() -> int:
    multiprocessing.freeze_support()
    # the bundle is read-only: Numba caches its compiled kernels in the user's cache folder
    cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "nadir" / "numba"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache))
    from nadir import cli, gui
    args = [a for a in sys.argv[1:] if not a.startswith("-psn_")]  # macOS Finder adds a process serial number
    if not args:
        import logging
        logging.basicConfig(level=logging.INFO)
        gui.main()
        return 0
    return cli.main(args)


if __name__ == "__main__":
    sys.exit(main())
