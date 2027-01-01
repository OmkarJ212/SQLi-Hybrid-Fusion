"""Allow invoking the CLI via `python -m sqli_fusion`."""

from __future__ import annotations

import sys

from sqli_fusion.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
