"""Thin wrapper for Step 5: calibration, cluster bootstrap, and result tables."""

from __future__ import annotations

import sys

from sqli_fusion.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
