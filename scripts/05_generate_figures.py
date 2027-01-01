"""Thin wrapper for Step 6: render exploratory Viva figures (Fig. 1 & Fig. 2)."""

from __future__ import annotations

import sys

from sqli_fusion.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["figures", *sys.argv[1:]]))
