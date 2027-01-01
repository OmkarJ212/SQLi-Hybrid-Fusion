"""Thin wrapper for Step 2: OOF lexical features and Stage-0 difficulty probe."""

from __future__ import annotations

import sys

from sqli_fusion.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["probe", *sys.argv[1:]]))
