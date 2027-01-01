"""Thin wrapper for Step 3–4: resumable Transformer and hybrid training."""

from __future__ import annotations

import sys

from sqli_fusion.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
