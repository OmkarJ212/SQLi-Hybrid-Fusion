"""Static protocol-standard SQL/HTTP/overlap lexicons and C1..C5 AC patterns (Step 2)."""

from __future__ import annotations

from typing import Any

# Placeholder sets — populated cleanly in Step 2 with exact counts:
#   |V_SQL| = 140, |V_HTTP| = 85, |V_OVR| = 16, |C1..C5| = 35+40+35+35+30 = 175
V_SQL: frozenset[str] = frozenset()
V_HTTP: frozenset[str] = frozenset()
V_OVR: frozenset[str] = frozenset(
    {"=", "_", "-", ".", "/", "(", ")", ",", "+", "%", ":", ";", "'", '"', "*", "#"}
)
AC_PATTERNS: dict[str, dict[str, float]] = {"C1": {}, "C2": {}, "C3": {}, "C4": {}, "C5": {}}


def build_aho_corasick_automaton() -> Any:
    """Compile deterministic pyahocorasick automaton over C1..C5 (zero XSS signatures)."""
    raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §2.2 Block B.")


__all__ = ["AC_PATTERNS", "V_HTTP", "V_OVR", "V_SQL", "build_aho_corasick_automaton"]
