"""Static protocol-standard SQL/HTTP/overlap lexicons and C1..C5 AC patterns (Step 2).

Implements ``SQLi_Hybrid_Spec.md`` §2.2 static lexicons and Block B Aho-Corasick
atomic SQL risk signatures with strict XSS exclusion and import-time invariants:

- ``|V_SQL| = 140`` lowercase ANSI/MySQL keywords, functions, and SQL operators.
- ``|V_HTTP| = 85`` lowercase standard RFC HTTP/URI/REST parameter vocabulary.
- ``|V_OVR| = 16`` shared overlap punctuation tokens.
- ``AC_PATTERNS``: ``175`` pairwise-disjoint lowercase delimiter-agnostic atomic
  SQL signatures across ``C1`` (35), ``C2`` (40), ``C3`` (35), ``C4`` (35),
  and ``C5`` (30), with integer weights strictly in ``{1.0, 2.0, 3.0}``.
- Zero intersection with ``FORBIDDEN_XSS_TOKENS`` across all vocabularies and
  Aho-Corasick signatures.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Forbidden XSS / JS tokens guard (zero intersection allowed anywhere)
# ---------------------------------------------------------------------------
FORBIDDEN_XSS_TOKENS: frozenset[str] = frozenset(
    {
        "script",
        "alert",
        "onerror",
        "onload",
        "iframe",
        "svg",
        "javascript",
        "document",
        "cookie",
        "eval",
        "prompt",
        "fetch",
        "confirm",
        "<script",
        "onmouseover",
        "ontoggle",
        "onclick",
        "img",
    }
)

# ---------------------------------------------------------------------------
# Block A static protocol-standard base lexicons
# ---------------------------------------------------------------------------
V_SQL: frozenset[str] = frozenset(
    {
        # SQL operators (15)
        "--",
        "/*!",
        "/*",
        "*/",
        "||",
        "&&",
        "<=",
        ">=",
        "<>",
        "!=",
        "<",
        ">",
        "!",
        "^",
        "|",
        # Core ANSI/MySQL clauses, DML/DDL, logic keywords (57)
        "select",
        "union",
        "from",
        "where",
        "having",
        "order",
        "group",
        "by",
        "and",
        "or",
        "not",
        "xor",
        "in",
        "is",
        "null",
        "like",
        "rlike",
        "regexp",
        "between",
        "case",
        "when",
        "then",
        "else",
        "end",
        "as",
        "distinct",
        "all",
        "any",
        "exists",
        "true",
        "false",
        "insert",
        "into",
        "values",
        "update",
        "set",
        "delete",
        "drop",
        "alter",
        "create",
        "table",
        "tables",
        "database",
        "databases",
        "schema",
        "schemas",
        "truncate",
        "replace",
        "join",
        "inner",
        "left",
        "right",
        "outer",
        "on",
        "asc",
        "desc",
        "with",
        # Procedural, sqlmap MySQL/DBMS functions & metadata tokens (68)
        "dual",
        "declare",
        "exec",
        "execute",
        "waitfor",
        "delay",
        "prepare",
        "call",
        "grant",
        "revoke",
        "show",
        "describe",
        "explain",
        "outfile",
        "dumpfile",
        "load_file",
        "sleep",
        "benchmark",
        "get_lock",
        "gtid_subset",
        "gtid_subtract",
        "extractvalue",
        "updatexml",
        "pg_sleep",
        "information_schema",
        "table_name",
        "column_name",
        "table_schema",
        "schema_name",
        "columns",
        "schemata",
        "group_concat",
        "concat",
        "concat_ws",
        "char",
        "nchar",
        "chr",
        "unhex",
        "hex",
        "ascii",
        "ord",
        "mid",
        "substr",
        "substring",
        "length",
        "char_length",
        "instr",
        "locate",
        "if",
        "ifnull",
        "isnull",
        "coalesce",
        "nullif",
        "elt",
        "make_set",
        "cast",
        "convert",
        "floor",
        "rand",
        "exp",
        "greatest",
        "least",
        "version",
        "count",
        "user",
        "current_user",
        "md5",
        "strcmp",
    }
)

V_HTTP: frozenset[str] = frozenset(
    {
        # URI/HTTP delimiters (5)
        "://",
        "?",
        "&",
        "~",
        "@",
        # Standard RFC HTTP/URI/REST parameter vocabulary (80)
        "http",
        "https",
        "www",
        "html",
        "php",
        "json",
        "xml",
        "utf",
        "gzip",
        "page",
        "limit",
        "sort",
        "offset",
        "filter",
        "search",
        "query",
        "lang",
        "token",
        "redirect",
        "callback",
        "utm",
        "api",
        "com",
        "org",
        "net",
        "edu",
        "gov",
        "htm",
        "css",
        "jsp",
        "asp",
        "cgi",
        "txt",
        "csv",
        "pdf",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "webp",
        "zip",
        "ftp",
        "uri",
        "url",
        "mime",
        "charset",
        "deflate",
        "base64",
        "multipart",
        "get",
        "post",
        "put",
        "patch",
        "head",
        "options",
        "host",
        "accept",
        "referer",
        "origin",
        "agent",
        "cache",
        "etag",
        "auth",
        "bearer",
        "oauth",
        "jwt",
        "session",
        "login",
        "logout",
        "scope",
        "state",
        "nonce",
        "id",
        "uid",
        "q",
        "ref",
        "next",
        "prev",
        "locale",
        "category",
    }
)

V_OVR: frozenset[str] = frozenset(
    {"=", "_", "-", ".", "/", "(", ")", ",", "+", "%", ":", ";", "'", '"', "*", "#"}
)

# ---------------------------------------------------------------------------
# Block B: 175 pairwise-disjoint lowercase delimiter-agnostic atomic SQL patterns
# ---------------------------------------------------------------------------
AC_CATEGORIES: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5")
AC_EXPECTED_COUNTS: dict[str, int] = {"C1": 35, "C2": 40, "C3": 35, "C4": 35, "C5": 30}
AC_ALLOWED_WEIGHTS: frozenset[float] = frozenset({1.0, 2.0, 3.0})
AC_ALPHA_BOUNDARY_MAX_LEN: int = 6

AC_PATTERNS: dict[str, dict[str, float]] = {
    # C1 (35): Union, Stacked Queries & DML/DDL (atomic, zero literal spaces)
    "C1": {
        "union": 2.0,
        "select": 1.0,
        "outfile": 3.0,
        "dumpfile": 3.0,
        "load_file(": 3.0,
        ";drop": 3.0,
        ";select": 3.0,
        "insert": 1.0,
        "delete": 1.0,
        "truncate": 2.0,
        "update": 1.0,
        "drop": 2.0,
        "alter": 2.0,
        "create": 1.0,
        "replace": 1.0,
        "into": 1.0,
        "values(": 2.0,
        ";insert": 3.0,
        ";update": 3.0,
        ";delete": 3.0,
        ";exec": 3.0,
        ";declare": 3.0,
        ";shutdown": 3.0,
        ";alter": 3.0,
        ";create": 3.0,
        ";truncate": 3.0,
        "exec(": 2.0,
        "execute": 2.0,
        "declare": 2.0,
        "prepare": 2.0,
        "deallocate": 2.0,
        "grant": 2.0,
        "revoke": 2.0,
        "xp_cmdshell": 3.0,
        "sp_executesql": 3.0,
    },
    # C2 (40): Boolean / Logic & Clause Primitives
    "C2": {
        "1=1": 3.0,
        "1=0": 2.0,
        "true": 1.0,
        "having": 2.0,
        "rlike": 3.0,
        "regexp": 2.0,
        "between": 1.0,
        "greatest(": 2.0,
        "xor": 2.0,
        "isnull(": 2.0,
        "coalesce(": 2.0,
        "like": 1.0,
        "ifnull(": 2.0,
        "nchar": 2.0,
        "mid(": 2.0,
        "ord(": 2.0,
        "where": 1.0,
        "from": 1.0,
        "order": 1.0,
        "group": 1.0,
        "limit": 1.0,
        "offset": 1.0,
        "and": 1.0,
        "or": 1.0,
        "not": 1.0,
        "false": 1.0,
        "case": 1.0,
        "when": 1.0,
        "then": 1.0,
        "else": 1.0,
        "exists(": 2.0,
        "least(": 2.0,
        "nullif(": 2.0,
        "strcmp(": 2.0,
        "ascii(": 2.0,
        "substr(": 2.0,
        "substring(": 2.0,
        "instr(": 2.0,
        "locate(": 2.0,
        "if(": 2.0,
    },
    # C3 (35): Time-Based & Error-Based Blind Primitives
    "C3": {
        "sleep(": 3.0,
        "get_lock(": 3.0,
        "benchmark(": 3.0,
        "extractvalue(": 3.0,
        "updatexml(": 3.0,
        "gtid_subset(": 3.0,
        "waitfor": 3.0,
        "pg_sleep(": 3.0,
        "floor(rand(": 3.0,
        "elt(": 2.0,
        "make_set(": 2.0,
        "exp(~": 3.0,
        "delay": 2.0,
        "dbms_pipe": 3.0,
        "receive_message(": 3.0,
        "dbms_lock": 3.0,
        "utl_inaddr": 3.0,
        "utl_http": 3.0,
        "ctxsys": 3.0,
        "xmltype(": 3.0,
        "gtid_subtract(": 3.0,
        "json_keys(": 3.0,
        "polygon(": 3.0,
        "multipoint(": 3.0,
        "linestring(": 3.0,
        "geometrycollection(": 3.0,
        "st_latfromgeohash(": 3.0,
        "st_longfromgeohash(": 3.0,
        "st_pointfromgeohash(": 3.0,
        "randomblob(": 3.0,
        "generate_series(": 2.0,
        "export_set(": 2.0,
        "cast(": 2.0,
        "convert(": 2.0,
        "rand(0)": 3.0,
    },
    # C4 (35): Schema Exfiltration & System Functions
    "C4": {
        "information_schema": 3.0,
        "@@version": 3.0,
        "group_concat(": 3.0,
        "database()": 3.0,
        "version()": 2.0,
        "table_name": 2.0,
        "column_name": 2.0,
        "table_schema": 2.0,
        "unhex(": 2.0,
        "char(": 2.0,
        "concat(": 2.0,
        "concat_ws(": 2.0,
        "schema_name": 2.0,
        "schemata": 3.0,
        "sysobjects": 3.0,
        "syscolumns": 3.0,
        "sysusers": 3.0,
        "pg_catalog": 3.0,
        "pg_tables": 3.0,
        "pg_user": 3.0,
        "sqlite_master": 3.0,
        "sqlite_version(": 3.0,
        "mysql.user": 3.0,
        "all_tables": 3.0,
        "all_tab_columns": 3.0,
        "user_tables": 2.0,
        "v$version": 3.0,
        "@@datadir": 3.0,
        "@@hostname": 3.0,
        "@@basedir": 3.0,
        "current_user": 2.0,
        "system_user": 2.0,
        "session_user": 2.0,
        "user()": 2.0,
        "hex(": 2.0,
    },
    # C5 (30): Intact Comment, Terminator & Quote-Break Cues
    "C5": {
        "/*!": 3.0,
        "/**/": 2.0,
        "/*": 2.0,
        "*/": 2.0,
        "--": 2.0,
        "#": 1.0,
        "';": 3.0,
        "')": 2.0,
        '")': 2.0,
        "'%": 2.0,
        "0x": 1.0,
        '";': 3.0,
        "');": 3.0,
        '");': 3.0,
        "';--": 3.0,
        '";--': 3.0,
        "'--": 3.0,
        '"--': 3.0,
        "'#": 2.0,
        '"#': 2.0,
        "'/*": 3.0,
        '"/*': 3.0,
        "')--": 3.0,
        '")--': 3.0,
        "')#": 2.0,
        "/*!50000": 3.0,
        "--+": 3.0,
        "'))": 2.0,
        '"))': 2.0,
        "\\'": 2.0,
    },
}


# ---------------------------------------------------------------------------
# Import-time structural & anti-XSS invariant verification
# ---------------------------------------------------------------------------
def _validate_lexicon_invariants() -> None:
    assert len(V_SQL) == 140, f"Expected |V_SQL| == 140, got {len(V_SQL)}"
    assert len(V_HTTP) == 85, f"Expected |V_HTTP| == 85, got {len(V_HTTP)}"
    assert len(V_OVR) == 16, f"Expected |V_OVR| == 16, got {len(V_OVR)}"

    assert all(tok == tok.lower() and tok != "" for tok in V_SQL), "V_SQL must be lowercase"
    assert all(tok == tok.lower() and tok != "" for tok in V_HTTP), "V_HTTP must be lowercase"
    assert all(tok == tok.lower() and tok != "" for tok in V_OVR), "V_OVR must be lowercase"

    assert V_SQL.isdisjoint(V_HTTP), f"V_SQL & V_HTTP overlap: {V_SQL & V_HTTP}"
    assert V_SQL.isdisjoint(V_OVR), f"V_SQL & V_OVR overlap: {V_SQL & V_OVR}"
    assert V_HTTP.isdisjoint(V_OVR), f"V_HTTP & V_OVR overlap: {V_HTTP & V_OVR}"

    assert V_SQL.isdisjoint(FORBIDDEN_XSS_TOKENS), (
        f"Forbidden XSS tokens in V_SQL: {V_SQL & FORBIDDEN_XSS_TOKENS}"
    )
    assert V_HTTP.isdisjoint(FORBIDDEN_XSS_TOKENS), (
        f"Forbidden XSS tokens in V_HTTP: {V_HTTP & FORBIDDEN_XSS_TOKENS}"
    )
    assert V_OVR.isdisjoint(FORBIDDEN_XSS_TOKENS), (
        f"Forbidden XSS tokens in V_OVR: {V_OVR & FORBIDDEN_XSS_TOKENS}"
    )

    assert tuple(AC_PATTERNS.keys()) == AC_CATEGORIES, (
        f"Expected AC categories {AC_CATEGORIES}, got {tuple(AC_PATTERNS.keys())}"
    )

    seen: set[str] = set()
    for cat in AC_CATEGORIES:
        cat_map = AC_PATTERNS[cat]
        expected_n = AC_EXPECTED_COUNTS[cat]
        assert len(cat_map) == expected_n, (
            f"Expected |AC_PATTERNS[{cat!r}]| == {expected_n}, got {len(cat_map)}"
        )
        for pat, weight in cat_map.items():
            assert isinstance(pat, str) and pat != "" and pat == pat.lower(), (
                f"AC pattern must be non-empty lowercase string: {pat!r}"
            )
            assert " " not in pat, f"AC pattern must be delimiter-agnostic (no spaces): {pat!r}"
            assert weight in AC_ALLOWED_WEIGHTS, (
                f"AC pattern {pat!r} has invalid weight {weight!r} (allowed: {AC_ALLOWED_WEIGHTS})"
            )
            assert pat not in FORBIDDEN_XSS_TOKENS, f"Forbidden XSS token in AC_PATTERNS: {pat!r}"
            assert pat not in seen, f"Duplicate AC pattern across categories: {pat!r}"
            seen.add(pat)

    assert len(seen) == 175, f"Expected 175 total disjoint AC patterns, got {len(seen)}"


_validate_lexicon_invariants()


# ---------------------------------------------------------------------------
# Aho-Corasick automaton (pyahocorasick primary, O(|x| + z) pure-Python fallback)
# ---------------------------------------------------------------------------
try:
    import ahocorasick as _ahocorasick

    AC_BACKEND: str = "pyahocorasick"
except ImportError:  # pragma: no cover - fallback only when C extension unavailable
    _ahocorasick = None
    AC_BACKEND = "pure_python_ac"


class _PurePythonAhoCorasick:
    """Minimal O(|x| + z) Aho-Corasick fallback matching pyahocorasick.Automaton.iter()."""

    def __init__(self) -> None:
        self._goto: list[dict[str, int]] = [{}]
        self._fail: list[int] = [0]
        self._out: list[list[Any]] = [[]]

    def add_word(self, word: str, value: Any) -> None:
        state = 0
        for ch in word:
            nxt = self._goto[state].get(ch)
            if nxt is None:
                nxt = len(self._goto)
                self._goto[state][ch] = nxt
                self._goto.append({})
                self._fail.append(0)
                self._out.append([])
            state = nxt
        self._out[state].append(value)

    def make_automaton(self) -> None:
        queue: deque[int] = deque()
        for ch, nxt in self._goto[0].items():
            self._fail[nxt] = 0
            queue.append(nxt)
        while queue:
            state = queue.popleft()
            for ch, nxt in self._goto[state].items():
                queue.append(nxt)
                f = self._fail[state]
                while f != 0 and ch not in self._goto[f]:
                    f = self._fail[f]
                self._fail[nxt] = self._goto[f].get(ch, 0)
                if self._out[self._fail[nxt]]:
                    self._out[nxt].extend(self._out[self._fail[nxt]])

    def iter(self, text: str):
        state = 0
        for idx, ch in enumerate(text):
            while state != 0 and ch not in self._goto[state]:
                state = self._fail[state]
            state = self._goto[state].get(ch, 0)
            for val in self._out[state]:
                yield idx, val


def build_aho_corasick_automaton() -> Any:
    """Compile deterministic Aho-Corasick automaton over C1..C5 (zero XSS signatures).

    Each stored payload is a 4-tuple ``(cat, pattern, weight, needs_alpha_boundary)``
    where ``needs_alpha_boundary = pattern.isalpha() and len(pattern) <= 6``.
    """
    if _ahocorasick is not None:
        automaton: Any = _ahocorasick.Automaton()
    else:
        automaton = _PurePythonAhoCorasick()

    for cat in AC_CATEGORIES:
        for pattern, weight in AC_PATTERNS[cat].items():
            needs_alpha_boundary = pattern.isalpha() and len(pattern) <= AC_ALPHA_BOUNDARY_MAX_LEN
            automaton.add_word(pattern, (cat, pattern, float(weight), needs_alpha_boundary))

    automaton.make_automaton()
    logger.info(
        "Built Aho-Corasick automaton with backend=%s (%d patterns across %d categories)",
        AC_BACKEND,
        sum(len(AC_PATTERNS[c]) for c in AC_CATEGORIES),
        len(AC_CATEGORIES),
    )
    return automaton


def scan_ac_patterns(x_norm: str, automaton: Any) -> dict[str, list[tuple[str, float]]]:
    """Scan ``x_norm`` in a single O(|x_norm| + z) pass, returning hits per category C1..C5.

    Preserves match multiplicity so callers can compute both ``A_sum_c`` (weighted sum
    over all matches) and ``A_cov_c`` (unique matched pattern count divided by ``|C_c|``).
    Enforces an alphabetic-only boundary check whenever ``needs_alpha_boundary`` is True,
    rejecting embedded English substrings like ``"reunion"`` / ``"selection"`` while
    retaining SQL tamper sequences such as ``"/*!0union"`` and ``"1'/**/select"``.
    """
    hits: dict[str, list[tuple[str, float]]] = {cat: [] for cat in AC_CATEGORIES}
    if not x_norm:
        return hits

    text_len = len(x_norm)
    for end_idx, (cat, pattern, weight, needs_alpha_boundary) in automaton.iter(x_norm):
        if needs_alpha_boundary:
            start = end_idx - len(pattern) + 1
            end = end_idx + 1
            if (start > 0 and x_norm[start - 1].isalpha()) or (
                end < text_len and x_norm[end].isalpha()
            ):
                continue
        hits[cat].append((pattern, weight))
    return hits


__all__ = [
    "AC_ALLOWED_WEIGHTS",
    "AC_ALPHA_BOUNDARY_MAX_LEN",
    "AC_BACKEND",
    "AC_CATEGORIES",
    "AC_EXPECTED_COUNTS",
    "AC_PATTERNS",
    "FORBIDDEN_XSS_TOKENS",
    "V_HTTP",
    "V_OVR",
    "V_SQL",
    "build_aho_corasick_automaton",
    "scan_ac_patterns",
]
