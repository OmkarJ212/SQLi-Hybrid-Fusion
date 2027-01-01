"""Lexical schema, static lexicons, OOF k=30 extractor, and TF-IDF baseline."""

from sqli_fusion.features.schema import (
    BLOCK_A_SLICE,
    BLOCK_B_SLICE,
    BLOCK_C_SLICE,
    EXPECTED_FEATURE_DIM,
    FEATURE_NAMES,
    feature_dict_to_vector,
)

__all__ = [
    "BLOCK_A_SLICE",
    "BLOCK_B_SLICE",
    "BLOCK_C_SLICE",
    "EXPECTED_FEATURE_DIM",
    "FEATURE_NAMES",
    "feature_dict_to_vector",
]
