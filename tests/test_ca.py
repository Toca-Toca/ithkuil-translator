"""Validation tests for the New Ithkuil Ca portmanteau and the VR affix.

Every expected value below is taken from an example word in the official
New Ithkuil (Ithkuil IV) grammar, Chapter 3, so these double as a regression
guard for the Ca/VR builder (``ithkuil_translator.ca``).
"""
from __future__ import annotations

import pytest

from ithkuil_translator.ca import build_ca, vr_affix


# (label, (configuration, affiliation, extension, perspective, essence), expected)
CA_CASES = [
    ("default_UPX_CSL_DEL_M_NRM", ("UPX", "CSL", "DEL", "M", "NRM"), "l"),
    ("UPX_CSL_PRX_M_NRM", ("UPX", "CSL", "PRX", "M", "NRM"), "d"),
    ("UPX_CSL_ICP_M_NRM", ("UPX", "CSL", "ICP", "M", "NRM"), "g"),
    ("UPX_CSL_ATV_M_NRM", ("UPX", "CSL", "ATV", "M", "NRM"), "b"),
    ("UPX_CSL_GRA_M_NRM", ("UPX", "CSL", "GRA", "M", "NRM"), "gz"),
    ("UPX_CSL_DPL_M_NRM", ("UPX", "CSL", "DPL", "M", "NRM"), "bz"),
    ("DPX_CSL_DEL_M_NRM", ("DPX", "CSL", "DEL", "M", "NRM"), "s"),
    ("DSS_CSL_DEL_M_NRM", ("DSS", "CSL", "DEL", "M", "NRM"), "c"),
    ("DDS_CSL_DEL_M_NRM", ("DDS", "CSL", "DEL", "M", "NRM"), "\u0163s"),
    ("MSS_CSL_DEL_M_NRM", ("MSS", "CSL", "DEL", "M", "NRM"), "t"),
    ("MFS_CSL_DEL_M_NRM", ("MFS", "CSL", "DEL", "M", "NRM"), "z"),
    ("MDF_CSL_DEL_M_NRM", ("MDF", "CSL", "DEL", "M", "NRM"), "\u00e7"),
    ("MFC_CSL_DEL_M_NRM", ("MFC", "CSL", "DEL", "M", "NRM"), "\u017e"),
    ("MSF_CSL_DEL_M_NRM", ("MSF", "CSL", "DEL", "M", "NRM"), "p"),
    ("MDC_CSL_DEL_M_NRM", ("MDC", "CSL", "DEL", "M", "NRM"), "f"),
    ("UPX_CSL_DEL_G_NRM", ("UPX", "CSL", "DEL", "G", "NRM"), "r"),
    ("UPX_CSL_DEL_N_NRM", ("UPX", "CSL", "DEL", "N", "NRM"), "v"),
    ("UPX_CSL_DEL_A_NRM", ("UPX", "CSL", "DEL", "A", "NRM"), "j"),
    ("MDS_CSL_DEL_M_NRM", ("MDS", "CSL", "DEL", "M", "NRM"), "\u0163"),
    ("MDS_CSL_DEL_G_NRM", ("MDS", "CSL", "DEL", "G", "NRM"), "\u0163r"),
    ("MDS_CSL_DEL_N_NRM", ("MDS", "CSL", "DEL", "N", "NRM"), "\u0163w"),
    ("MDS_CSL_DEL_A_NRM", ("MDS", "CSL", "DEL", "A", "NRM"), "\u0163y"),
    ("UPX_ASO_DEL_M_NRM", ("UPX", "ASO", "DEL", "M", "NRM"), "n\u013c"),
    ("UPX_COA_DEL_M_NRM", ("UPX", "COA", "DEL", "M", "NRM"), "r\u013c"),
    ("UPX_VAR_DEL_M_NRM", ("UPX", "VAR", "DEL", "M", "NRM"), "\u0148"),
    ("UPX_CSL_DEL_M_RPV", ("UPX", "CSL", "DEL", "M", "RPV"), "t\u013c"),
]


@pytest.mark.parametrize(
    "config,affiliation,extension,perspective,essence,expected",
    [(*args, expected) for _, args, expected in CA_CASES],
    ids=[label for label, _, _ in CA_CASES],
)
def test_build_ca(config, affiliation, extension, perspective, essence, expected):
    assert build_ca(config, affiliation, extension, perspective, essence) == expected


# (label, (function, specification, context), expected)
VR_CASES = [
    ("STA_BSC_EXS", ("STA", "BSC", "EXS"), "a"),
    ("DYN_BSC_EXS", ("DYN", "BSC", "EXS"), "u"),
    ("DYN_BSC_FNC", ("DYN", "BSC", "FNC"), "ui"),
    ("STA_OBJ_AMG", ("STA", "OBJ", "AMG"), "e\u00f6"),
    ("DYN_CTE_AMG", ("DYN", "CTE", "AMG"), "\u00f6a"),
]


@pytest.mark.parametrize(
    "function,specification,context,expected",
    [(*args, expected) for _, args, expected in VR_CASES],
    ids=[label for label, _, _ in VR_CASES],
)
def test_vr_affix(function, specification, context, expected):
    assert vr_affix(function, specification, context) == expected


def test_ca_default_is_l():
    """CSL/UPX/DEL/M/NRM must reduce to the lone vowel-consonant "l"."""
    assert build_ca("UPX", "CSL", "DEL", "M", "NRM") == "l"


# Alternate RPS (Representational) forms. Per the official grammar note, an
# -i- RPS form takes its alternate when immediately preceded by -y-, and a
# -u- RPS form takes its alternate when immediately preceded by -w-.
# (label, (function, specification, context, preceding), expected)
RPS_ALT_CASES = [
    ("STA_BSC_RPS_after_y", ("STA", "BSC", "RPS", "y"), "u\u00e4"),
    ("STA_CTE_RPS_after_y", ("STA", "CTE", "RPS", "y"), "u\u00eb"),
    ("STA_CSV_RPS_after_y", ("STA", "CSV", "RPS", "y"), "\u00fc\u00e4"),
    ("STA_OBJ_RPS_after_y", ("STA", "OBJ", "RPS", "y"), "\u00fc\u00eb"),
    ("DYN_BSC_RPS_after_w", ("DYN", "BSC", "RPS", "w"), "i\u00e4"),
    ("DYN_CTE_RPS_after_w", ("DYN", "CTE", "RPS", "w"), "i\u00eb"),
    ("DYN_CSV_RPS_after_w", ("DYN", "CSV", "RPS", "w"), "\u00f6\u00e4"),
    ("DYN_OBJ_RPS_after_w", ("DYN", "OBJ", "RPS", "w"), "\u00f6\u00eb"),
    # the "wrong" glide (or no glide) must leave the primary form untouched
    ("STA_BSC_RPS_after_w", ("STA", "BSC", "RPS", "w"), "ia"),
    ("DYN_BSC_RPS_after_y", ("DYN", "BSC", "RPS", "y"), "ua"),
    ("STA_BSC_RPS_no_glide", ("STA", "BSC", "RPS", None), "ia"),
    ("DYN_OBJ_RPS_no_glide", ("DYN", "OBJ", "RPS", None), "u\u00f6"),
]


@pytest.mark.parametrize(
    "function,specification,context,preceding,expected",
    [(*args, expected) for _, args, expected in RPS_ALT_CASES],
    ids=[label for label, _, _ in RPS_ALT_CASES],
)
def test_vr_affix_rps_alternates(function, specification, context, preceding, expected):
    assert vr_affix(function, specification, context, preceding=preceding) == expected
