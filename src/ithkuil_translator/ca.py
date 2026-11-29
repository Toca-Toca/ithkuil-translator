"""Official New Ithkuil (Ithkuil IV) Slot VI Ca affix-complex + Slot IV VR affix.

Source: A Grammar of New Ithkuil, Chapter 3 (Sections 3.1-3.9).

The Ca complex is an agglutinative mass of four consonantal affixes:

    CA =  AFFILIATION + CONFIGURATION + EXTENSION + (PERSPECTIVE+ESSENCE)

All but the Perspective/Essence part have a zero (null) default. When the whole
complex is default (CSL/UPX/DEL/M/NRM) it is shown by the lone affix -l-.

Slot IV VR is a portmanteau of Function x Specification x Context (32 forms).
"""
from __future__ import annotations

import re


def _v(x) -> str:
    return x.value if hasattr(x, "value") else str(x)


# ---- Affiliation (first position) ----
AFF_CA: dict[str, str] = {"CSL": "", "ASO": "l", "COA": "r", "VAR": "ř"}
AFF_STANDALONE: dict[str, str] = {"l": "nļ", "r": "rļ", "ř": "ň"}

# ---- Configuration (second position): 20 official values ----
CONFIG_CA: dict[str, str] = {
    "UPX": "", "DPX": "s",
    "MSS": "t", "DSS": "c",
    "MSC": "k", "DSC": "ks",
    "MSF": "p", "DSF": "ps",
    "MDS": "ţ", "DDS": "ţs",
    "MDC": "f", "DDC": "fs",
    "MDF": "ç", "DDF": "š",
    "MFS": "z", "DFS": "č",
    "MFC": "ž", "DFC": "kš",
    "MFF": "ẓ", "DFF": "pš",
}

# ---- Extension (third position). Alt form used when Configuration = UPX ----
EXT_CA: dict[str, str] = {"DEL": "", "PRX": "t", "ICP": "k", "ATV": "p", "GRA": "g", "DPL": "b"}
EXT_CA_UPX: dict[str, str] = {"DEL": "", "PRX": "d", "ICP": "g", "ATV": "b", "GRA": "gz", "DPL": "bz"}

# ---- Perspective + Essence (fourth position) ----
PERSP_NRM: dict[str, str] = {"M": "", "G": "r", "N": "w", "A": "y"}
PERSP_RPV: dict[str, str] = {"M": "l", "G": "ř", "N": "m", "A": "n"}
PERSP_STANDALONE: dict[str, str] = {"l": "tļ", "w": "v", "y": "j"}

# ---- Allomorphic substitutions (19) for illegal/awkward Ca combinations ----
_SIMPLE_SUBS: list[tuple[str, str]] = [
    ("ngn", "ňn"), ("fbm", "vw"), ("ţbn", "ḑy"),
    ("pp", "mp"), ("pb", "mb"), ("rr", "ns"),
    ("tt", "nt"), ("kg", "ng"), ("rř", "nš"),
    ("kk", "nk"), ("çy", "nd"), ("řr", "ňs"),
    ("ll", "pļ"), ("řř", "ňš"),
]
_C_SUBS: list[tuple[str, str, str]] = [
    ("gm", "x", ""), ("bm", "v", ""), ("gn", "ň", ""),
    ("bn", "ḑ", ""), ("çx", "xw", ""),
]


def _apply_subs(ca: str) -> str:
    for old, new in _SIMPLE_SUBS:
        ca = ca.replace(old, new)
    for old, new, _ in _C_SUBS:
        ca = re.sub(r"(.)" + old, r"\1" + new, ca)
    return ca


def _perspective(prev: str, perspective: str, essence: str) -> str:
    if essence == "NRM":
        return PERSP_NRM[perspective]
    base = PERSP_RPV[perspective]
    # Nomic/Abstract Representative switch to -h-/-ḑ- after a consonant + t/k/p
    if perspective == "N" and prev.endswith(("t", "k", "p")):
        return "h"
    if perspective == "A" and prev.endswith(("t", "k", "p")):
        return "ḑ"
    return base


def build_ca(configuration, affiliation="CSL", extension="DEL", perspective="M", essence="NRM") -> str:
    """Return the official Slot VI Ca form for the given five categories."""
    cfg, aff, ext, persp, ess = (
        _v(configuration), _v(affiliation), _v(extension), _v(perspective), _v(essence)
    )
    aff_c = AFF_CA[aff]
    cfg_c = CONFIG_CA[cfg]
    ext_c = (EXT_CA_UPX if cfg == "UPX" else EXT_CA)[ext]
    prev = aff_c + cfg_c + ext_c
    persp_c = _perspective(prev, persp, ess)

    parts = [aff_c, cfg_c, ext_c, persp_c]
    idx = [i for i, p in enumerate(parts) if p]
    if not idx:
        ca = "l"  # full default CSL/UPX/DEL/M/NRM
    elif len(idx) == 1:
        i = idx[0]
        val = parts[i]
        if i == 0:
            ca = AFF_STANDALONE.get(val, val)
        elif i == 3:
            ca = PERSP_STANDALONE.get(val, val)
        else:
            ca = val
    else:
        ca = aff_c + cfg_c + ext_c + persp_c
    return _apply_subs(ca)


# ---- Slot IV VR: Function x Specification x Context ----
VR_AFFIX: dict[tuple[str, str, str], str] = {
    ("STA", "BSC", "EXS"): "a", ("STA", "BSC", "FNC"): "ai", ("STA", "BSC", "RPS"): "ia", ("STA", "BSC", "AMG"): "ao",
    ("STA", "CTE", "EXS"): "ä", ("STA", "CTE", "FNC"): "au", ("STA", "CTE", "RPS"): "ie", ("STA", "CTE", "AMG"): "aö",
    ("STA", "CSV", "EXS"): "e", ("STA", "CSV", "FNC"): "ei", ("STA", "CSV", "RPS"): "io", ("STA", "CSV", "AMG"): "eo",
    ("STA", "OBJ", "EXS"): "i", ("STA", "OBJ", "FNC"): "eu", ("STA", "OBJ", "RPS"): "iö", ("STA", "OBJ", "AMG"): "eö",
    ("DYN", "BSC", "EXS"): "u", ("DYN", "BSC", "FNC"): "ui", ("DYN", "BSC", "RPS"): "ua", ("DYN", "BSC", "AMG"): "oa",
    ("DYN", "CTE", "EXS"): "ü", ("DYN", "CTE", "FNC"): "iu", ("DYN", "CTE", "RPS"): "ue", ("DYN", "CTE", "AMG"): "öa",
    ("DYN", "CSV", "EXS"): "o", ("DYN", "CSV", "FNC"): "oi", ("DYN", "CSV", "RPS"): "uo", ("DYN", "CSV", "AMG"): "oe",
    ("DYN", "OBJ", "EXS"): "ö", ("DYN", "OBJ", "FNC"): "ou", ("DYN", "OBJ", "RPS"): "uö", ("DYN", "OBJ", "AMG"): "öe",
}


# Alternate RPS (Representational) forms, used per the official grammar note:
#   "For the four RPS forms beginning with -i-, the alternate forms shown are
#    used when immediately preceded by -y-; for the four RPS forms beginning
#    with -u-, the alternate forms shown are used when immediately preceded
#    by -w-".
RPS_ALT: dict[tuple[str, str, str], str] = {
    # STA family (primary RPS form begins with i-) -> alternate when preceded by -y-
    ("STA", "BSC", "RPS"): "u\u00e4",
    ("STA", "CTE", "RPS"): "u\u00eb",
    ("STA", "CSV", "RPS"): "\u00fc\u00e4",
    ("STA", "OBJ", "RPS"): "\u00fc\u00eb",
    # DYN family (primary RPS form begins with u-) -> alternate when preceded by -w-
    ("DYN", "BSC", "RPS"): "i\u00e4",
    ("DYN", "CTE", "RPS"): "i\u00eb",
    ("DYN", "CSV", "RPS"): "\u00f6\u00e4",
    ("DYN", "OBJ", "RPS"): "\u00f6\u00eb",
}


def vr_affix(function, specification="BSC", context="EXS", preceding=None) -> str:
    """Return the official Slot IV VR affix for Function x Specification x Context.

    ``preceding`` is the sound immediately before the VR slot (i.e. the final
    phoneme of the root Cr). It only matters for the RPS context: an -i- form
    takes its alternate when preceded by ``y``, an -u- form when preceded by
    ``w``. When ``preceding`` is None (or anything else) the primary form is
    returned, preserving the previous behaviour.
    """
    f, s, c = _v(function), _v(specification), _v(context)
    if c == "RPS" and preceding in ("y", "w"):
        if f == "STA" and preceding == "y":
            return RPS_ALT[(f, s, c)]
        if f == "DYN" and preceding == "w":
            return RPS_ALT[(f, s, c)]
    return VR_AFFIX[(f, s, c)]
