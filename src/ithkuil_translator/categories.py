"""Semantic category -> official New Ithkuil (Ithkuil IV) affix resolver.

This plugs the *coverage gaps* of the high-level schema: categories whose
values are not (yet) encoded in a dedicated morphological slot can still be
expressed through their OFFICIAL affix forms (data/affixes.json), exactly as
the official grammar allows several categories to be carried either in a slot
or via an affix.

Entries are written in `Formative.extra_affixes` either as a raw code
(e.g. "FRQ:D4") or semantically:

    "sanction:ALG", "phase:FRE", "valence:CRO", "aspect:RSM",
    "mood:COU", "illocution:DIR", "level:MAX", "effect:D4",
    "context:FNC", "modality:DSD:3"
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_AFFIX_PATH = Path(__file__).parent / "data" / "affixes.json"


@lru_cache(maxsize=1)
def _affixes() -> list[dict]:
    return json.loads(_AFFIX_PATH.read_text(encoding="utf-8"))


# category name -> candidate official affix abbreviations (search order)
CATEGORY_ABBR: dict[str, list[str]] = {
    "sanction": ["SNC"],
    "phase": ["PHS"],
    "valence": ["VAL"],
    "level": ["LVL"],
    "effect": ["EFE"],
    "aspect": ["AP1", "AP2", "AP3", "AP4"],
    "mood": ["MCS"],
    "illocution": ["IVL"],
    "modality": ["ATI", "DSD", "OBG", "CPC"],
    "context": ["NCD", "NCE"],
}


def _by_abbr(abbr: str) -> dict | None:
    for a in _affixes():
        if a.get("abbr") == abbr:
            return a
    return None


@lru_cache(maxsize=64)
def _cs(abbr: str) -> str | None:
    a = _by_abbr(abbr)
    return a.get("cs") if a else None


@lru_cache(maxsize=64)
def _value_index(abbr: str) -> dict[str, int]:
    """Map the leading abbreviation token of each degree -> degree number (1..9)."""
    a = _by_abbr(abbr)
    if not a:
        return {}
    idx: dict[str, int] = {}
    for i, g in enumerate(a.get("degrees", []), 1):
        toks = g.split()
        if toks:
            tok = toks[0].strip().upper().strip("():;,")
            if tok and tok.isalpha():
                idx.setdefault(tok, i)
        idx.setdefault(f"D{i}", i)
    return idx


def category_value_options(cat: str) -> list[str]:
    """List the official value abbreviations available for a semantic category."""
    cat = cat.lower()
    if cat not in CATEGORY_ABBR:
        return []
    if cat == "modality":
        return list(CATEGORY_ABBR["modality"])
    out: list[str] = []
    for abbr in CATEGORY_ABBR[cat]:
        for val, _deg in sorted(_value_index(abbr).items(), key=lambda kv: kv[1]):
            if val not in out:
                out.append(val)
    return out


def resolve_semantic(entry: str) -> tuple[str, int, str] | None:
    """Resolve a semantic entry into the official (Cs, Degree, label).

    Returns None when the entry is not a recognised semantic category
    (the caller then falls back to raw-code handling).
    """
    parts = [p.strip() for p in entry.split(":") if p.strip()]
    if len(parts) < 2:
        return None
    cat = parts[0].lower()
    if cat not in CATEGORY_ABBR:
        return None

    if cat == "modality":
        abbr = parts[1].upper()
        if abbr not in CATEGORY_ABBR["modality"]:
            return None
        deg = 1
        if len(parts) >= 3 and parts[2].upper().lstrip("D").isdigit():
            deg = int(parts[2].upper().lstrip("D"))
        cs = _cs(abbr)
        if not cs or not (1 <= deg <= 9):
            return None
        return cs, deg, f"MODALITY:{abbr}.D{deg}"

    value = parts[1].upper()
    if value.lstrip("D").isdigit():
        explicit = int(value.lstrip("D"))
        if 1 <= explicit <= 9:
            abbr = CATEGORY_ABBR[cat][0]
            cs = _cs(abbr)
            if cs:
                return cs, explicit, f"{cat.upper()}:D{explicit}->{abbr}"
    for abbr in CATEGORY_ABBR[cat]:
        idx = _value_index(abbr)
        if value in idx:
            cs = _cs(abbr)
            if not cs:
                return None
            deg = idx[value]
            return cs, deg, f"{cat.upper()}:{value}->{abbr}.D{deg}"
    return None
