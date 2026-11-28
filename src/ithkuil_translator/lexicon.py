"""Root lexicon (Slot III Cr) and official affix lookup for New Ithkuil (Ithkuil IV)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class RootEntry:
    cr: str
    gloss_en: str
    gloss_id: str
    is_neologism: bool = False
    stem: int = 1


_DEFAULT_ROOTS_PATH = Path(__file__).parent / "data" / "roots.json"
_DEFAULT_AFFIXES_PATH = Path(__file__).parent / "data" / "affixes.json"
_DEFAULT_NEOLOGISMS_PATH = Path(__file__).parent / "data" / "neologisms.json"

ROOT_LEXICON: dict[str, RootEntry] = {}
STEM_GLOSSES: dict[tuple[str, int], RootEntry] = {}
NEOLOGISMS_LEXICON: dict[str, RootEntry] = {}
CONCEPT_ALIASES: dict[str, str] = {}
AFFIX_BY_CODE: dict[str, dict] = {}
AFFIX_BY_ABBR: dict[str, dict] = {}


def load_roots_json(path: str | Path) -> int:
    """Load root entries from an external JSON file (project format or community Ithkuil IV JSON).

    Supports:
    1. Project format: `{"roots": {"break": {"cr": "pţ", ...}}, "aliases": {...}}`
    2. Community lexicon list format (list of dicts with `cr`/`root` and `ref`/`meaning`/`gloss`).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Root lexicon file not found: {file_path}")

    raw = json.loads(file_path.read_text(encoding="utf-8"))
    added = 0

    if isinstance(raw, dict) and "roots" in raw:
        for concept, entry in raw["roots"].items():
            key = concept.strip().lower()
            stem_val = int(entry.get("stem", 1))
            ROOT_LEXICON[key] = RootEntry(
                cr=entry["cr"],
                gloss_en=entry.get("gloss_en", key),
                gloss_id=entry.get("gloss_id", key),
                is_neologism=False,
                stem=stem_val,
            )
            added += 1
        for cr_key, stem_map in raw.get("stem_glosses", {}).items():
            if not isinstance(stem_map, dict):
                continue
            for s_idx_str, s_gloss in stem_map.items():
                try:
                    s_idx = int(s_idx_str)
                except ValueError:
                    continue
                if s_gloss:
                    STEM_GLOSSES[(cr_key, s_idx)] = RootEntry(
                        cr=cr_key,
                        gloss_en=s_gloss,
                        gloss_id=s_gloss,
                        is_neologism=False,
                        stem=s_idx,
                    )
        for alias, target in raw.get("aliases", {}).items():
            CONCEPT_ALIASES[alias.strip().lower()] = target.strip().lower()
    elif isinstance(raw, list):
        for item in raw:
            cr = item.get("cr") or item.get("root")
            meaning = item.get("meaning") or item.get("gloss") or item.get("ref") or ""
            if not cr or not meaning:
                continue
            key = meaning.split("/")[0].split(",")[0].strip().lower()
            if key:
                ROOT_LEXICON[key] = RootEntry(cr=cr, gloss_en=meaning, gloss_id=meaning)
                added += 1

    return added


def _init_lexicon() -> None:
    if _DEFAULT_ROOTS_PATH.exists():
        load_roots_json(_DEFAULT_ROOTS_PATH)
    used_official_crs = {entry.cr for entry in ROOT_LEXICON.values()}
    if _DEFAULT_NEOLOGISMS_PATH.exists():
        try:
            raw_neo = json.loads(_DEFAULT_NEOLOGISMS_PATH.read_text(encoding="utf-8"))
            seen_neo_crs: set[str] = set()
            cleaned_neo: dict[str, dict] = {}
            dirty = False
            for concept, entry in raw_neo.items():
                k = concept.strip().lower()
                cr_val = str(entry.get("cr", "")).strip()
                # Prune stale neologisms that now exist in official multi-stem roots or collide
                if k != "kg_historical" and (
                    k in ROOT_LEXICON
                    or k in CONCEPT_ALIASES
                    or not cr_val
                    or cr_val in used_official_crs
                    or cr_val in seen_neo_crs
                ):
                    dirty = True
                    continue
                if k != "kg_historical":
                    seen_neo_crs.add(cr_val)
                cleaned_neo[k] = entry
                NEOLOGISMS_LEXICON[k] = RootEntry(
                    cr=cr_val,
                    gloss_en=entry.get("gloss_en", k),
                    gloss_id=entry.get("gloss_id", k),
                    is_neologism=True,
                )
            if dirty:
                _DEFAULT_NEOLOGISMS_PATH.write_text(
                    json.dumps(cleaned_neo, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        except Exception:
            pass
    if _DEFAULT_AFFIXES_PATH.exists():
        raw_aff = json.loads(_DEFAULT_AFFIXES_PATH.read_text(encoding="utf-8"))
        for item in raw_aff:
            cs = (item.get("cs") or "").strip().lower()
            abbr = (item.get("abbr") or "").strip().upper()
            if cs:
                AFFIX_BY_CODE[cs] = item
            if abbr:
                AFFIX_BY_ABBR[abbr] = item
    env_path = os.environ.get("ITHKUIL_ROOTS_JSON")
    if env_path and Path(env_path).exists():
        load_roots_json(env_path)


def lookup_affix(code_or_abbr: str) -> tuple[str, str] | None:
    """Look up an official affix (Cs, label) from the 422 affixes in affixes.json by abbr or cs."""
    raw = code_or_abbr.strip()
    if not raw:
        return None
    item = AFFIX_BY_ABBR.get(raw.upper()) or AFFIX_BY_CODE.get(raw.lower())
    if not item:
        return None
    return item["cs"].lower(), f"{item.get('abbr', raw.upper())}:{item['cs'].lower()}"


_init_lexicon()

_FALLBACK_CONSONANTS = ["p", "t", "k", "b", "d", "g", "f", "s", "š", "ţ", "l", "r", "m", "n", "v", "z"]


_IRREGULAR_LEMMAS: dict[str, str] = {
    "hungry": "hunger",
    "thirsty": "thirst",
    "broke": "break",
    "broken": "break",
    "shattered": "break",
    "fell": "drop",
    "fallen": "drop",
    "dropped": "drop",
    "ate": "eat",
    "eaten": "eat",
    "drank": "drink",
    "drunk": "drink",
    "slept": "sleep",
    "spoke": "speak",
    "spoken": "speak",
    "saw": "see",
    "seen": "see",
    "heard": "hear",
    "thought": "think",
    "knew": "know",
    "known": "know",
    "understood": "understand",
    "realized": "understand",
    "realize": "understand",
    "forgot": "forget",
    "forgotten": "forget",
    "gave": "give",
    "given": "give",
    "took": "take",
    "taken": "take",
    "bought": "buy",
    "sold": "sell",
    "made": "make",
    "wrote": "write",
    "written": "write",
    "went": "go",
    "gone": "go",
    "came": "come",
    "ran": "run",
    "saved": "rescue",
    "rescued": "rescue",
    "warned": "caution",
    "reminded": "caution",
    "rejected": "reject",
    "refused": "reject",
    "regretted": "regret",
    "carefully": "caution",
    "careful": "caution",
    "accidentally": "mistake",
    "accidental": "mistake",
    # Story-mode irregular pasts
    "found": "find",
    "began": "begin",
    "begun": "begin",
    "left": "leave",
    "kept": "keep",
    "said": "say",
    "built": "build",
    "stood": "stand",
    "leaned": "lean",
    "slept": "sleep",
    "tapping": "tap",
    "listening": "listen",
    "transmitting": "speak",
    "broadcast": "speak",
    "broadcasting": "speak",
    "transmitted": "speak",
    "emerged": "emerge",
    "revealed": "reveal",
    "routed": "route",
    "assembled": "assemble",
    "trembling": "tremble",
    "slated": "schedule",
    "aimed": "aim",
    "focused": "focus",
    "isolated": "isolate",
    "sharpened": "sharpen",
    "typing": "write",
    "typed": "write",
    "watched": "observe",
    "watching": "observe",
}


def _candidate_lemmas(key: str) -> list[str]:
    candidates = [key]
    if key in _IRREGULAR_LEMMAS:
        candidates.append(_IRREGULAR_LEMMAS[key])
    if key.endswith("ies") and len(key) > 4:
        candidates.append(key[:-3] + "y")
    if key.endswith("ied") and len(key) > 4:
        candidates.append(key[:-3] + "y")
    if key.endswith("ing") and len(key) > 5:
        base = key[:-3]
        candidates.extend([base, base + "e"])
        if len(base) >= 2 and base[-1] == base[-2]:
            candidates.append(base[:-1])
    if key.endswith("ed") and len(key) > 4:
        base = key[:-2]
        candidates.extend([base, base + "e"])
        if len(base) >= 2 and base[-1] == base[-2]:
            candidates.append(base[:-1])
    if key.endswith("es") and len(key) > 4:
        candidates.append(key[:-2])
    if key.endswith("s") and len(key) > 3:
        candidates.append(key[:-1])
    return candidates


def _allocate_neologism_cr(key: str) -> str:
    """Allocate a deterministic, collision-free Cr consonant cluster for a modern neologism."""
    used_crs = (
        {entry.cr for entry in ROOT_LEXICON.values()}
        | {cr_k for (cr_k, _) in STEM_GLOSSES.keys()}
        | {entry.cr for entry in NEOLOGISMS_LEXICON.values()}
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    n = len(_FALLBACK_CONSONANTS)
    i1 = digest[0] % n
    i2 = digest[1] % n
    for offset in range(n * n):
        c1 = _FALLBACK_CONSONANTS[(i1 + offset // n) % n]
        c2 = _FALLBACK_CONSONANTS[(i2 + offset % n) % n]
        cand_cr = f"{c1}{c2}"
        if c1 != c2 and cand_cr not in used_crs and cand_cr not in ("tl", "dl"):
            return cand_cr

    mids = ["l", "r", "m", "n", "p", "t", "k"]
    m = len(mids)
    i3 = digest[2] % m
    for o1 in range(n):
        c1 = _FALLBACK_CONSONANTS[(i1 + o1) % n]
        for o2 in range(m):
            c2 = mids[(i3 + o2) % m]
            if c2 == c1 or f"{c1}{c2}" in ("tl", "dl"):
                continue
            for o3 in range(n):
                c3 = _FALLBACK_CONSONANTS[(i2 + o3) % n]
                if c3 == c2 or f"{c2}{c3}" in ("tl", "dl"):
                    continue
                cand_cr = f"{c1}{c2}{c3}"
                if cand_cr not in used_crs:
                    return cand_cr
    return f"x{digest[0] % 9 + 1}z"


def _persist_neologism(key: str, entry: RootEntry) -> None:
    try:
        raw_neo = {}
        if _DEFAULT_NEOLOGISMS_PATH.exists():
            raw_neo = json.loads(_DEFAULT_NEOLOGISMS_PATH.read_text(encoding="utf-8"))
        existing = raw_neo.get(key)
        if not existing or existing.get("cr") != entry.cr or existing.get("gloss_en") != entry.gloss_en or existing.get("gloss_id") != entry.gloss_id:
            raw_neo[key] = {
                "cr": entry.cr,
                "gloss_en": entry.gloss_en,
                "gloss_id": entry.gloss_id,
            }
            _DEFAULT_NEOLOGISMS_PATH.write_text(json.dumps(raw_neo, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def register_modern_concept(
    concept: str,
    gloss_en: str,
    gloss_id: str | None = None,
) -> tuple[RootEntry, bool]:
    """Register an AI-proposed modern word into neologisms.json if not already in official roots.

    Returns (RootEntry, was_newly_added).
    """
    key = concept.strip().lower()
    if not key:
        raise ValueError("Modern concept must not be empty")

    for cand in _candidate_lemmas(key):
        if cand in ROOT_LEXICON:
            return ROOT_LEXICON[cand], False
        if cand in CONCEPT_ALIASES and CONCEPT_ALIASES[cand] in ROOT_LEXICON:
            return ROOT_LEXICON[CONCEPT_ALIASES[cand]], False
        if cand in NEOLOGISMS_LEXICON:
            return NEOLOGISMS_LEXICON[cand], False

    clean_en = (gloss_en or key).strip()
    clean_id = (gloss_id or clean_en).strip()
    cr = _allocate_neologism_cr(key)
    entry = RootEntry(cr=cr, gloss_en=clean_en, gloss_id=clean_id, is_neologism=True, stem=1)
    NEOLOGISMS_LEXICON[key] = entry
    _persist_neologism(key, entry)
    return entry, True


def lookup_root(concept: str) -> RootEntry:
    """Look up a root consonant (Cr) in the lexicon; generate deterministic neologism if missing."""
    key = concept.strip().lower()
    for cand in _candidate_lemmas(key):
        if cand in ROOT_LEXICON:
            return ROOT_LEXICON[cand]
        if cand in CONCEPT_ALIASES:
            target = CONCEPT_ALIASES[cand]
            if target in ROOT_LEXICON:
                return ROOT_LEXICON[target]
        if cand in NEOLOGISMS_LEXICON:
            return NEOLOGISMS_LEXICON[cand]

    cr = _allocate_neologism_cr(key)
    entry = RootEntry(
        cr=cr,
        gloss_en=key,
        gloss_id=key,
        is_neologism=True,
    )
    NEOLOGISMS_LEXICON[key] = entry
    _persist_neologism(key, entry)
    return entry
