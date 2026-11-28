"""Module 4: Deterministic New Ithkuil (Ithkuil IV) Morphological Decompiler & Reverse Translator.

Reverses New Ithkuil formatives, personal referentials, and bias suffixes back into
structured morphological specifications, detailed slot breakdowns, and natural English.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from typing import Any

from .lexicon import AFFIX_BY_CODE, NEOLOGISMS_LEXICON, ROOT_LEXICON, STEM_GLOSSES, RootEntry
from .morphology import (
    _CA_TABLE,
    _TYPE1_DEGREE_VOWELS,
    REFERENT_C1,
    SLOT_II_VV,
    SLOT_IV_VR,
    SLOT_VIII_CASE_SCOPE_CN,
    SLOT_VIII_MOOD_CN,
    SLOT_VIII_VN_ASPECT,
    SLOT_IX_VC,
    SLOT_IX_VK_EVIDENTIALITY,
    SLOT_X_BIAS,
    _find_syllable_spans,
)
from .schemas import (
    AgencyIntent,
    Aspect,
    Case,
    CaseScope,
    Configuration,
    EmotionValence,
    Essence,
    Evidentiality,
    Formative,
    Function,
    Illocution,
    Mood,
    PartOfSpeech,
    Perspective,
    Version,
)

_VV_REV: dict[str, tuple[int, Version]] = {v: k for k, v in SLOT_II_VV.items()}
_VR_REV: dict[str, Function] = {v: k for k, v in SLOT_IV_VR.items()}
_CA_REV: dict[str, tuple[Configuration, Perspective, Essence]] = {v: k for k, v in _CA_TABLE.items()}
_VN_REV: dict[str, Aspect] = {v: k for k, v in SLOT_VIII_VN_ASPECT.items() if v}
_CN_REV: dict[str, Mood] = {v: k for k, v in SLOT_VIII_MOOD_CN.items()}
_CASE_SCOPE_REV: dict[str, CaseScope] = {v: k for k, v in SLOT_VIII_CASE_SCOPE_CN.items()}
_ALL_CN_STRS: list[str] = sorted(set(_CN_REV.keys()) | set(_CASE_SCOPE_REV.keys()), key=len, reverse=True)
_VK_REV: dict[str, Evidentiality] = {v: k for k, v in SLOT_IX_VK_EVIDENTIALITY.items()}
_CB_REV: dict[str, EmotionValence] = {v: k for k, v in SLOT_X_BIAS.items() if v}
_DEGREE_VOWEL_REV: dict[str, int] = {v: deg for deg, v in _TYPE1_DEGREE_VOWELS.items()}

# Preserve ACT for 'o' when reverse-mapping referent/formative cases consistently
_VC_REV: dict[str, Case] = {v: k for k, v in SLOT_IX_VC.items()}
_VC_REV["o"] = Case.ACT

_REFERENT_C1_REV: dict[str, tuple[str, str]] = {c1: (code, desc) for code, (c1, desc) in REFERENT_C1.items()}
_VOWELS = set("aeiouäëöüâêîôû")

_ACUTE_PRECOMPOSED = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u"}

_NUMBER_WORDS = {
    "zero (0)": 0,
    "one (1)": 1,
    "two (2)": 2,
    "three (3)": 3,
    "four (4)": 4,
    "five (5)": 5,
    "six (6)": 6,
    "seven (7)": 7,
    "eight (8)": 8,
    "nine (9)": 9,
    "ten (10)": 10,
    "hundred (100)": 100,
}

_REFERENT_SUBJECT_EN = {
    "1m": "I",
    "2m": "you",
    "3ma": "he/she",
    "3mi": "it",
    "1p": "we",
    "2p": "you all",
    "3pa": "they",
    "3ob": "the other",
    "3rdp": "the former",
    "3pi": "those things",
    "3mx": "they/it",
}

_REFERENT_OBJECT_EN = {
    "1m": "me",
    "2m": "you",
    "3ma": "him/her",
    "3mi": "it",
    "1p": "us",
    "2p": "you all",
    "3pa": "them",
    "3ob": "the other",
    "3rdp": "the former",
    "3pi": "those things",
    "3mx": "them/it",
}

_REVERSE_ENGLISH_SYSTEM_PROMPT = """You are a New Ithkuil (Ithkuil IV) to English Translator.
You will be given a deterministic morphological breakdown (decompiled Slots II-X, root glosses, affixes with exact degrees, referentials, illocution, aspect, mood, evidentiality, polarity, case, and literal clause drafts).
Rules:
1. Keep distinct speech acts or clauses as separate sentences when appropriate (e.g., a standalone greeting followed by a second clause).
2. Follow `illocution` strictly:
   - ONLY render a clause as a question ('?') when `illocution == 'IRG'`.
   - When `illocution == 'ASR'`, NEVER turn it into a question — render it as a statement/declaration.
3. Follow `temporal` and `aspect` strictly:
   - Use "used to" ONLY when `aspect == 'HAB'`! Plain `PAST` or `CPT`+`RTR` must be simple past or present perfect ("I finished", "I have finished"), NEVER "used to".
   - Do NOT force awkward "deliberately/intentionally" for `DLB.D9` on everyday actions or greetings ("I finished", "Greetings!", "laughing").
4. Do NOT invent concepts, habitual habits, or illocutions not grounded in the slots. Output ONLY valid JSON:
{"english": "string", "notes": "optional brief note or null"}"""


def _lookup_root_by_cr(cr: str, stem: int = 1) -> RootEntry:
    """Resolve an official Cr consonant cluster + Stem back to its primary RootEntry."""
    _preferred = {
        "č": ("equivalence", "ie"),
        "cc": ("mistake",),
        "fn": ("hunger",),
        "tx": ("eat",),
        "mz": ("remember",),
        "ţt": ("know",),
        "sč": ("break",),
        "mj": ("drop",),
        "rkw": ("love",),
        "ffx": ("hate",),
        "c": ("hear",),
        "ż": ("see",),
        "ddy": ("teach",),
        "nţr": ("usefulness",),
        "kvw": ("cold",),
        "kţgy": ("software",),
        "jw": ("laugh", "laughter"),
    }
    if stem in (2, 3) and (cr, stem) in STEM_GLOSSES:
        return STEM_GLOSSES[(cr, stem)]
    if stem == 1 and cr in _preferred:
        for key in _preferred[cr]:
            if key in ROOT_LEXICON:
                return ROOT_LEXICON[key]
    for entry in ROOT_LEXICON.values():
        if entry.cr == cr and entry.stem == stem:
            return entry
    if (cr, stem) in STEM_GLOSSES:
        return STEM_GLOSSES[(cr, stem)]
    for entry in ROOT_LEXICON.values():
        if entry.cr == cr:
            return entry
    for entry in NEOLOGISMS_LEXICON.values():
        if entry.cr == cr:
            return entry
    return RootEntry(cr=cr, gloss_en=cr, gloss_id=cr, is_neologism=True, stem=stem)


_CIRCUMFLEX_MAP = {"â": "ä", "ê": "ë", "î": "i", "ô": "ö", "û": "ü"}
_DIAERESIS_FROM_BASE = {"a": "ä", "e": "ë", "o": "ö", "u": "ü"}


def _strip_final_stress(word: str) -> tuple[str, str, PartOfSpeech, str, bool]:
    """Separate Slot IX Vc/Vk (including V'V glottal cases) and detect penultimate, ultimate, or antepenultimate stress."""
    nfc = unicodedata.normalize("NFC", word.strip().lower())
    nfd = unicodedata.normalize("NFD", nfc)

    # Identify character position of stressed vowel in unmarked NFC form
    clean_chars: list[str] = []
    stressed_char_idx: int | None = None
    i = 0
    while i < len(nfd):
        ch = nfd[i]
        if ch == "\u0301":
            if clean_chars:
                stressed_char_idx = len(clean_chars) - 1
            i += 1
            continue
        if ch == "\u0302":
            if clean_chars:
                stressed_char_idx = len(clean_chars) - 1
                clean_chars[-1] = _DIAERESIS_FROM_BASE.get(clean_chars[-1], clean_chars[-1])
            i += 1
            continue
        # Combine base + diaeresis if present
        if i + 1 < len(nfd) and nfd[i + 1] == "\u0308":
            comb = unicodedata.normalize("NFC", ch + "\u0308")
            clean_chars.append(comb)
            i += 2
            continue
        if ch in _CIRCUMFLEX_MAP:
            stressed_char_idx = len(clean_chars)
            clean_chars.append(_CIRCUMFLEX_MAP[ch])
            i += 1
            continue
        clean_chars.append(ch)
        i += 1

    unmarked_nfc = unicodedata.normalize("NFC", "".join(clean_chars))
    spans = _find_syllable_spans(unmarked_nfc)
    stressed_syl: int | None = None
    if stressed_char_idx is not None:
        # Map NFD clean_chars index roughly to NFC spans by counting vowels/characters
        # Re-normalize slice up to stressed_char_idx to locate exact NFC position
        nfc_prefix = unicodedata.normalize("NFC", "".join(clean_chars[: stressed_char_idx + 1]))
        target_pos = max(0, len(nfc_prefix) - 1)
        for syl_idx, (s, e) in enumerate(spans):
            if s <= target_pos < e:
                stressed_syl = syl_idx
                break

    # Extract trailing Slot IX Vc/Vk vowel cluster (including V'V like i'a, u'u, ö'e)
    idx = len(unmarked_nfc)
    while idx > 0:
        ch = unmarked_nfc[idx - 1]
        if ch in _VOWELS:
            idx -= 1
        elif ch == "'" and idx >= 2 and unmarked_nfc[idx - 2] in _VOWELS:
            idx -= 1
        else:
            break

    final_v = unmarked_nfc[idx:]
    if not final_v:
        raise ValueError(f"Formative '{word}' does not end with a valid Slot IX vowel (Vc/Vk)")

    core = unmarked_nfc[:idx].rstrip("'")

    if stressed_syl is not None and spans:
        if stressed_syl == len(spans) - 1:
            return core, final_v, PartOfSpeech.VERB, "ultimate (VERB)", False
        if len(spans) >= 3 and stressed_syl == len(spans) - 3:
            return core, final_v, PartOfSpeech.VERB, "antepenultimate (FRAMED VERB)", True
        return core, final_v, PartOfSpeech.VERB, "ultimate (VERB)", False

    return core, final_v, PartOfSpeech.NOUN, "penultimate (NOUN)", False


def _parse_referential_token(token: str) -> tuple[str, Case, str] | None:
    """Parse a standalone personal referential word (e.g. 'lo', 'lü', 'llo', 'tho')."""
    cleaned = unicodedata.normalize("NFC", token.strip().lower())
    if len(cleaned) < 2:
        return None
    for c1 in sorted(_REFERENT_C1_REV.keys(), key=len, reverse=True):
        if cleaned.startswith(c1):
            vc = cleaned[len(c1) :]
            if vc in _VC_REV:
                ref_code, desc = _REFERENT_C1_REV[c1]
                case = _VC_REV[vc]
                return ref_code, case, f"REF:{desc}.{case.value}"
    return None


@dataclass(frozen=True)
class DecodedAffix:
    abbr: str
    cs: str
    degree: int
    form: str
    meaning: str


@dataclass
class DecompiledFormative:
    source_phrase: str
    root_entry: RootEntry
    spec: Formative
    slots: dict[str, str]
    stress: str
    gloss: str
    affixes: list[DecodedAffix] = field(default_factory=list)
    referential_gloss: str | None = None
    object_referential_gloss: str | None = None
    carrier_gloss: str | None = None
    literal_english: str = ""


def _split_leading_consonants(text: str) -> tuple[str, str]:
    i = 0
    while i < len(text) and text[i] not in _VOWELS and text[i] != "'":
        i += 1
    return text[:i], text[i:]


def _decode_affix_entry(cs: str, degree: int, form: str) -> DecodedAffix:
    item = AFFIX_BY_CODE.get(cs)
    if not item:
        return DecodedAffix(abbr=cs.upper(), cs=cs, degree=degree, form=form, meaning=cs)
    abbr = (item.get("abbr") or cs).upper()
    degrees = item.get("degrees") or []
    meaning = degrees[degree - 1] if 1 <= degree <= len(degrees) else (item.get("desc") or abbr)
    return DecodedAffix(abbr=abbr, cs=cs, degree=degree, form=form, meaning=meaning)


def _parse_slot_vii_viii(
    tail: str,
    is_framed: bool = False,
) -> tuple[list[DecodedAffix], Aspect, Mood, CaseScope] | None:
    """Recursively parse Slot VII (VxCs)* and optional Slot VIII (VnCn) from the post-Ca tail."""
    if not tail:
        return [], Aspect.NONE, Mood.FAC, CaseScope.CCN

    def _cn_to_mood_scope(cn_val: str) -> tuple[Mood, CaseScope]:
        if is_framed:
            return Mood.FAC, _CASE_SCOPE_REV.get(cn_val, CaseScope.CCN)
        return _CN_REV.get(cn_val, Mood.FAC), _CASE_SCOPE_REV.get(cn_val, CaseScope.CCN)

    # Check empty-Vn non-FAC mood/case-scope suffix (e.g. 'hl', 'hr', 'hm', 'hn', 'hň', or 'ëhl')
    no_epenthetic = tail[1:] if tail.startswith("ë") else tail
    if no_epenthetic in _ALL_CN_STRS:
        m_val, cs_val = _cn_to_mood_scope(no_epenthetic)
        return [], Aspect.NONE, m_val, cs_val

    # Check Slot VIII Vn+Cn at the end
    for vn_str, asp in _VN_REV.items():
        if tail.startswith(vn_str):
            rem_cn = tail[len(vn_str) :]
            rem_cn_clean = rem_cn[1:] if rem_cn.startswith("ë") else rem_cn
            if rem_cn_clean in _ALL_CN_STRS:
                m_val, cs_val = _cn_to_mood_scope(rem_cn_clean)
                return [], asp, m_val, cs_val

    # Skip hiatus glottal stop if present before a Vx vowel
    work = tail[1:] if tail.startswith("'") else tail

    # Match one Slot VII (Vx, Cs) affix; check 'ëi' before single vowels
    vx_candidates = [v for v in _DEGREE_VOWEL_REV if work.startswith(v)]
    vx_candidates.sort(key=len, reverse=True)

    for vx in vx_candidates:
        deg = _DEGREE_VOWEL_REV[vx]
        after_vx = work[len(vx) :]
        cs_run, remainder = _split_leading_consonants(after_vx)
        if not cs_run:
            continue

        # Case 1: full consonant cluster is an official Cs and remainder continues (or ends word)
        if cs_run in AFFIX_BY_CODE:
            sub = _parse_slot_vii_viii(remainder, is_framed=is_framed)
            if sub is not None:
                aff = _decode_affix_entry(cs_run, deg, f"{vx}{cs_run}")
                return [aff, *sub[0]], sub[1], sub[2], sub[3]

        # Case 2: end of word where Cs and non-FAC Cn fused (e.g. äkt + hl -> äktëhl)
        if not remainder:
            for cn_str in _ALL_CN_STRS:
                if cs_run.endswith(cn_str) and len(cs_run) > len(cn_str):
                    prefix_cs = cs_run[: -len(cn_str)].rstrip("ë")
                    if prefix_cs in AFFIX_BY_CODE:
                        aff = _decode_affix_entry(prefix_cs, deg, f"{vx}{prefix_cs}")
                        m_val, cs_val = _cn_to_mood_scope(cn_str)
                        return [aff], Aspect.NONE, m_val, cs_val

    return None


def _apply_affixes_to_spec(
    affixes: list[DecodedAffix],
) -> tuple[AgencyIntent, str, str, str, list[str]]:
    agency = AgencyIntent.NEUTRAL
    intensity = "NORMAL"
    polarity = "POSITIVE"
    temporal = "PRESENT"
    extra: list[str] = []

    for aff in affixes:
        key = (aff.abbr, aff.degree)
        if key == ("DLB", 1):
            agency = AgencyIntent.ACCIDENTAL
        elif key == ("DLB", 9):
            agency = AgencyIntent.DELIBERATE
        elif aff.abbr in ("CNS", "FRC") or aff.cs == "aňd":
            agency = AgencyIntent.FORCED
        elif aff.abbr == "ITY" and aff.degree == 3:
            intensity = "LOW"
        elif aff.abbr == "ITY" and aff.degree == 7:
            intensity = "HIGH"
        elif aff.abbr == "ITY" and aff.degree == 8:
            intensity = "EXTREME"
        elif aff.abbr == "NEG" and aff.degree == 6:
            polarity = "NEGATIVE"
        elif aff.abbr == "TPP" and aff.degree == 2:
            temporal = "PAST"
        elif aff.abbr == "TPP" and aff.degree == 8:
            temporal = "FUTURE"
        else:
            extra.append(f"{aff.abbr}:D{aff.degree}")

    return agency, intensity, polarity, temporal, extra


_IRREGULAR_PAST_EN = {
    "eat": "ate",
    "drink": "drank",
    "sleep": "slept",
    "speak": "spoke",
    "see": "saw",
    "hear": "heard",
    "think": "thought",
    "know": "knew",
    "understand": "understood",
    "forget": "forgot",
    "give": "gave",
    "take": "took",
    "buy": "bought",
    "sell": "sold",
    "make": "made",
    "write": "wrote",
    "go": "went",
    "come": "came",
    "run": "ran",
    "find": "found",
    "break": "broke",
    "drop": "dropped",
    "greet": "greeted",
    "study": "studied",
    "strike": "struck",
    "permit": "permitted",
    "admit": "admitted",
    "submit": "submitted",
    "commit": "committed",
    "omit": "omitted",
    "stop": "stopped",
    "plan": "planned",
    "occur": "occurred",
    "refer": "referred",
    "prefer": "preferred",
    "deal": "dealt",
    "arise": "arose",
}

_STATIVE_ADJ_EN = {
    "hunger": "hungry",
    "thirst": "thirsty",
    "healthiness": "healthy",
    "adequacy": "adequate",
    "fear": "afraid",
    "regret": "regretful",
    "sleep": "asleep",
    "anger": "angry",
    "joy": "joyful",
    "surprise": "surprised",
    "interest": "interested",
    "curiosity": "curious",
    "fascination": "fascinated",
    "coolness": "cool",
    "cool": "cool",
    "usefulness": "useful",
    "useful": "useful",
    "personal responsibility": "personally responsible",
    "liability": "liable",
    "provide": "provided",
    "grant": "granted",
    "permit": "permitted",
    "obtain": "obtained",
    "include": "included",
    "limit": "limited",
    "restrict": "restricted",
    "furnish": "furnished",
    "imply": "implied",
    "associate": "associated",
    "distribute": "distributed",
    "publish": "published",
    "modify": "modified",
    "use": "used",
    "sell": "sold",
}


def _clean_root_label(root_entry: RootEntry) -> str:
    base = root_entry.gloss_en.split("/")[0].strip()
    base = re.sub(r"\(.*?\)", "", base).strip()
    base = re.sub(r"^\d+\.\s*", "", base).lower()
    if base.startswith("degree of "):
        parts = [p.strip() for p in root_entry.gloss_en.lower().replace("degree of ", "").split("/")]
        return parts[-1] if "adequacy" in parts else parts[0]
    return base


def _conjugate_past_en(verb: str) -> str:
    if verb in _IRREGULAR_PAST_EN:
        return _IRREGULAR_PAST_EN[verb]
    if verb.endswith("e"):
        return f"{verb}d"
    if len(verb) >= 2 and verb.endswith("y") and verb[-2] not in "aeiou":
        return f"{verb[:-1]}ied"
    return f"{verb}ed"


def _conjugate_ing_en(verb: str) -> str:
    if verb.endswith("ie"):
        return f"{verb[:-2]}ying"
    if verb.endswith("e") and not verb.endswith("ee"):
        return f"{verb[:-1]}ing"
    return f"{verb}ing"


def _conjugate_present_3sg_en(verb: str) -> str:
    if len(verb) >= 2 and verb.endswith("y") and verb[-2] not in "aeiou":
        return f"{verb[:-1]}ies"
    if verb.endswith(("ch", "sh", "s", "x", "z", "o")):
        return f"{verb}es"
    return f"{verb}s"


def _be_form(subj: str, is_past: bool) -> str:
    if is_past:
        return "were" if subj in ("you", "we", "you all", "they") else "was"
    if subj == "I":
        return "am"
    if subj in ("you", "we", "you all", "they"):
        return "are"
    return "is"


def _is_number_formative(root_entry: RootEntry, spec: Formative) -> bool:
    return (
        spec.part_of_speech == PartOfSpeech.NOUN
        and spec.function == Function.STA
        and root_entry.gloss_en.strip().lower() in _NUMBER_WORDS
    )


def _render_natural_clause(item: DecompiledFormative) -> tuple[str, bool]:
    """Deterministically synthesize clean natural English for one DecompiledFormative.

    Returns (clause_text, is_subordinate).
    """
    spec = item.spec
    root_entry = item.root_entry
    affixes = item.affixes

    if _is_number_formative(root_entry, spec):
        return item.literal_english, False

    base = _clean_root_label(root_entry)
    subj = _REFERENT_SUBJECT_EN.get(spec.referent, "") if spec.referent else ""
    obj = _REFERENT_OBJECT_EN.get(spec.object_referent, "") if spec.object_referent else ""
    proper = spec.proper_noun or ""
    use_proper_as_subj = bool(proper and not subj and spec.proper_noun_case in (Case.ACT, Case.ERG))
    if use_proper_as_subj:
        subj = proper
    is_past = spec.temporal_context == "PAST"
    is_future = spec.temporal_context == "FUTURE"
    is_neg = spec.polarity == "NEGATIVE"
    is_irg = spec.illocution == Illocution.IRG

    # Greeting utterance ('salutation' dynamic verb without past/negation)
    if base == "salutation" and spec.function == Function.DYN and not is_neg and not is_past:
        if spec.emotion_valence == EmotionValence.JOY:
            text = "Greetings joyfully!"
        elif subj:
            text = f"Greetings to {subj}!"
        else:
            text = "Greetings!"
        return text, False

    # Special WH-inquiry for "How are you?" (2m + healthiness/adequacy + IRG)
    if is_irg and spec.referent == "2m" and any(k in root_entry.gloss_en.lower() for k in ("healthiness", "adequacy")):
        if "healthiness" in root_entry.gloss_en.lower():
            return "How are you?", False
        return "How adequate are you?", False

    advs: list[str] = []
    if spec.evidentiality == Evidentiality.HEARSAY:
        advs.append("reportedly")
    elif spec.evidentiality == Evidentiality.INFERENCE:
        advs.append("apparently")
    if spec.mood == Mood.ASR:
        advs.append("certainly")
    elif spec.mood == Mood.DUB:
        advs.append("perhaps")
    if spec.agency_intent == AgencyIntent.ACCIDENTAL:
        advs.append("accidentally")
    elif spec.agency_intent == AgencyIntent.DELIBERATE and base != "salutation":
        advs.append("deliberately")
    elif spec.agency_intent == AgencyIntent.FORCED:
        advs.append("was forced to")

    deg = ""
    if spec.intensity == "EXTREME":
        deg = "extremely "
    elif spec.intensity == "HIGH":
        deg = "very "
    elif spec.intensity == "LOW":
        deg = "slightly "

    affix_notes = [
        aff.meaning.split(";")[0].split("/")[0].strip()
        for aff in affixes
        if aff.abbr in ("FRQ", "TME", "TD1", "TD2")
    ]

    subj_display = subj or ("it" if spec.function == Function.STA else "one")
    prefix_cond = "if " if spec.mood == Mood.SUB else ""

    if spec.function == Function.STA or spec.part_of_speech == PartOfSpeech.NOUN:
        adv_str = (" " + " ".join(advs)) if advs else ""
        if base == "name" and spec.part_of_speech == PartOfSpeech.VERB:
            be = _be_form(subj_display, is_past)
            neg_tok = " not" if is_neg else ""
            core_en = f"{be} {subj_display}{neg_tok} {deg}named?" if is_irg else f"{subj_display} {be}{neg_tok}{adv_str} {deg}named"
        elif base in ("hear", "listen") and spec.part_of_speech == PartOfSpeech.VERB and subj_display == "it":
            adv_pre = (" ".join(advs) + " ") if advs else ""
            deg_adv = {"extremely ": " intensely", "very ": " strongly", "slightly ": " faintly"}.get(deg, "")
            if is_irg:
                core_en = f"{'did' if is_past else 'does'} it sound{deg_adv}?"
            elif is_neg:
                core_en = f"it {'didn\'t' if is_past else 'doesn\'t'} {adv_pre}sound{deg_adv}"
            else:
                core_en = f"it {adv_pre}{'sounded' if is_past else 'sounds'}{deg_adv}"
        elif base in ("hate", "love", "like", "detest", "fear", "see", "hear", "know", "perceive") and spec.part_of_speech == PartOfSpeech.VERB:
            v_base = base
            if is_past:
                v_form = _conjugate_past_en(v_base)
            else:
                v_form = _conjugate_present_3sg_en(v_base) if subj_display in ("he/she", "it") else v_base
            if is_irg:
                aux = "did" if is_past else ("does" if subj_display in ("he/she", "it") else "do")
                core_en = f"{aux} {subj_display}{' not' if is_neg else ''} {deg}{v_base}?"
            elif is_neg:
                aux = "didn't" if is_past else ("doesn't" if subj_display in ("he/she", "it") else "don't")
                core_en = f"{subj_display} {aux}{adv_str} {deg}{v_base}"
            elif is_future:
                core_en = f"{subj_display} will{' not' if is_neg else ''}{adv_str} {deg}{v_base}"
            else:
                core_en = f"{subj_display}{adv_str} {deg}{v_form}"
            if obj:
                core_en = f"{core_en} {obj}"
        elif spec.part_of_speech == PartOfSpeech.NOUN and not spec.referent:
            if any(a.abbr == "DCD" and a.degree == 1 for a in affixes) and base in ("day", "daytime"):
                return ("today" if not proper else f"today {proper}"), False
            noun_word = {"remember": "memory", "geopolitical country": "territory"}.get(base, base)
            _noun_prep = {
                Case.POS: f"of {noun_word}",
                Case.GEN: f"of {noun_word}",
                Case.PRP: f"of {noun_word}",
                Case.COM: f"with {noun_word}",
                Case.INS: f"using {noun_word}",
                Case.LOC: f"at {noun_word}",
                Case.ALL: f"toward {noun_word}",
                Case.ABL: f"from {noun_word}",
                Case.CMP: f"than {noun_word}",
                Case.PUR: f"for {noun_word}",
                Case.PRN: f"regarding {noun_word}",
                Case.ASI: f"like {noun_word}",
                Case.ESS: f"as {noun_word}",
                Case.TFM: f"into {noun_word}",
                Case.TRM: f"until {noun_word}",
                Case.PCV: f"before {noun_word}",
                Case.PCR: f"after {noun_word}",
                Case.CNR: f"during {noun_word}",
                Case.CRS: f"instead of {noun_word}",
                Case.DFR: f"on behalf of {noun_word}",
                Case.AVR: f"for fear of {noun_word}",
            }
            if spec.case in _noun_prep:
                out_np = _noun_prep[spec.case]
                return (f"{out_np} {proper}" if proper else out_np), True
            return (f"{noun_word} {proper}" if proper else noun_word), False
        else:
            pred = _STATIVE_ADJ_EN.get(base, base)
            if pred == "adequacy":
                pred = "adequate"
            be = _be_form(subj_display, is_past)
            neg_tok = " not" if is_neg else ""
            if is_irg:
                core_en = f"{be} {subj_display}{neg_tok} {deg}{pred}?"
            elif is_future:
                core_en = f"{subj_display} will{' not' if is_neg else ''} be {deg}{pred}"
            else:
                core_en = f"{subj_display} {be}{neg_tok}{adv_str} {deg}{pred}"
    else:
        if base in ("equivalence", "be", "identification") or root_entry.cr == "č":
            core_en = "is not" if is_neg else "is"
            return core_en, False
        _verb_overrides = {
            "salutation": "greet",
            "adjustment": "correct",
            "acknowledgement": "admit",
        }
        verb = _verb_overrides.get(base, base)
        adv_str = (" ".join(advs) + " ") if advs else ""
        if is_irg:
            if spec.aspect in (Aspect.PRG, Aspect.CNT):
                be = _be_form(subj_display, is_past)
                still = "still " if spec.aspect == Aspect.CNT else ""
                core_en = f"{be} {subj_display} {still}{_conjugate_ing_en(verb)}?"
            elif is_past:
                core_en = f"did {subj_display} {adv_str}{verb}?"
            else:
                aux = "does" if subj_display in ("he/she", "it", "one") else "do"
                core_en = f"{aux} {subj_display} {adv_str}{verb}?"
        elif is_neg:
            aux = "didn't" if is_past else ("won't" if is_future else ("doesn't" if subj_display in ("he/she", "it", "one") else "don't"))
            core_en = f"{subj_display} {aux} {adv_str}{verb}"
        elif is_future:
            core_en = f"{subj_display} will {adv_str}{verb}"
        elif spec.aspect == Aspect.PRG:
            be = _be_form(subj_display, is_past)
            core_en = f"{subj_display} {be} {adv_str}{_conjugate_ing_en(verb)}"
        elif spec.aspect == Aspect.CNT:
            core_en = f"{subj_display} {adv_str}kept {_conjugate_ing_en(verb)}" if is_past else f"{subj_display} {adv_str}keeps {_conjugate_ing_en(verb)}"
        elif spec.aspect == Aspect.ICP:
            core_en = f"{subj_display} {adv_str}began to {verb}" if is_past else f"{subj_display} {adv_str}begins to {verb}"
        elif spec.aspect == Aspect.CSS:
            core_en = f"{subj_display} {adv_str}stopped {_conjugate_ing_en(verb)}"
        elif spec.aspect == Aspect.HAB:
            v_form = _conjugate_past_en(verb) if is_past else verb
            core_en = f"{subj_display} {adv_str}repeatedly {v_form}"
        elif is_past:
            core_en = f"{subj_display} {adv_str}{_conjugate_past_en(verb)}"
        else:
            if subj_display in ("he/she", "it", "one"):
                v_pres = _conjugate_present_3sg_en(verb)
            else:
                v_pres = verb
            core_en = f"{subj_display} {adv_str}{v_pres}"

        if deg:
            core_en = f"{core_en} ({deg.strip()})"
        if obj:
            core_en = f"{core_en} {obj}"

    if affix_notes:
        core_en = f"{core_en} ({', '.join(affix_notes)})"
    if proper and not use_proper_as_subj:
        core_en = f"{core_en} {proper}"
    if spec.emotion_valence != EmotionValence.NEUTRAL:
        emo_map = {
            EmotionValence.JOY: "joyfully",
            EmotionValence.REGRET: "unfortunately",
            EmotionValence.SURPRISE: "surprisingly",
            EmotionValence.ANGER: "angrily",
            EmotionValence.FEAR: "fearfully",
        }
        core_en = f"{core_en} ({emo_map[spec.emotion_valence]})"

    if prefix_cond:
        core_en = f"{prefix_cond}{core_en}"

    if spec.is_framed:
        purposive_prefix = (
            "in order that "
            if core_en.lower().startswith(("he/she ", "it ", "we ", "they ", "i ", "you ", "one "))
            else "in order to "
        )
        _frame_map = {
            Case.RLT: f"who/which {core_en}",
            Case.DSP: f"which {core_en}",
            Case.THM: f"that {core_en}",
            Case.ABS: f"that {core_en}",
            Case.CMP: f"than {core_en}",
            Case.CON: f"although {core_en}",
            Case.AVR: f"lest {core_en}",
            Case.PUR: f"{purposive_prefix}{core_en}",
            Case.CNR: f"while {core_en}",
            Case.PCV: f"before {core_en}",
            Case.PCR: f"after {core_en}",
            Case.SIT: f"when {core_en}",
            Case.RSL: f"so that {core_en}",
            Case.CVS: f"unless {core_en}",
            Case.RSN: f"because {core_en}",
            Case.EFF: f"because {core_en}",
        }
        return _frame_map.get(spec.case, f"that {core_en}"), True

    if spec.case == Case.CON:
        return f"although {core_en}", True
    if spec.case == Case.RSN:
        return f"because {core_en}", True
    if spec.case == Case.EFF and not is_irg:
        return f"because {core_en}" if is_neg or is_past else core_en, is_neg or is_past
    return core_en, False


def _coordinator_word(item: DecompiledFormative) -> str | None:
    """Return 'or' / 'and' when a formative purely encodes a logical disjunction/conjunction."""
    spec = item.spec
    base = _clean_root_label(item.root_entry)
    if (
        base in ("disjunction", "conjunction")
        and spec.polarity == "POSITIVE"
        and spec.temporal_context == "PRESENT"
        and not spec.referent
        and not spec.object_referent
        and not spec.proper_noun
        and not item.affixes
    ):
        return "or" if base == "disjunction" else "and"
    return None


def _render_natural_english_python(decoded: list[DecompiledFormative]) -> str:
    """Assemble deterministic natural English sentences from decompiled formatives."""
    if not decoded:
        return ""
    if all(_is_number_formative(d.root_entry, d.spec) for d in decoded):
        return " ".join(d.literal_english for d in decoded)

    _space_prefixes = (
        "of ", "with ", "at ", "using ", "in ", "toward ", "from ", "than ",
        "for ", "regarding ", "like ", "as ", "into ", "until ", "before ",
        "after ", "during ", "instead of ", "on behalf of ", "for fear of ",
        "that ", "who/which ", "which ", "in order to ", "in order that ", "so that ", "lest ",
    )
    _chainable_prep_cases = (Case.LOC, Case.INS, Case.COM, Case.ABL, Case.ALL)

    out_parts: list[str] = []
    pending_coord: str | None = None
    prev_item: DecompiledFormative | None = None
    rlt_lead_subj: str | None = None
    rlt_has_deliberate = False
    rlt_has_is = False

    for item in decoded:
        coord = _coordinator_word(item)
        if coord is not None:
            pending_coord = coord
            continue

        clause, is_sub = _render_natural_clause(item)
        is_rlt = item.spec.is_framed and item.spec.case == Case.RLT

        # Reset RLT chain tracking when leaving consecutive RLT clauses
        prev_was_rlt = bool(prev_item and prev_item.spec.is_framed and prev_item.spec.case == Case.RLT)
        if not is_rlt:
            rlt_lead_subj = None
            rlt_has_deliberate = False
            rlt_has_is = False

        if not out_parts:
            prefix = f"{pending_coord.capitalize()} " if pending_coord else ""
            pending_coord = None
            out_parts.append(prefix + clause[0].upper() + clause[1:])
        elif pending_coord is not None:
            coord_word = pending_coord
            pending_coord = None
            prev = out_parts[-1].rstrip(".!?")

            # Collapse parallel predicates like "They are author" + "or" + "They are holder" -> "They are author or holder"
            merged = False
            if prev_item is not None and not is_rlt:
                prev_clause, _ = _render_natural_clause(prev_item)
                prev_subj_m = re.match(r"^((?:I|you|he/she|it|we|they|one)\s+(?:am|are|is|was|were|will be)\s+)(.+)$", prev_clause, re.IGNORECASE)
                cur_subj_m = re.match(r"^((?:I|you|he/she|it|we|they|one)\s+(?:am|are|is|was|were|will be)\s+)(.+)$", clause, re.IGNORECASE)
                if prev_subj_m and cur_subj_m and prev_subj_m.group(1).lower() == cur_subj_m.group(1).lower():
                    out_parts[-1] = f"{prev} {coord_word} {cur_subj_m.group(2)}"
                    merged = True

            if not merged:
                if is_rlt and prev_was_rlt and clause.startswith("who/which "):
                    trimmed = clause[len("who/which "):]
                    for subj_tok in ("he/she ", "it ", "one ", "they ", "we "):
                        if trimmed.lower().startswith(subj_tok):
                            trimmed = trimmed[len(subj_tok):]
                            break
                    if rlt_has_deliberate and trimmed.startswith("deliberately "):
                        trimmed = trimmed[len("deliberately "):]
                    out_parts[-1] = f"{prev} {coord_word} {trimmed}"
                else:
                    out_parts[-1] = f"{prev} {coord_word} {clause}"
        elif is_rlt and prev_was_rlt and clause.startswith("who/which "):
            # Chain consecutive relative clauses cleanly: "who/which one deliberately uses, copies, modifies..."
            prev = out_parts[-1].rstrip(".!?")
            trimmed = clause[len("who/which "):]
            stripped_subj = False
            for subj_tok in ("he/she ", "it ", "one ", "they ", "we ", "I ", "you "):
                if trimmed.lower().startswith(subj_tok.lower()):
                    if rlt_lead_subj is None or subj_tok.strip().lower() in ("it", "one", rlt_lead_subj):
                        trimmed = trimmed[len(subj_tok):]
                        stripped_subj = True
                    break
            if rlt_has_deliberate and trimmed.startswith("deliberately "):
                trimmed = trimmed[len("deliberately "):]
            if rlt_has_is and stripped_subj and trimmed.startswith("is ") and not trimmed.startswith("is not "):
                trimmed = trimmed[len("is "):]
            out_parts[-1] = f"{prev}, {trimmed}"
        elif (
            prev_item is not None
            and item.spec.part_of_speech == PartOfSpeech.NOUN
            and prev_item.spec.part_of_speech == PartOfSpeech.NOUN
            and not item.spec.referent
            and not prev_item.spec.referent
            and item.spec.case == prev_item.spec.case
            and item.spec.case in _chainable_prep_cases
            and is_sub
        ):
            # Merge consecutive same-preposition noun modifiers: "at contract, tort, otherwise"
            prev = out_parts[-1].rstrip(".!?")
            noun_tail = re.sub(r"^(?:at|using|with|from|toward)\s+", "", clause)
            out_parts[-1] = f"{prev}, {noun_tail}"
        elif is_sub:
            prev = out_parts[-1].rstrip(".!?")
            sep = " " if clause.startswith(_space_prefixes) else ", "
            out_parts[-1] = f"{prev}{sep}{clause}"
        elif clause in ("is", "is not", "equals", "does not equal") or out_parts[-1].lower().endswith(("is", "is not", "equals", "does not equal")):
            prev = out_parts[-1].rstrip(".!?")
            out_parts[-1] = f"{prev} {clause}"
        else:
            prev = out_parts[-1]
            if prev.lower().endswith(("is", "is not", "equals", "does not equal")):
                out_parts[-1] = f"{prev} {clause}"
            else:
                if not prev.endswith((".", "!", "?")):
                    out_parts[-1] = f"{prev}."
                out_parts.append(clause[0].upper() + clause[1:])

        if is_rlt and not prev_was_rlt and clause.startswith("who/which "):
            after_rel = clause[len("who/which "):]
            m_subj = re.match(r"^(he/she|it|one|they|we|i|you)\b", after_rel, re.IGNORECASE)
            rlt_lead_subj = m_subj.group(1).lower() if m_subj else None
            rlt_has_deliberate = "deliberately " in after_rel
            rlt_has_is = bool(m_subj and after_rel[len(m_subj.group(1)):].lstrip().startswith("is "))

        prev_item = item

    if out_parts and not out_parts[-1].endswith((".", "!", "?")):
        out_parts[-1] += "."
    return " ".join(out_parts)


def _render_english_clause(
    root_entry: RootEntry,
    spec: Formative,
    affixes: list[DecodedAffix],
) -> str:
    """Build a deterministic literal English clause from decoded morphological slots."""
    base_gloss = root_entry.gloss_en.split("/")[0].strip()

    # Handle official Section 6.4.1 numbers (0..10, 11..99 with TNX, 100) for NOUN/STA only
    if _is_number_formative(root_entry, spec):
        base_num = _NUMBER_WORDS[root_entry.gloss_en.strip().lower()]
        for aff in affixes:
            if aff.abbr == "TNX" and 1 <= aff.degree <= 9:
                base_num += aff.degree * 10
        return str(base_num)

    # Clean multi-numbered dictionary glosses like "1. clock"
    base_clean = re.sub(r"^\d+\.\s*", "", base_gloss).lower()
    if any(a.abbr == "DCD" and a.degree == 1 for a in affixes) and base_clean in ("day", "daytime"):
        return "today"

    subj = _REFERENT_SUBJECT_EN.get(spec.referent, "") if spec.referent else ""
    parts: list[str] = []

    if spec.mood == Mood.SUB:
        parts.append("if")
    elif spec.mood == Mood.ASR:
        parts.append("certainly")
    elif spec.mood == Mood.DUB:
        parts.append("perhaps")

    if spec.evidentiality == Evidentiality.HEARSAY:
        parts.append("reportedly")
    elif spec.evidentiality == Evidentiality.INFERENCE:
        parts.append("apparently")

    if subj:
        parts.append(subj)

    if spec.polarity == "NEGATIVE":
        if spec.temporal_context == "PAST":
            parts.append("didn't" if spec.function == Function.DYN else "wasn't")
        elif spec.temporal_context == "FUTURE":
            parts.append("won't")
        else:
            parts.append("not" if spec.part_of_speech == PartOfSpeech.NOUN else "don't")
    elif spec.temporal_context == "FUTURE":
        parts.append("will")

    if spec.agency_intent == AgencyIntent.ACCIDENTAL:
        parts.append("accidentally")
    elif spec.agency_intent == AgencyIntent.DELIBERATE:
        parts.append("deliberately")
    elif spec.agency_intent == AgencyIntent.FORCED:
        parts.append("was forced to")

    if spec.aspect == Aspect.HAB:
        parts.append("repeatedly")
    elif spec.aspect == Aspect.PRG:
        parts.append("currently")
    elif spec.aspect == Aspect.ICP:
        parts.append("began to")
    elif spec.aspect == Aspect.CNT:
        parts.append("kept")
    elif spec.aspect == Aspect.CSS:
        parts.append("stopped")

    if spec.intensity == "EXTREME":
        parts.append("extremely")
    elif spec.intensity == "HIGH":
        parts.append("very")
    elif spec.intensity == "LOW":
        parts.append("slightly")

    # Add past marker if affirmative past verb
    if spec.temporal_context == "PAST" and spec.polarity == "POSITIVE" and spec.aspect == Aspect.NONE:
        parts.append(f"{base_clean} [past]")
    else:
        parts.append(base_clean)

    if spec.object_referent:
        parts.append(_REFERENT_OBJECT_EN.get(spec.object_referent, spec.object_referent))

    for aff in affixes:
        if aff.abbr in ("FRQ", "TME", "TD1", "TD2", "TNX"):
            short_m = aff.meaning.split(";")[0].split("/")[0].strip()
            parts.append(f"({short_m})")

    if spec.emotion_valence != EmotionValence.NEUTRAL:
        bias_words = {
            EmotionValence.JOY: "[joyfully]",
            EmotionValence.REGRET: "[unfortunately]",
            EmotionValence.SURPRISE: "[surprisingly]",
            EmotionValence.ANGER: "[angrily]",
            EmotionValence.FEAR: "[fearfully]",
        }
        parts.append(bias_words[spec.emotion_valence])

    clause_str = " ".join(p for p in parts if p)
    if spec.illocution == Illocution.IRG:
        if spec.referent == "2m" and any(k in root_entry.gloss_en.lower() for k in ("healthiness", "adequacy")):
            clause_str = f"how are you ({base_clean})?"
        else:
            clause_str = f"{clause_str}?"
    if spec.case == Case.RSN:
        return f"because {clause_str}"
    if spec.case == Case.EFF:
        return f"causing/enabling {clause_str}"
    if spec.case == Case.LOC:
        return f"at/where {clause_str}"
    if spec.case == Case.INS:
        return f"using {clause_str}"
    if spec.proper_noun:
        return f"{clause_str} {spec.proper_noun}"
    return clause_str


def _parse_carrier_pair(adj_tok: str, name_tok: str) -> tuple[str, Case, str] | None:
    """Parse an official New Ithkuil Carrier Adjunct (hl + Vc) + proper noun."""
    cleaned = unicodedata.normalize("NFC", adj_tok.strip().lower())
    if not cleaned.startswith("hl") or len(cleaned) < 3:
        return None
    vc = cleaned[2:]
    if vc not in _VC_REV:
        return None
    case = _VC_REV[vc]
    name = name_tok.strip()
    if not name:
        return None
    return name, case, f"CAR:{name}.{case.value}"


def decompile_formative(
    word: str,
    referent_token: str | None = None,
    object_referent_token: str | None = None,
    bias_token: str | None = None,
    carrier_tokens: tuple[str, str] | None = None,
) -> DecompiledFormative:
    """Deterministically parse a single New Ithkuil formative (plus optional referential & bias)."""
    core, final_v, pos, stress_desc, is_framed = _strip_final_stress(word)

    if not core or core[0] not in _VV_REV:
        raise ValueError(f"Invalid Slot II Vv vowel in '{word}'")
    stem, version = _VV_REV[core[0]]
    rest = core[1:]

    cr, after_cr = _split_leading_consonants(rest)
    if not cr:
        raise ValueError(f"Missing Slot III Cr root in '{word}'")
    root_entry = _lookup_root_by_cr(cr, stem=stem)

    if not after_cr or after_cr[0] not in _VOWELS:
        raise ValueError(f"Missing Slot IV Vr vowel after root '{cr}' in '{word}'")
    vr_char = after_cr[0]
    function = _VR_REV.get(vr_char, Function.STA)
    after_vr = after_cr[1:]

    ca_run, tail = _split_leading_consonants(after_vr)
    ca_key: tuple[Configuration, Perspective, Essence] | None = None
    pre_mood: Mood | None = None
    pre_scope: CaseScope | None = None

    if ca_run in _CA_REV:
        ca_key = _CA_REV[ca_run]
    elif not tail:
        # Handle Ca + Cn fusion when Slot VII and Vn are both empty
        for cn_str in _ALL_CN_STRS:
            if ca_run.endswith(cn_str) and len(ca_run) > len(cn_str):
                cand_ca = ca_run[: -len(cn_str)].rstrip("ë")
                if cand_ca in _CA_REV:
                    ca_key = _CA_REV[cand_ca]
                    pre_mood = _CN_REV.get(cn_str, Mood.FAC)
                    pre_scope = _CASE_SCOPE_REV.get(cn_str, CaseScope.CCN)
                    break

    if ca_key is None:
        raise ValueError(f"Unrecognized Slot VI Ca consonant '{ca_run}' in '{word}'")
    configuration, perspective, essence = ca_key

    if pre_mood is not None:
        affixes: list[DecodedAffix] = []
        aspect = Aspect.NONE
        mood = pre_mood
        case_scope = pre_scope or CaseScope.CCN
    else:
        parsed_tail = _parse_slot_vii_viii(tail, is_framed=is_framed)
        if parsed_tail is None:
            raise ValueError(f"Unable to segment Slots VII-VIII '{tail}' in '{word}'")
        affixes, aspect, mood, case_scope = parsed_tail

    # Slot IX: Vc for framed verbs & nouns; Vk (IRG or Evidentiality) on unframed main verbs
    illocution = Illocution.ASR
    if is_framed:
        evidentiality = Evidentiality.EXPERIENTIAL
        case = _VC_REV.get(final_v, Case.THM)
        slot_ix_label = f"{final_v} (Vc:{case.value}, FRAMED)"
    elif pos == PartOfSpeech.VERB and final_v == "ei":
        illocution = Illocution.IRG
        evidentiality = Evidentiality.EXPERIENTIAL
        case = Case.THM
        slot_ix_label = "ei (Vk:IRG)"
    elif pos == PartOfSpeech.VERB and final_v == "o" and function == Function.DYN:
        evidentiality = Evidentiality.EXPERIENTIAL
        case = Case.ACT
        slot_ix_label = "o (Vc:ACT / Vk:ASSUMED)"
    elif pos == PartOfSpeech.VERB and final_v in _VK_REV:
        evidentiality = _VK_REV[final_v]
        case = Case.THM
        slot_ix_label = f"{final_v} (Vk:{evidentiality.value})"
    else:
        evidentiality = Evidentiality.EXPERIENTIAL
        case = _VC_REV.get(final_v, Case.THM)
        slot_ix_label = f"{final_v} (Vc:{case.value})"

    referent_code: str | None = None
    referent_case = Case.DAT
    referent_gloss: str | None = None
    if referent_token:
        parsed_ref = _parse_referential_token(referent_token)
        if parsed_ref:
            referent_code, referent_case, referent_gloss = parsed_ref

    obj_referent_code: str | None = None
    obj_referent_case = Case.THM
    obj_referent_gloss: str | None = None
    if object_referent_token:
        parsed_obj = _parse_referential_token(object_referent_token)
        if parsed_obj:
            obj_referent_code, obj_referent_case, obj_referent_gloss = parsed_obj

    emotion = EmotionValence.NEUTRAL
    cb_str = ""
    if bias_token:
        cb_clean = bias_token.strip().lower()
        if cb_clean in _CB_REV:
            emotion = _CB_REV[cb_clean]
            cb_str = cb_clean

    proper_noun: str | None = None
    proper_noun_case = Case.THM
    carrier_gloss: str | None = None
    carrier_str = ""
    if carrier_tokens:
        parsed_car = _parse_carrier_pair(carrier_tokens[0], carrier_tokens[1])
        if parsed_car:
            proper_noun, proper_noun_case, carrier_gloss = parsed_car
            carrier_str = f"{carrier_tokens[0]} {proper_noun}"

    agency, intensity, polarity, temporal, extra_affixes = _apply_affixes_to_spec(affixes)
    spec_is_timeless = (
        pos == PartOfSpeech.NOUN
        and function == Function.STA
        and root_entry.gloss_en.strip().lower() in _NUMBER_WORDS
    )
    if spec_is_timeless:
        temporal = "TIMELESS"

    spec = Formative(
        root_concept=root_entry.gloss_en.split("/")[0].strip().lower() if not root_entry.is_neologism else cr,
        part_of_speech=pos,
        configuration=configuration,
        perspective=perspective,
        essence=essence,
        version=version,
        function=function,
        intensity=intensity,  # type: ignore[arg-type]
        polarity=polarity,    # type: ignore[arg-type]
        temporal_context=temporal,  # type: ignore[arg-type]
        agency_intent=agency,
        evidentiality=evidentiality,
        mood=mood,
        illocution=illocution,
        aspect=aspect,
        emotion_valence=emotion,
        case=case,
        extra_affixes=extra_affixes,
        referent=referent_code,  # type: ignore[arg-type]
        referent_case=referent_case,
        object_referent=obj_referent_code,  # type: ignore[arg-type]
        object_referent_case=obj_referent_case,
        proper_noun=proper_noun,
        proper_noun_case=proper_noun_case,
        is_framed=is_framed,
        case_scope=case_scope,
        stem=stem,
        source_token=" ".join(p for p in (referent_token, word, bias_token, object_referent_token, carrier_str) if p),
    )

    vn_str = SLOT_VIII_VN_ASPECT[aspect]
    if is_framed:
        cn_str = "" if (case_scope == CaseScope.CCN and not vn_str) else f"{vn_str}{SLOT_VIII_CASE_SCOPE_CN[case_scope]}"
        slot_viii_key = "Slot VIII (VnCn - Aspect/Case-Scope)"
        slot_viii_val = cn_str or "∅ (CCN elided)"
    else:
        cn_str = "" if (mood == Mood.FAC and not vn_str) else f"{vn_str}{SLOT_VIII_MOOD_CN[mood]}"
        slot_viii_key = "Slot VIII (VnCn - Aspect/Mood)"
        slot_viii_val = cn_str or "∅ (FAC.CCN elided)"

    vxcs_str = "".join(a.form for a in affixes)
    vxcs_notes = [f"{a.abbr}.D{a.degree}:{a.form}" for a in affixes]

    slots = {
        "Slot II (Vv - Stem/Version)": f"{core[0]} (Stem {stem}, {version.value})",
        "Slot III (Cr - Root)": f"{cr} ({root_entry.gloss_en}"
        + (" [neologism]" if root_entry.is_neologism and root_entry.gloss_en != root_entry.cr else (" [unknown root]" if root_entry.is_neologism else ""))
        + ")",
        "Slot IV (Vr - Function)": f"{vr_char} ({function.value})",
        "Slot VI (Ca - Config/Persp/Ess)": f"{ca_run} ({configuration.value}/{perspective.value}/{essence.value})",
        "Slot VII (VxCs - Official Affixes)": f"{vxcs_str} ({', '.join(vxcs_notes)})" if affixes else "∅",
        slot_viii_key: slot_viii_val,
        "Slot IX (Vc/Vk - Case/Validation)": slot_ix_label,
        "Slot X (Cb - Bias)": cb_str or "∅",
    }
    if obj_referent_gloss:
        slots["Object Referential"] = f"{object_referent_token} ({obj_referent_gloss})"
    if carrier_gloss:
        slots["Carrier Adjunct (hl+Vc)"] = f"{carrier_str} ({carrier_gloss})"

    gloss_parts = [
        root_entry.gloss_en.upper(),
        "FRAMED.VERB" if is_framed else pos.value,
        f"{version.value}.{function.value}",
        f"{configuration.value}/{perspective.value}/{essence.value}",
    ]
    if intensity != "NORMAL":
        gloss_parts.append(f"DEG:{intensity}")
    if polarity == "NEGATIVE":
        gloss_parts.append("NEG")
    if not spec_is_timeless and temporal != "TIMELESS":
        gloss_parts.append(f"T:{temporal}")
    if aspect != Aspect.NONE:
        gloss_parts.append(f"ASP:{aspect.value}")
    if agency != AgencyIntent.NEUTRAL:
        gloss_parts.append(agency.value)
    if illocution == Illocution.IRG:
        gloss_parts.append(f"{mood.value}.IRG")
    else:
        gloss_parts.append(f"{mood.value}.{evidentiality.value}")
    gloss_parts.append(case.value)
    if cb_str:
        gloss_parts.append(f"[{emotion.value}]")
    if carrier_gloss:
        gloss_parts.append(carrier_gloss)

    literal_en = _render_english_clause(root_entry, spec, affixes)
    return DecompiledFormative(
        source_phrase=spec.source_token or word,
        root_entry=root_entry,
        spec=spec,
        slots=slots,
        stress=stress_desc,
        gloss="-".join(gloss_parts),
        affixes=affixes,
        referential_gloss=referent_gloss,
        object_referential_gloss=obj_referent_gloss,
        carrier_gloss=carrier_gloss,
        literal_english=literal_en,
    )


@dataclass
class DecompiledSentence:
    input_text: str
    formatives: list[DecompiledFormative]
    literal_english: str
    natural_english: str
    notes: str | None = None


_Z_VALIDATOR_PATH = Path(__file__).resolve().parents[2] / "tools" / "zsnout-validator" / "validate.mjs"

_Z_REFERENT_POSS = {
    "1m": "my",
    "2m": "your",
    "3ma": "his/her",
    "3mi": "its",
    "1p": "our",
    "2p": "your (plural)",
    "3pa": "their",
    "3ob": "the other's",
    "3rdp": "the former's",
}

_Z_ILLOCUTION_HINT = {
    "ADM": "Watch out / Beware",
    "DIR": "Please / Must",
    "DEC": "Declared",
    "IRG": "Question",
    "HOR": "Let/Should",
    "CNJ": "If only",
    "OPT": "Hopefully",
}


def _clean_z_quoted_gloss(text: str) -> str:
    """Shorten taxonomic parentheticals like 'fox (genus Vulpes...)' -> 'fox'."""
    no_paren = re.sub(r"\s*\([^)]*\)", "", text).strip()
    primary = no_paren.split(";")[0].split("/")[0].strip()
    return primary or text.strip()


def _decompile_sentence_via_zsnout(text: str) -> list[DecompiledFormative] | None:
    """Fallback parser via bundled @zsnout/ithkuil for official Slot I w/y shortcuts, Type-2 affixes, & adjuncts."""
    if not (
        shutil.which("node")
        and _Z_VALIDATOR_PATH.is_file()
        and (_Z_VALIDATOR_PATH.parent / "node_modules" / "@zsnout" / "ithkuil").exists()
    ):
        return None

    proc = subprocess.run(
        ["node", str(_Z_VALIDATOR_PATH), "--parse", text.strip()],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )
    if proc.returncode != 0:
        return None

    payload = json.loads(proc.stdout)
    words = payload.get("words") or []
    if not words or not payload.get("ok"):
        bad = [w.get("word") for w in words if not w.get("ok")]
        if bad:
            raise ValueError(
                f"Invalid New Ithkuil (Ithkuil IV) word(s) {bad} — could not parse in Python or @zsnout/ithkuil."
            )
        return None

    results: list[DecompiledFormative] = []
    idx = 0
    while idx < len(words):
        w = words[idx]
        word_str = w["word"]
        p = w.get("parsed") or {}
        gloss_short = w.get("gloss") or word_str
        gloss_full = w.get("glossFull") or gloss_short

        # Handle standalone referentials (e.g. 'sai' = 2m-POS -> 'your')
        if p.get("referents"):
            ref_raw = str(p["referents"][0]).split(":")[0]
            case_code = str(p.get("case") or "THM")
            case_enum = Case(case_code) if case_code in {c.value for c in Case} else Case.THM
            if case_enum == Case.POS and ref_raw in _Z_REFERENT_POSS:
                lit = _Z_REFERENT_POSS[ref_raw]
            else:
                lit = _REFERENT_SUBJECT_EN.get(ref_raw, ref_raw)
            spec = Formative(
                root_concept="referent",
                part_of_speech=PartOfSpeech.NOUN,
                function=Function.STA,
                case=case_enum,
                referent=ref_raw if ref_raw in _REFERENT_SUBJECT_EN else None,
                source_token=word_str,
            )
            results.append(
                DecompiledFormative(
                    source_phrase=word_str,
                    root_entry=RootEntry(cr="-", gloss_en=lit, gloss_id=lit),
                    spec=spec,
                    slots={
                        "Parser": "@zsnout/ithkuil (Personal Referential)",
                        "Referents": ", ".join(p["referents"]),
                        "Case": case_enum.value,
                    },
                    stress="referential",
                    gloss=gloss_short,
                    affixes=[],
                    referential_gloss=gloss_short,
                    literal_english=lit,
                )
            )
            idx += 1
            continue

        # Carrier pair (hl+Vc <Name>)
        if w.get("kind") == "CAR" and idx + 1 < len(words) and words[idx + 1].get("kind") == "PROPER_NOUN":
            name_tok = words[idx + 1]["word"]
            results.append(
                DecompiledFormative(
                    source_phrase=f"{word_str} {name_tok}",
                    root_entry=RootEntry(cr="s", gloss_en=name_tok, gloss_id=name_tok),
                    spec=Formative(root_concept="name", proper_noun=name_tok, source_token=f"{word_str} {name_tok}"),
                    slots={"Carrier": f"{word_str} {name_tok}"},
                    stress="carrier",
                    gloss=f"CAR:{name_tok}",
                    literal_english=name_tok,
                )
            )
            idx += 2
            continue

        # Standard / Shortcut Formative (UNF/C, UNF/K, FRM)
        m_root = re.search(r"“([^”]+)”", gloss_short)
        raw_root_gloss = m_root.group(1) if m_root else (p.get("root") or word_str)
        clean_root = _clean_z_quoted_gloss(raw_root_gloss)

        aff_quotes = re.findall(r"‘([^’]+)’", gloss_short)
        raw_affs = (p.get("slotVAffixes") or []) + (p.get("slotVIIAffixes") or [])
        decoded_affs: list[DecodedAffix] = []
        aff_phrases: list[str] = []
        for a_idx, a_obj in enumerate(raw_affs):
            cs = str(a_obj.get("cs") or "aff")
            deg = int(a_obj.get("degree") or 1)
            meaning = aff_quotes[a_idx] if a_idx < len(aff_quotes) else cs
            short_aff = _clean_z_quoted_gloss(meaning.replace("[affirmation contrary to suggestion otherwise]", "").strip())
            aff_phrases.append(short_aff)
            decoded_affs.append(DecodedAffix(abbr=cs.upper(), cs=cs, degree=deg, form=cs, meaning=meaning))

        ca = p.get("ca") or {}
        essence = Essence.RPV if ca.get("essence") == "RPV" else Essence.NRM
        case_str = str(p.get("case") or "THM")
        case_enum = Case(case_str) if case_str in {c.value for c in Case} else Case.THM
        vk_code = str(p.get("illocutionValidation") or "")
        is_verb = p.get("type") == "UNF/K"
        pos_enum = PartOfSpeech.VERB if is_verb else PartOfSpeech.NOUN
        illoc = Illocution.IRG if vk_code == "IRG" else Illocution.ASR

        stem_num = int(p.get("stem") or 1)
        version_enum = Version.CPT if p.get("version") == "CPT" else Version.PRC
        cr_code = str(p.get("root") or word_str[:3])

        spec = Formative(
            root_concept=clean_root,
            part_of_speech=pos_enum,
            essence=essence,
            version=version_enum,
            function=Function.DYN if is_verb else Function.STA,
            illocution=illoc,
            case=case_enum,
            stem=max(0, min(3, stem_num)),
            source_token=word_str,
        )

        # Build concise literal English phrase from root + affixes + illocution/essence
        lit_parts: list[str] = []
        if vk_code in _Z_ILLOCUTION_HINT:
            lit_parts.append(f"[{_Z_ILLOCUTION_HINT[vk_code]}]")
        if essence == Essence.RPV:
            lit_parts.append("(representative/imagined)")
        lit_parts.extend(aff_phrases)
        lit_parts.append(clean_root)
        lit_str = " ".join(lit_parts)

        slots: dict[str, str] = {
            "Parser": "@zsnout/ithkuil (Full Official Grammar)",
            "Type / Shortcut": f"{p.get('type') or 'WORD'}" + (f" (Shortcut {p['shortcut']})" if p.get("shortcut") else ""),
            "Slot II (Stem/Version)": f"Stem {stem_num}, {version_enum.value}",
            "Slot III (Cr - Root)": f"{cr_code} ({raw_root_gloss})",
        }
        if ca:
            slots["Slot VI (Ca)"] = ", ".join(f"{k}={v}" for k, v in ca.items())
        if decoded_affs:
            slots["Affixes (Slots V/VII)"] = ", ".join(f"{a.cs}:{a.degree} ({_clean_z_quoted_gloss(a.meaning)})" for a in decoded_affs)
        if vk_code:
            slots["Slot IX (Vk)"] = vk_code
        else:
            slots["Slot IX (Vc)"] = case_enum.value

        results.append(
            DecompiledFormative(
                source_phrase=word_str,
                root_entry=RootEntry(cr=cr_code, gloss_en=raw_root_gloss, gloss_id=raw_root_gloss),
                spec=spec,
                slots=slots,
                stress=f"@zsnout ({p.get('type') or 'WORD'})",
                gloss=gloss_full,
                affixes=decoded_affs,
                literal_english=lit_str,
            )
        )
        idx += 1

    return results


def _render_zsnout_natural_english(decoded: list[DecompiledFormative]) -> str:
    """Produce readable deterministic English from @zsnout/ithkuil-parsed formatives."""
    chunks: list[str] = []
    i = 0
    while i < len(decoded):
        cur = decoded[i]
        # Attach post-posed possessive referential ("fork" + "your" -> "your fork")
        if (
            i + 1 < len(decoded)
            and decoded[i + 1].root_entry.cr == "-"
            and decoded[i + 1].spec.case == Case.POS
            and cur.root_entry.cr != "-"
        ):
            chunks.append(f"{decoded[i + 1].literal_english} {cur.literal_english}")
            i += 2
            continue
        chunks.append(cur.literal_english)
        i += 1
    out = "; ".join(chunks)
    if out:
        out = out[0].upper() + out[1:] + "."
    return out


def decompile_sentence(text: str, llm_parser: Any | None = None) -> DecompiledSentence:
    """Decompile a New Ithkuil sentence/phrase into slots, literal English, and optional fluent English."""
    if any(ch in text for ch in ("\u02c9", "\u02c7", "\u02cb")):
        raise ValueError(
            "Input appears to be Ithkuil 2011 (Ithkuil III) containing tone diacritics (e.g. 'ˉ'); "
            "this translator only supports New Ithkuil (Ithkuil IV)."
        )

    raw_tokens = [t.strip(".,!?;:\"'") for t in text.strip().split() if t.strip(".,!?;:\"'")]
    if not raw_tokens:
        raise ValueError("Input New Ithkuil text must not be empty")

    decoded: list[DecompiledFormative] = []
    used_zsnout_fallback = False
    try:
        idx = 0
        while idx < len(raw_tokens):
            ref_tok: str | None = None
            obj_ref_tok: str | None = None

            if (
                idx + 2 < len(raw_tokens)
                and _parse_referential_token(raw_tokens[idx]) is not None
                and _parse_referential_token(raw_tokens[idx + 1]) is not None
            ):
                ref_tok = raw_tokens[idx]
                obj_ref_tok = raw_tokens[idx + 1]
                idx += 2
            elif idx + 1 < len(raw_tokens) and _parse_referential_token(raw_tokens[idx]) is not None:
                ref_tok = raw_tokens[idx]
                idx += 1

            word_tok = raw_tokens[idx]
            idx += 1

            bias_tok: str | None = None
            if idx < len(raw_tokens) and raw_tokens[idx].lower() in _CB_REV:
                bias_tok = raw_tokens[idx]
                idx += 1

            if not obj_ref_tok and idx < len(raw_tokens) and _parse_referential_token(raw_tokens[idx]) is not None:
                is_last = (idx + 1 == len(raw_tokens))
                is_followed_by_carrier = (idx + 1 < len(raw_tokens) and raw_tokens[idx + 1].lower().startswith("hl"))
                is_followed_by_next_subject = (idx + 2 < len(raw_tokens) and _parse_referential_token(raw_tokens[idx + 1]) is not None)
                if is_last or is_followed_by_carrier or is_followed_by_next_subject:
                    obj_ref_tok = raw_tokens[idx]
                    idx += 1

            carrier_pair: tuple[str, str] | None = None
            if idx + 1 < len(raw_tokens) and _parse_carrier_pair(raw_tokens[idx], raw_tokens[idx + 1]) is not None:
                carrier_pair = (raw_tokens[idx], raw_tokens[idx + 1])
                idx += 2

            decoded.append(
                decompile_formative(
                    word_tok,
                    referent_token=ref_tok,
                    object_referent_token=obj_ref_tok,
                    bias_token=bias_tok,
                    carrier_tokens=carrier_pair,
                )
            )
    except ValueError as py_exc:
        fallback_decoded = _decompile_sentence_via_zsnout(text)
        if not fallback_decoded:
            raise py_exc
        decoded = fallback_decoded
        used_zsnout_fallback = True

    literal = "; ".join(d.literal_english for d in decoded)
    natural = _render_zsnout_natural_english(decoded) if used_zsnout_fallback else _render_natural_english_python(decoded)
    notes: str | None = (
        "Parsed via bundled @zsnout/ithkuil (Slot I shortcuts/extended grammar)"
        if used_zsnout_fallback
        else "Deterministic rule-based New Ithkuil -> English synthesis"
    )

    # Optional fluent English realization only when an explicit LLM parser is passed
    if llm_parser is not None and hasattr(llm_parser, "_chat_json"):
        payload = [
            {
                "ithkuil": d.source_phrase,
                "root": d.root_entry.gloss_en,
                "pos": d.spec.part_of_speech.value,
                "function": d.spec.function.value,
                "version": d.spec.version.value,
                "temporal": d.spec.temporal_context,
                "aspect": d.spec.aspect.value,
                "polarity": d.spec.polarity,
                "agency": d.spec.agency_intent.value,
                "evidentiality": d.spec.evidentiality.value,
                "mood": d.spec.mood.value,
                "illocution": d.spec.illocution.value,
                "case": d.spec.case.value,
                "referent": d.referential_gloss,
                "bias": d.spec.emotion_valence.value,
                "affixes": [{"abbr": a.abbr, "degree": a.degree, "meaning": a.meaning} for a in d.affixes],
                "literal_draft": d.literal_english,
            }
            for d in decoded
        ]
        try:
            res = llm_parser._chat_json(
                _REVERSE_ENGLISH_SYSTEM_PROMPT,
                json.dumps({"formatives": payload}, ensure_ascii=False),
            )
            if isinstance(res, dict) and res.get("english"):
                natural = str(res["english"]).strip()
                notes = res.get("notes")
        except Exception as exc:  # noqa: BLE001
            notes = f"LLM realization skipped ({exc}); using deterministic literal translation"

    return DecompiledSentence(
        input_text=text.strip(),
        formatives=decoded,
        literal_english=literal,
        natural_english=natural,
        notes=notes,
    )
