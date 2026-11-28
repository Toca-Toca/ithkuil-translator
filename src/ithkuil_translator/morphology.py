"""Module 2: Official New Ithkuil (Ithkuil IV) Rule-Based Morphological Compiler.

Uses official New Ithkuil tables (ithkuil.net & data/affixes.json):
- Slot II (Vv): Stem (0..3) + Version (PRC/CPT)
- Slot III (Cr): Official consonantal roots (2,366 roots in data/roots.json)
- Slot IV (Vr): Function (STA/DYN) + Specification (BSC default)
- Slot VI (Ca): Configuration + Perspective + Essence (official tļ/ř/h forms)
- Slot VII (VxCs): Official Type-1 Degree 1..9 affixes (Vx + Cs) + extra_affixes from affixes.json
- Slot VIII (VnCn): Aspect (Vn) + Mood/Case-Scope (Cn) with official `h` elision when Vn is empty
- Slot IX (Vc/Vk): 13 official Cases (Series 1 & Appositive/Locative) or Validation (Vk)
- Slot X (Stress + Cb): Penultimate (NOUN) vs Ultimate (VERB) + official Bias suffixes
- Phonotactic validator: prevents consonant clusters >= 4 and vowel hiatus across slot boundaries
"""

from __future__ import annotations

from dataclasses import dataclass

from .lexicon import RootEntry, lookup_affix, lookup_root
from .schemas import (
    AgencyIntent,
    Aspect,
    Case,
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
    SentenceSpec,
    TranslationPlan,
    Version,
)

# Slot II (Vv): (Stem 0..3, Version) -> Official New Ithkuil Vv vowels
SLOT_II_VV: dict[tuple[int, Version], str] = {
    (0, Version.PRC): "o",
    (0, Version.CPT): "ö",
    (1, Version.PRC): "a",
    (1, Version.CPT): "ä",
    (2, Version.PRC): "e",
    (2, Version.CPT): "i",
    (3, Version.PRC): "u",
    (3, Version.CPT): "ü",
}

# Slot IV (Vr): Function (STA/DYN) under Specification=BSC, Context=EXS
SLOT_IV_VR: dict[Function, str] = {
    Function.STA: "a",
    Function.DYN: "u",
}

# Slot VI (Ca): Official New Ithkuil Ca (Configuration + Perspective + Essence)
_CA_TABLE: dict[tuple[Configuration, Perspective, Essence], str] = {
    (Configuration.UPX, Perspective.M, Essence.NRM): "l",
    (Configuration.UPX, Perspective.M, Essence.RPV): "tļ",
    (Configuration.UPX, Perspective.G, Essence.NRM): "r",
    (Configuration.UPX, Perspective.G, Essence.RPV): "ř",
    (Configuration.UPX, Perspective.N, Essence.NRM): "w",
    (Configuration.UPX, Perspective.N, Essence.RPV): "h",
    (Configuration.DPX, Perspective.M, Essence.NRM): "s",
    (Configuration.DPX, Perspective.M, Essence.RPV): "stļ",
    (Configuration.DPX, Perspective.G, Essence.NRM): "sr",
    (Configuration.DPX, Perspective.G, Essence.RPV): "sř",
    (Configuration.DPX, Perspective.N, Essence.NRM): "sw",
    (Configuration.DPX, Perspective.N, Essence.RPV): "sh",
    (Configuration.MSS, Perspective.M, Essence.NRM): "t",
    (Configuration.MSS, Perspective.M, Essence.RPV): "ttļ",
    (Configuration.MSS, Perspective.G, Essence.NRM): "tr",
    (Configuration.MSS, Perspective.G, Essence.RPV): "tř",
    (Configuration.MSS, Perspective.N, Essence.NRM): "tw",
    (Configuration.MSS, Perspective.N, Essence.RPV): "th",
}

# Slot VII (VxCs): Official Type-1 Degree Vowels + Official Cs from affixes.json
SLOT_VII_AGENCY: dict[AgencyIntent, tuple[str, str]] = {
    AgencyIntent.NEUTRAL: ("", ""),
    AgencyIntent.ACCIDENTAL: ("arj", "DLB.D1:arj"),
    AgencyIntent.DELIBERATE: ("urj", "DLB.D9:urj"),
    AgencyIntent.FORCED: ("aňd", "CNS/FRC:aňd"),
}
SLOT_VII_INTENSITY: dict[str, tuple[str, str]] = {
    "LOW": ("eţm", "ITY.D3:eţm"),
    "NORMAL": ("", ""),
    "HIGH": ("oţm", "ITY.D7:oţm"),
    "EXTREME": ("üţm", "ITY.D8:üţm"),
}
SLOT_VII_POLARITY: dict[str, tuple[str, str]] = {
    "POSITIVE": ("", ""),
    "NEGATIVE": ("ör", "NEG.D6:ör"),
}
SLOT_VII_TEMPORAL: dict[str, tuple[str, str]] = {
    "PAST": ("äkt", "TPP.D2:äkt"),
    "PRESENT": ("", ""),
    "FUTURE": ("ükt", "TPP.D8:ükt"),
    "TIMELESS": ("", ""),
}

# Slot VIII (Vn): Official Aspect vowels
SLOT_VIII_VN_ASPECT: dict[Aspect, str] = {
    Aspect.NONE: "",
    Aspect.RTR: "a",
    Aspect.PRS: "i",
    Aspect.HAB: "u",
    Aspect.PRG: "e",
    Aspect.ICP: "ä",
    Aspect.CNT: "o",
    Aspect.CSS: "ü",
}

# Slot VIII (Cn): Official Mood consonants under Natural Case-Scope (CCN)
SLOT_VIII_MOOD_CN: dict[Mood, str] = {
    Mood.FAC: "h",
    Mood.SUB: "hl",
    Mood.ASR: "hr",
    Mood.DUB: "hm",
}

# Slot IX (Vk): Validation vowels for unframed main verbs (Evidentiality)
SLOT_IX_VK_EVIDENTIALITY: dict[Evidentiality, str] = {
    Evidentiality.EXPERIENTIAL: "a",  # Observational
    Evidentiality.INFERENCE: "e",     # Inferential
    Evidentiality.HEARSAY: "u",       # Reportative
    Evidentiality.ASSUMED: "o",       # Intuitive
}

# Slot IX (Vc): Official New Ithkuil Case vowels (Transrelative + Appositive/Locative)
SLOT_IX_VC: dict[Case, str] = {
    Case.THM: "a",
    Case.INS: "ä",
    Case.ABS: "e",
    Case.AFF: "i",
    Case.EFF: "ö",
    Case.ERG: "o",
    Case.ACT: "o",   # Alias Ergative
    Case.DAT: "ü",
    Case.POS: "ai",
    Case.PRP: "au",
    Case.COM: "eu",
    Case.LOC: "ia",
    Case.RSN: "ea",
    Case.CON: "oe",
}

# Slot X (Cb): Official Bias consonantal suffixes
SLOT_X_BIAS: dict[EmotionValence, str] = {
    EmotionValence.NEUTRAL: "",
    EmotionValence.SURPRISE: "kšš",
    EmotionValence.REGRET: "mmh",
    EmotionValence.ANGER: "řř",
    EmotionValence.JOY: "llh",
    EmotionValence.FEAR: "žž",
}

# Personal Referentials (Official New Ithkuil C1 consonantal roots)
REFERENT_C1: dict[str, tuple[str, str]] = {
    "1m": ("l", "1m (I/me)"),
    "2m": ("c", "2m (you)"),
    "3ma": ("m", "3ma (he/she)"),
    "3mi": ("r", "3mi (it)"),
    "1p": ("d", "1p (we/us)"),
    "2p": ("z", "2p (you all)"),
    "3pa": ("n", "3pa (they/them)"),
}

_VOWELS = set("aeiouäëöüâêîôû")


def _join_phonotactic(left: str, right: str) -> str:
    """Join two morphological segments while preserving New Ithkuil phonotactics.

    1. Avoid vowel hiatus across slot boundaries using glottal stop `'`.
    2. Avoid consonant clusters >= 4 or identical geminates across boundaries with epenthetic `ë`.
    """
    if not left:
        return right
    if not right:
        return left

    last_is_v = left[-1] in _VOWELS
    first_is_v = right[0] in _VOWELS

    if last_is_v and first_is_v:
        return f"{left}'{right}"

    if not last_is_v and not first_is_v:
        # Count boundary consonant cluster length
        tail_c = 0
        for ch in reversed(left):
            if ch in _VOWELS or ch == "'":
                break
            tail_c += 1
        head_c = 0
        for ch in right:
            if ch in _VOWELS or ch == "'":
                break
            head_c += 1
        if left[-1] == right[0] or (tail_c + head_c) >= 4:
            return f"{left}ë{right}"

    return f"{left}{right}"


@dataclass(frozen=True)
class CompiledReferential:
    word: str
    referent: str
    case: Case
    gloss: str


@dataclass(frozen=True)
class CompiledCarrierAdjunct:
    word: str
    proper_noun: str
    case: Case
    gloss: str


@dataclass(frozen=True)
class CompiledFormative:
    word: str
    root_entry: RootEntry
    slots: dict[str, str]
    stress: str
    gloss: str
    spec: Formative
    referential: CompiledReferential | None = None
    object_referential: CompiledReferential | None = None
    carrier: CompiledCarrierAdjunct | None = None

    @property
    def full_phrase(self) -> str:
        parts = []
        if self.referential:
            parts.append(self.referential.word)
        parts.append(self.word)
        if self.object_referential:
            parts.append(self.object_referential.word)
        if self.carrier:
            parts.append(self.carrier.word)
        return " ".join(parts)


_TYPE1_DEGREE_VOWELS: dict[int, str] = {
    1: "a", 2: "ä", 3: "e", 4: "i", 5: "ëi", 6: "ö", 7: "o", 8: "ü", 9: "u",
}


def _build_slot_vii(spec: Formative) -> tuple[str, list[str]]:
    affixes: list[str] = []
    notes: list[str] = []

    for form, label in (
        SLOT_VII_AGENCY[spec.agency_intent],
        SLOT_VII_INTENSITY[spec.intensity],
        SLOT_VII_POLARITY[spec.polarity],
        SLOT_VII_TEMPORAL[spec.temporal_context],
    ):
        if form:
            affixes.append(form)
            notes.append(label)

    for raw_aff in spec.extra_affixes:
        part = raw_aff.strip()
        deg = 1
        if ":" in part:
            code_part, deg_part = part.split(":", 1)
            part = code_part.strip()
            deg_str = deg_part.strip().upper().lstrip("D")
            if deg_str.isdigit() and 1 <= int(deg_str) <= 9:
                deg = int(deg_str)
        resolved = lookup_affix(part)
        if resolved:
            cs, label = resolved
            vx = _TYPE1_DEGREE_VOWELS[deg]
            affixes.append(f"{vx}{cs}")
            notes.append(f"{label}.D{deg}:{vx}{cs}")

    return "".join(affixes), notes


def _apply_stress_marker(core: str, final_v: str, pos: PartOfSpeech) -> tuple[str, str]:
    """Penultimate stress for NOUN, Ultimate stress (acute accent) for VERB."""
    joined = _join_phonotactic(core, final_v)
    if pos == PartOfSpeech.NOUN:
        return joined, "penultimate (NOUN)"

    # Mark final vowel with an acute accent for ultimate stress
    acute_map = {
        "a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú",
        "ä": "ä́", "ö": "ö́", "ü": "ǘ",
        "ia": "iá", "ea": "eá", "ai": "aí", "au": "aú", "eu": "eú", "ei": "eí",
    }
    prefix = joined[:-len(final_v)]
    stressed_v = acute_map.get(final_v, final_v)
    return f"{prefix}{stressed_v}", "ultimate (VERB)"


def _compile_referential(referent: str | None, case: Case) -> CompiledReferential | None:
    if not referent or referent not in REFERENT_C1:
        return None
    c1, desc = REFERENT_C1[referent]
    vc = SLOT_IX_VC[case]
    return CompiledReferential(
        word=f"{c1}{vc}",
        referent=referent,
        case=case,
        gloss=f"REF:{desc}.{case.value}",
    )


def _compile_carrier(proper_noun: str | None, case: Case) -> CompiledCarrierAdjunct | None:
    if not proper_noun or not proper_noun.strip():
        return None
    cleaned = proper_noun.strip()
    vc = SLOT_IX_VC[case]
    return CompiledCarrierAdjunct(
        word=f"hl{vc} {cleaned}",
        proper_noun=cleaned,
        case=case,
        gloss=f"CAR:{cleaned}.{case.value}",
    )


class MorphologicalCompiler:
    """Deterministic official New Ithkuil (Ithkuil IV) compiler from Formative / TranslationPlan."""

    def compile_formative(self, spec: Formative) -> CompiledFormative:
        root_entry = lookup_root(spec.root_concept)
        referential = _compile_referential(spec.referent, spec.referent_case)
        object_referential = _compile_referential(spec.object_referent, spec.object_referent_case)
        carrier = _compile_carrier(spec.proper_noun, spec.proper_noun_case)

        vv = SLOT_II_VV[(spec.stem, spec.version)]
        cr = root_entry.cr
        vr = SLOT_IV_VR[spec.function]
        ca = _CA_TABLE[(spec.configuration, spec.perspective, spec.essence)]
        vxcs, vxcs_notes = _build_slot_vii(spec)

        vn = SLOT_VIII_VN_ASPECT[spec.aspect]
        # Official New Ithkuil rule: `h` (FAC.CCN) is elided when `Vn` is empty
        if spec.mood == Mood.FAC and not vn:
            cn = ""
        else:
            cn = f"{vn}{SLOT_VIII_MOOD_CN[spec.mood]}"

        if spec.part_of_speech == PartOfSpeech.VERB and spec.illocution == Illocution.IRG:
            slot_ix = "ei"
            slot_ix_label = "ei (Vk:IRG)"
        elif spec.part_of_speech == PartOfSpeech.VERB and spec.case == Case.THM:
            slot_ix = SLOT_IX_VK_EVIDENTIALITY[spec.evidentiality]
            slot_ix_label = f"{slot_ix} (Vk:{spec.evidentiality.value})"
        else:
            slot_ix = SLOT_IX_VC[spec.case]
            slot_ix_label = f"{slot_ix} (Vc:{spec.case.value})"

        cb = SLOT_X_BIAS[spec.emotion_valence]

        # Assemble segments using phonotactic boundary joiner
        core = f"{vv}{cr}{vr}{ca}"
        if vxcs:
            core = _join_phonotactic(core, vxcs)
        if cn:
            core = _join_phonotactic(core, cn)

        word_main, stress_desc = _apply_stress_marker(core, slot_ix, spec.part_of_speech)
        full_word = f"{word_main} {cb}".strip() if cb else word_main

        slots = {
            "Slot II (Vv - Stem/Version)": vv,
            "Slot III (Cr - Root)": f"{cr} ({root_entry.gloss_en}"
            + (" [neologism]" if root_entry.is_neologism else "")
            + ")",
            "Slot IV (Vr - Function)": vr,
            "Slot VI (Ca - Config/Persp/Ess)": ca,
            "Slot VII (VxCs - Official Affixes)": f"{vxcs} ({', '.join(vxcs_notes)})" if vxcs else "∅",
            "Slot VIII (VnCn - Aspect/Mood)": cn or "∅ (FAC.CCN elided)",
            "Slot IX (Vc/Vk - Case/Validation)": slot_ix_label,
            "Slot X (Cb - Bias)": cb or "∅",
        }
        if object_referential:
            slots["Object Referential"] = f"{object_referential.word} ({object_referential.gloss})"
        if carrier:
            slots["Carrier Adjunct (hl+Vc)"] = f"{carrier.word} ({carrier.gloss})"

        gloss_parts = [
            root_entry.gloss_en.upper(),
            spec.part_of_speech.value,
            f"{spec.version.value}.{spec.function.value}",
            f"{spec.configuration.value}/{spec.perspective.value}/{spec.essence.value}",
        ]
        if spec.intensity != "NORMAL":
            gloss_parts.append(f"DEG:{spec.intensity}")
        if spec.polarity == "NEGATIVE":
            gloss_parts.append("NEG")
        if spec.temporal_context != "TIMELESS":
            gloss_parts.append(f"T:{spec.temporal_context}")
        if spec.aspect != Aspect.NONE:
            gloss_parts.append(f"ASP:{spec.aspect.value}")
        if spec.agency_intent != AgencyIntent.NEUTRAL:
            gloss_parts.append(spec.agency_intent.value)
        if spec.illocution == Illocution.IRG:
            gloss_parts.append(f"{spec.mood.value}.IRG")
        else:
            gloss_parts.append(f"{spec.mood.value}.{spec.evidentiality.value}")
        gloss_parts.append(spec.case.value)
        if cb:
            gloss_parts.append(f"[{emotion_val}]" if False else f"[{spec.emotion_valence.value}]")
        if carrier:
            gloss_parts.append(carrier.gloss)

        return CompiledFormative(
            word=full_word,
            root_entry=root_entry,
            slots=slots,
            stress=stress_desc,
            gloss="-".join(gloss_parts),
            spec=spec,
            referential=referential,
            object_referential=object_referential,
            carrier=carrier,
        )

    def compile_plan(self, plan: TranslationPlan) -> list[CompiledFormative]:
        return [self.compile_formative(clause) for clause in plan.clauses]

    def compile_sentence(self, sentence: SentenceSpec) -> list[CompiledFormative]:
        return [self.compile_formative(f) for f in sentence.formatives]
