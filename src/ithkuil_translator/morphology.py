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

from dataclasses import dataclass, replace

from .ca import build_ca, vr_affix
from .categories import resolve_semantic
from .lexicon import RootEntry, lookup_affix, lookup_root
from .register import register_adjuncts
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

# Slot VIII (Cn): Official Case-Scope consonants for framed verbs & nouns (Pattern 1)
SLOT_VIII_CASE_SCOPE_CN: dict[CaseScope, str] = {
    CaseScope.CCN: "h",
    CaseScope.CCA: "hl",
    CaseScope.CCS: "hr",
    CaseScope.CCQ: "hm",
    CaseScope.CCP: "hn",
    CaseScope.CCV: "hň",
}

# Slot IX (Vk): Validation vowels for unframed main verbs (Evidentiality)
SLOT_IX_VK_EVIDENTIALITY: dict[Evidentiality, str] = {
    Evidentiality.EXPERIENTIAL: "a",  # Observational
    Evidentiality.INFERENCE: "e",     # Inferential
    Evidentiality.HEARSAY: "u",       # Reportative
    Evidentiality.ASSUMED: "o",       # Intuitive
}

# Slot IX (Vc): Official New Ithkuil 68 Case vowels (Sec. 4.2-4.9) + legacy aliases
SLOT_IX_VC: dict[Case, str] = {
    # Group 1: Transrelative (Sec. 4.2)
    Case.THM: "a",
    Case.INS: "ä",
    Case.ABS: "e",
    Case.AFF: "i",
    Case.STM: "ëi",
    Case.EFF: "ö",
    Case.ERG: "o",
    Case.DAT: "ü",
    Case.IND: "u",
    Case.ACT: "o",   # Backward-compatible Ergative/Actant alias

    # Group 2: Appositive (Sec. 4.3)
    Case.POS: "ai",
    Case.PRP: "au",
    Case.GEN: "ei",
    Case.ATT: "eu",
    Case.PDC: "ëu",
    Case.ITP: "ou",
    Case.OGN: "oi",
    Case.IDP: "iu",
    Case.PAR: "ui",

    # Group 3: Associative (Sec. 4.4)
    Case.APL: "ia",
    Case.PUR: "ie",
    Case.TRA: "io",
    Case.DFR: "iö",
    Case.CRS: "eë",
    Case.TSP: "uö",
    Case.CMM: "uo",
    Case.CMP: "ue",
    Case.CSD: "ua",

    # Group 4: Adverbial (Sec. 4.5)
    Case.FUN: "ao",
    Case.TFM: "aö",
    Case.CLA: "eo",
    Case.RSL: "eö",
    Case.CSM: "oë",
    Case.CON: "öe",
    Case.AVR: "oe",
    Case.CVS: "öa",
    Case.SIT: "oa",

    # Group 5: Relational (Sec. 4.6)
    Case.PRN: "a'a",
    Case.DSP: "ä'ä",
    Case.COR: "e'e",
    Case.CPS: "i'i",
    Case.COM: "ë'i",
    Case.UTL: "ö'ö",
    Case.PRD: "o'o",
    Case.RLT: "u'u",

    # Group 6: Affinitive (Sec. 4.7)
    Case.ATV: "a'i",  # Official 4.7.1 ACT (Activative)
    Case.ASI: "a'u",
    Case.ESS: "e'i",
    Case.TRM: "e'u",
    Case.SEL: "ë'u",
    Case.CFM: "o'u",
    Case.DEP: "o'i",
    Case.VOC: "u'i",

    # Group 7: Spatial (Sec. 4.8)
    Case.LOC: "i'a",
    Case.ATD: "i'e",
    Case.ALL: "i'o",
    Case.ABL: "i'ö",
    Case.ORI: "e'ë",
    Case.IRL: "u'ö",
    Case.INV: "u'o",
    Case.NAV: "u'a",

    # Group 8: Temporal (Sec. 4.9)
    Case.CNR: "a'o",
    Case.ASS: "a'ö",
    Case.PER: "e'o",
    Case.PRO: "e'ö",
    Case.PCV: "o'ë",
    Case.PCR: "ö'e",
    Case.ELP: "o'e",
    Case.PLM: "o'a",

    # Legacy alias
    Case.RSN: "ea",
}

# Slot X (Cb): Official New Ithkuil IV Bias consonantal suffixes (verified vs @zsnout/ithkuil)
SLOT_X_BIAS: dict[EmotionValence, str] = {
    EmotionValence.NEUTRAL: "",
    EmotionValence.SURPRISE: "kll",  # RAC (Reactive: Wow! / Amazing!)
    EmotionValence.REGRET: "mřř",    # DES (Desperative: I'm sorry/afraid...)
    EmotionValence.ANGER: "pšš",     # IDG (Indignative: How dare...!?)
    EmotionValence.JOY: "gzz",       # EUH (Euphoric: What bliss!)
    EmotionValence.FEAR: "llč",      # TRP (Trepidative: Oh, no! [fear])
}

# Personal Referentials (Official New Ithkuil C1 consonantal roots + Switch-Reference Obv/Rdp)
REFERENT_C1: dict[str, tuple[str, str]] = {
    "1m": ("l", "1m (I/me)"),
    "2m": ("s", "2m (you)"),
    "2p": ("n", "2p (you all)"),
    "3ma": ("m", "3ma (he/she)"),
    "3pa": ("ň", "3pa (they/them)"),
    "3mi": ("z", "3mi (it)"),
    "3pi": ("ż", "3pi (those things)"),
    "3mx": ("c", "3mx (mixed 3rd party)"),
    "1p": ("lň", "1p (we/us)"),
    "3ob": ("ll", "Obv (other 3rd party)"),
    "3rdp": ("th", "Rdp (resumptive/earlier referent)"),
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
    register_initial: str | None = None
    register_final: str | None = None

    @property
    def full_phrase(self) -> str:
        parts = []
        if self.register_initial:
            parts.append(self.register_initial)
        if self.referential:
            parts.append(self.referential.word)
        parts.append(self.word)
        if self.object_referential:
            parts.append(self.object_referential.word)
        if self.carrier:
            parts.append(self.carrier.word)
        if self.register_final:
            parts.append(self.register_final)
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
        sem = resolve_semantic(part)
        if sem is not None:
            _cs, _deg, _label = sem
            _vx = _TYPE1_DEGREE_VOWELS[_deg]
            affixes.append(f"{_vx}{_cs}")
            notes.append(f"{_label}:{_vx}{_cs}")
            continue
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


_FALLING_DIPHTHONGS = {"ai", "ei", "ëi", "oi", "ui", "au", "eu", "ëu", "ou", "iu"}


def _find_syllable_spans(word: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans for each phonological syllable nucleus in an NFC word."""
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(word)
    while i < n:
        if word[i] in _VOWELS:
            if i + 1 < n and word[i : i + 2] in _FALLING_DIPHTHONGS:
                spans.append((i, i + 2))
                i += 2
            else:
                spans.append((i, i + 1))
                i += 1
        else:
            i += 1
    return spans


def _stress_nucleus(nuc: str) -> str:
    """Apply official Sec. 1.3.1 stress diacritic (acute, or circumflex for diaeresis vowels)."""
    stress_single = {
        "a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú",
        "ä": "â", "ë": "ê", "ö": "ô", "ü": "û",
    }
    if len(nuc) == 2 and nuc in _FALLING_DIPHTHONGS:
        return f"{nuc[0]}{stress_single.get(nuc[1], nuc[1])}"
    return stress_single.get(nuc, nuc)


def _apply_stress_marker(
    core: str,
    final_v: str,
    pos: PartOfSpeech,
    is_framed: bool = False,
) -> tuple[str, str]:
    """Penultimate (NOUN), Ultimate (unframed VERB), or Antepenultimate (framed VERB)."""
    joined = _join_phonotactic(core, final_v)
    if pos == PartOfSpeech.NOUN:
        return joined, "penultimate (NOUN)"

    spans = _find_syllable_spans(joined)
    if not spans:
        return joined, "ultimate (VERB)"

    if is_framed and len(spans) >= 3:
        s, e = spans[-3]
        stressed = _stress_nucleus(joined[s:e])
        return f"{joined[:s]}{stressed}{joined[e:]}", "antepenultimate (FRAMED VERB)"

    s, e = spans[-1]
    stressed = _stress_nucleus(joined[s:e])
    return f"{joined[:s]}{stressed}{joined[e:]}", "ultimate (VERB)"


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


def _apply_register(compiled: list[CompiledFormative], register) -> list[CompiledFormative]:
    """Attach the official Register adjuncts to the first/last compiled clause.

    Registers are phrase-level, so the initial adjunct goes before the first
    clause and the final adjunct after the last one. NRR is unmarked, which
    leaves the compiled output untouched.
    """
    initial, final = register_adjuncts(register)
    if not compiled or (initial is None and final is None):
        return compiled
    if len(compiled) == 1:
        compiled[0] = replace(compiled[0], register_initial=initial, register_final=final)
    else:
        compiled[0] = replace(compiled[0], register_initial=initial)
        compiled[-1] = replace(compiled[-1], register_final=final)
    return compiled


class MorphologicalCompiler:
    """Deterministic official New Ithkuil (Ithkuil IV) compiler from Formative / TranslationPlan."""

    def compile_formative(self, spec: Formative) -> CompiledFormative:
        root_entry = lookup_root(spec.root_concept)
        referential = _compile_referential(spec.referent, spec.referent_case)
        object_referential = _compile_referential(spec.object_referent, spec.object_referent_case)
        carrier = _compile_carrier(spec.proper_noun, spec.proper_noun_case)

        effective_stem = root_entry.stem if (spec.stem == 1 and root_entry.stem in (1, 2, 3)) else spec.stem
        vv = SLOT_II_VV[(effective_stem, spec.version)]
        cr = root_entry.cr
        # Slot IV VR sits immediately after Cr; the RPS context switches to its
        # alternate form when the preceding sound is -y- (i-forms) / -w- (u-forms).
        _preceding = (vv + cr)[-1:] or None
        vr = vr_affix(spec.function, spec.specification, spec.context, preceding=_preceding)
        ca = build_ca(spec.configuration, spec.affiliation, spec.extension, spec.perspective, spec.essence)
        vxcs, vxcs_notes = _build_slot_vii(spec)

        vn = SLOT_VIII_VN_ASPECT[spec.aspect]
        is_framed_verb = spec.part_of_speech == PartOfSpeech.VERB and (
            spec.is_framed
            or (spec.illocution != Illocution.IRG and spec.case not in (Case.THM, Case.ACT, Case.ERG))
        )
        # Official New Ithkuil rule: `h` (FAC/CCN) is elided when `Vn` is empty.
        # When Cn is non-default (Mood!=FAC or CaseScope!=CCN) and Aspect==NONE,
        # Slot VIII must use default Series-1 Valence Vn='a' (MNO) so Cn never takes epenthetic 'ë'.
        vn_for_cn = vn or "a"
        if is_framed_verb:
            if spec.case_scope == CaseScope.CCN and not vn:
                cn = ""
            else:
                cn = f"{vn_for_cn}{SLOT_VIII_CASE_SCOPE_CN[spec.case_scope]}"
        elif spec.mood == Mood.FAC and not vn:
            cn = ""
        else:
            cn = f"{vn_for_cn}{SLOT_VIII_MOOD_CN[spec.mood]}"

        if is_framed_verb:
            slot_ix = SLOT_IX_VC[spec.case]
            slot_ix_label = f"{slot_ix} (Vc:{spec.case.value}, FRAMED)"
        elif spec.part_of_speech == PartOfSpeech.VERB and spec.illocution == Illocution.IRG:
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

        word_main, stress_desc = _apply_stress_marker(
            core,
            slot_ix,
            spec.part_of_speech,
            is_framed=is_framed_verb,
        )
        full_word = f"{word_main} {cb}".strip() if cb else word_main

        slot_viii_key = "Slot VIII (VnCn - Aspect/Case-Scope)" if is_framed_verb else "Slot VIII (VnCn - Aspect/Mood)"
        slot_viii_empty = "∅ (CCN elided)" if is_framed_verb else "∅ (FAC.CCN elided)"

        slots = {
            "Slot II (Vv - Stem/Version)": vv,
            "Slot III (Cr - Root)": f"{cr} ({root_entry.gloss_en}"
            + (" [neologism]" if root_entry.is_neologism else "")
            + ")",
            "Slot IV (Vr - Function)": vr,
            "Slot VI (Ca - Config/Persp/Ess)": ca,
            "Slot VII (VxCs - Official Affixes)": f"{vxcs} ({', '.join(vxcs_notes)})" if vxcs else "∅",
            slot_viii_key: cn or slot_viii_empty,
            "Slot IX (Vc/Vk - Case/Validation)": slot_ix_label,
            "Slot X (Cb - Bias)": cb or "∅",
        }
        if object_referential:
            slots["Object Referential"] = f"{object_referential.word} ({object_referential.gloss})"
        if carrier:
            slots["Carrier Adjunct (hl+Vc)"] = f"{carrier.word} ({carrier.gloss})"

        gloss_parts = [
            root_entry.gloss_en.upper(),
            "FRAMED.VERB" if is_framed_verb else spec.part_of_speech.value,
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
        compiled = [self.compile_formative(clause) for clause in plan.clauses]
        return _apply_register(compiled, plan.register_mode)

    def compile_sentence(self, sentence: SentenceSpec) -> list[CompiledFormative]:
        compiled = [self.compile_formative(f) for f in sentence.formatives]
        return _apply_register(compiled, sentence.register_mode)
