"""Pydantic data schemas (contract between the Semantic Parser and Morphological Compiler)."""

from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class PartOfSpeech(str, Enum):
    NOUN = "NOUN"
    VERB = "VERB"


class Configuration(str, Enum):
    UPX = "UPX"  # Single entity (Uniplex)
    DPX = "DPX"  # Pair (Duplex)
    MSS = "MSS"  # Group/mass (Multiplex)


class Perspective(str, Enum):
    M = "M"  # Monadic / Specific
    G = "G"  # Generic / General
    N = "N"  # Nomic / Natural law


class Essence(str, Enum):
    NRM = "NRM"  # Real / Normal
    RPV = "RPV"  # Hypothetical / Imaginary (Representative)


class Version(str, Enum):
    PRC = "PRC"  # Processual / Ongoing
    CPT = "CPT"  # Completive / Accomplished


class Function(str, Enum):
    STA = "STA"  # Static / State
    DYN = "DYN"  # Dynamic / Action


class AgencyIntent(str, Enum):
    DELIBERATE = "DELIBERATE"  # Intentional
    ACCIDENTAL = "ACCIDENTAL"  # Unintentional
    FORCED = "FORCED"          # Compelled
    NEUTRAL = "NEUTRAL"        # Neutral / natural or emotional state


class Evidentiality(str, Enum):
    EXPERIENTIAL = "EXPERIENTIAL"  # Direct observation/experience
    HEARSAY = "HEARSAY"            # Reported / secondhand
    INFERENCE = "INFERENCE"        # Inferred / deduced
    ASSUMED = "ASSUMED"            # General assumption


class Mood(str, Enum):
    FAC = "FAC"  # Factual
    SUB = "SUB"  # Subjunctive
    ASR = "ASR"  # Assumptive / Assertive
    DUB = "DUB"  # Dubitative


class Illocution(str, Enum):
    ASR = "ASR"  # Assertive (takes Validation Vk)
    IRG = "IRG"  # Interrogative / Question (Vk = ei / eí)


class EmotionValence(str, Enum):
    NEUTRAL = "NEUTRAL"
    SURPRISE = "SURPRISE"
    REGRET = "REGRET"
    ANGER = "ANGER"
    JOY = "JOY"
    FEAR = "FEAR"


class Case(str, Enum):
    THM = "THM"  # Thematic (Content)
    INS = "INS"  # Instrumental (Tool/Means)
    ABS = "ABS"  # Absolutive (Patient)
    AFF = "AFF"  # Affective (Experiencer)
    EFF = "EFF"  # Effectuative (Enabler/Cause)
    ERG = "ERG"  # Ergative (Agent/Force)
    ACT = "ACT"  # Actant (alias for ERG)
    DAT = "DAT"  # Dative (Recipient)
    POS = "POS"  # Possessive (Alienable possession)
    PRP = "PRP"  # Proprietive (Permanent ownership)
    COM = "COM"  # Comitative (Accompaniment)
    LOC = "LOC"  # Locative (Location)
    RSN = "RSN"  # Reason (Motive/Trigger)
    CON = "CON"  # Concessive (Although/Despite)


class Aspect(str, Enum):
    NONE = "NONE"
    RTR = "RTR"  # Retrospective (has done)
    PRS = "PRS"  # Prospective (about to)
    HAB = "HAB"  # Habitual (repeatedly/usually)
    PRG = "PRG"  # Progressive (currently doing)
    ICP = "ICP"  # Inceptive (begin to)
    CNT = "CNT"  # Continuative (keep doing / prolonged)
    CSS = "CSS"  # Cessative (stop/cease)


IntensityLevel = Literal["LOW", "NORMAL", "HIGH", "EXTREME"]
PolarityType = Literal["POSITIVE", "NEGATIVE"]
TemporalContextType = Literal["PAST", "PRESENT", "FUTURE", "TIMELESS"]
ReferentType = Literal["1m", "2m", "3ma", "3mi", "1p", "2p", "3pa"]


class Formative(BaseModel):
    """Semantic specification of a single primary word (Formative) in New Ithkuil (Ithkuil IV)."""

    root_concept: str = Field(
        ...,
        min_length=1,
        description="Single base English lemma, e.g. 'hunger', 'eat', 'break'",
    )
    part_of_speech: PartOfSpeech = Field(default=PartOfSpeech.VERB)
    configuration: Configuration = Field(default=Configuration.UPX)
    perspective: Perspective = Field(default=Perspective.M)
    essence: Essence = Field(default=Essence.NRM)
    version: Version = Field(default=Version.PRC)
    function: Function = Field(default=Function.DYN)
    intensity: IntensityLevel = Field(default="NORMAL")
    polarity: PolarityType = Field(default="POSITIVE")
    temporal_context: TemporalContextType = Field(default="PRESENT")
    agency_intent: AgencyIntent = Field(default=AgencyIntent.NEUTRAL)
    evidentiality: Evidentiality = Field(default=Evidentiality.EXPERIENTIAL)
    mood: Mood = Field(default=Mood.FAC)
    illocution: Illocution = Field(default=Illocution.ASR)
    aspect: Aspect = Field(default=Aspect.NONE)
    emotion_valence: EmotionValence = Field(default=EmotionValence.NEUTRAL)
    case: Case = Field(default=Case.THM)
    extra_affixes: list[str] = Field(
        default_factory=list,
        description="Additional official affix codes (abbr/cs) from affixes.json, e.g. ['FRQ:D7', 'TME:D7']",
    )
    referent: Optional[ReferentType] = Field(
        default=None,
        description="Personal referent (Ithkuil IV Referential): 1m (I/me), 2m (you), 3ma (he/she), 3mi (it), 1p (we/us), 2p (you all), 3pa (they)",
    )
    referent_case: Case = Field(
        default=Case.DAT,
        description="Case for the Referential (e.g. DAT/THM for experiencer, ACT for agent)",
    )
    object_referent: Optional[ReferentType] = Field(
        default=None,
        description="Object personal referent for transitive clauses (e.g. '2m' in 'I hate you')",
    )
    object_referent_case: Case = Field(
        default=Case.THM,
        description="Case for the Object Referential (e.g. THM for theme/patient, ACT for agent/undergoer)",
    )
    proper_noun: Optional[str] = Field(
        default=None,
        description="Proper name or foreign word framed via official Carrier Adjunct (hl + Vc), e.g. 'Yanto', 'Tacco'",
    )
    proper_noun_case: Case = Field(
        default=Case.THM,
        description="Case Vc for the Carrier Adjunct (e.g. THM='a', ACT='o', DAT='ü', LOC='ia')",
    )
    stem: int = Field(default=1, ge=1, le=3, description="Root stem (1, 2, or 3)")
    source_token: Optional[str] = Field(
        default=None,
        description="Source English clause or phrase (optional)",
    )

    @field_validator("root_concept")
    @classmethod
    def normalize_root_concept(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("root_concept must not be empty")
        # Keep the primary lemma if an LLM returns multiple words
        return cleaned.split()[0]

    @field_validator("emotion_valence", mode="before")
    @classmethod
    def normalize_emotion_valence(cls, v):
        if isinstance(v, str):
            upper = v.strip().upper()
            valid = {e.value for e in EmotionValence}
            if upper in valid:
                return upper
            if upper in ("POSITIVE", "NEGATIVE", "NONE", "NULL", ""):
                return EmotionValence.NEUTRAL.value
        return v

    @field_validator("aspect", mode="before")
    @classmethod
    def normalize_aspect(cls, v):
        if v is None:
            return Aspect.NONE.value
        if isinstance(v, str):
            upper = v.strip().upper()
            valid = {e.value for e in Aspect}
            if upper in valid:
                return upper
            # LLMs occasionally put Version 'CPT'/'PRC' or null-like strings into aspect
            if upper in ("CPT", "PRC", "NULL", ""):
                return Aspect.NONE.value
        return v

    @field_validator("extra_affixes", mode="before")
    @classmethod
    def normalize_extra_affixes(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned or cleaned.upper() in ("NONE", "NULL"):
                return []
            return [part.strip() for part in cleaned.split(",") if part.strip()]
        return v

    @field_validator("referent_case", "object_referent_case", "proper_noun_case", mode="before")
    @classmethod
    def coerce_case(cls, v, info):
        if v is None or (isinstance(v, str) and v.strip().upper() in ("", "NONE", "NULL")):
            if info.field_name == "referent_case":
                return Case.DAT.value
            return Case.THM.value
        if isinstance(v, str):
            v_upper = v.strip().upper()
            valid = {c.value for c in Case}
            if v_upper in valid:
                return v_upper
        return v


# Backward-compatibility alias
FormativeSpec = Formative


class TranslationPlan(BaseModel):
    """Wrapper containing decomposed clause formatives and discourse notes."""

    clauses: list[Formative] = Field(..., min_length=1)
    discourse_notes: Optional[str] = Field(default=None)


class SentenceSpec(BaseModel):
    """Semantic representation of a multi-clause sentence (backward compatibility)."""

    original_text: str = Field(..., min_length=1)
    formatives: list[Formative] = Field(..., min_length=1)
    notes: Optional[str] = Field(default=None)
