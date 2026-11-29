"""Pydantic data schemas (contract between the Semantic Parser and Morphological Compiler)."""

from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PartOfSpeech(str, Enum):
    NOUN = "NOUN"
    VERB = "VERB"


class Configuration(str, Enum):
    # 20 official New Ithkuil configurations (Plexity x Separability x Similarity)
    UPX = "UPX"  # Uniplex
    DPX = "DPX"  # Duplex
    MSS = "MSS"  # Multiplex / similar / separate
    DSS = "DSS"  # Duplex / similar / separate
    MSC = "MSC"  # Multiplex / similar / connected
    DSC = "DSC"  # Duplex / similar / connected
    MSF = "MSF"  # Multiplex / similar / fused
    DSF = "DSF"  # Duplex / similar / fused
    MDS = "MDS"  # Multiplex / dissimilar / separate
    DDS = "DDS"  # Duplex / dissimilar / separate
    MDC = "MDC"  # Multiplex / dissimilar / connected
    DDC = "DDC"  # Duplex / dissimilar / connected
    MDF = "MDF"  # Multiplex / dissimilar / fused
    DDF = "DDF"  # Duplex / dissimilar / fused
    MFS = "MFS"  # Multiplex / fuzzy / separate
    DFS = "DFS"  # Duplex / fuzzy / separate
    MFC = "MFC"  # Multiplex / fuzzy / connected
    DFC = "DFC"  # Duplex / fuzzy / connected
    MFF = "MFF"  # Multiplex / fuzzy / fused
    DFF = "DFF"  # Duplex / fuzzy / fused


class Perspective(str, Enum):
    M = "M"  # Monadic
    G = "G"  # Agglomerative
    N = "N"  # Nomic
    A = "A"  # Abstract


class Essence(str, Enum):
    NRM = "NRM"  # Real / Normal
    RPV = "RPV"  # Hypothetical / Imaginary (Representative)


class Affiliation(str, Enum):
    CSL = "CSL"  # Consolidative
    ASO = "ASO"  # Associative
    COA = "COA"  # Coalescent
    VAR = "VAR"  # Variative


class Extension(str, Enum):
    DEL = "DEL"  # Delimitive
    PRX = "PRX"  # Proximal
    ICP = "ICP"  # Inceptive
    ATV = "ATV"  # Attenuative
    GRA = "GRA"  # Graduative
    DPL = "DPL"  # Depletive


class Context(str, Enum):
    EXS = "EXS"  # Existential
    FNC = "FNC"  # Functional
    RPS = "RPS"  # Representational
    AMG = "AMG"  # Amalgamative


class Specification(str, Enum):
    BSC = "BSC"  # Basic
    CTE = "CTE"  # Contential
    CSV = "CSV"  # Constitutive
    OBJ = "OBJ"  # Objective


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
    # Group 1: Transrelative Cases (Sec. 4.2)
    THM = "THM"  # Thematic (Content)
    INS = "INS"  # Instrumental (Tool/Means)
    ABS = "ABS"  # Absolutive (Patient/Target)
    AFF = "AFF"  # Affective (Experiencer)
    STM = "STM"  # Stimulative (Stimulus)
    EFF = "EFF"  # Effectuative (Enabler/Cause)
    ERG = "ERG"  # Ergative (Agent/Force)
    DAT = "DAT"  # Dative (Recipient)
    IND = "IND"  # Inducive (Agent+Patient)
    ACT = "ACT"  # Actant (Backward-compatible alias for ERG)

    # Group 2: Appositive Cases (Sec. 4.3)
    POS = "POS"  # Possessive (Alienable possession)
    PRP = "PRP"  # Proprietive (Owner/Possessor)
    GEN = "GEN"  # Genitive (Inalienable possession)
    ATT = "ATT"  # Attributive (Attribute/Characteristic)
    PDC = "PDC"  # Productive (Creator/Author)
    ITP = "ITP"  # Interpretative (Subjective viewpoint)
    OGN = "OGN"  # Originative (Source/Origin)
    IDP = "IDP"  # Interdependent (Mutual coordination)
    PAR = "PAR"  # Partitive (Quantitative part/whole)

    # Group 3: Associative Cases (Sec. 4.4)
    APL = "APL"  # Applicative (Purpose/Use of)
    PUR = "PUR"  # Purposive (Intended for / in order to)
    TRA = "TRA"  # Transmissive (Passed on to)
    DFR = "DFR"  # Deferential (In deference to / on behalf of)
    CRS = "CRS"  # Contrastive (Rather than / instead of)
    TSP = "TSP"  # Transpositive (In exchange for)
    CMM = "CMM"  # Commutative (In place of)
    CMP = "CMP"  # Comparative (Compared to / more...than)
    CSD = "CSD"  # Considerative (According to / in view of)

    # Group 4: Adverbial Cases (Sec. 4.5)
    FUN = "FUN"  # Functive (Manner / -ly)
    TFM = "TFM"  # Transformative (Outcome / turning into)
    CLA = "CLA"  # Classificative (Sorted/classified as)
    RSL = "RSL"  # Resultative (As a result of)
    CSM = "CSM"  # Consumptive (Consuming / using up)
    CON = "CON"  # Concessive (Although / despite)
    AVR = "AVR"  # Aversive (For fear of / lest)
    CVS = "CVS"  # Conversive (Unless / except for)
    SIT = "SIT"  # Situative (In the context/situation of)

    # Group 5: Relational Cases (Sec. 4.6)
    PRN = "PRN"  # Pertinential (Concerning / regarding / about)
    DSP = "DSP"  # Descriptive (Characterized by / adjectival clause)
    COR = "COR"  # Correlative (Correlated with)
    CPS = "CPS"  # Compositive (Composed/made of)
    COM = "COM"  # Comitative (Accompanying / together with)
    UTL = "UTL"  # Utilitative (In the process of using)
    PRD = "PRD"  # Predicative (Based/predicated upon)
    RLT = "RLT"  # Relative (Constituting a relative clause: who/which)

    # Group 6: Affinitive Cases (Sec. 4.7)
    ATV = "ATV"  # Official Activative (Sec. 4.7.1: modal experiencer want/can/need)
    ASI = "ASI"  # Assimilative (Like / as if / resembling)
    ESS = "ESS"  # Essive (In the capacity/role of)
    TRM = "TRM"  # Terminative (Goal / endpoint / until)
    SEL = "SEL"  # Selective (Every recurring interval)
    CFM = "CFM"  # Conformative (Pursuant to / according to)
    DEP = "DEP"  # Dependent (Depending on / if)
    VOC = "VOC"  # Vocative (Direct address)

    # Group 7: Spatial Cases (Sec. 4.8)
    LOC = "LOC"  # Locative (Location: at/in/on)
    ATD = "ATD"  # Attendant (In the presence of)
    ALL = "ALL"  # Allative (Toward / to)
    ABL = "ABL"  # Ablative (Away from / out of)
    ORI = "ORI"  # Orientative (Facing / oriented toward)
    IRL = "IRL"  # Interrelative (Relative spatial position)
    INV = "INV"  # Intrative (Between / among)
    NAV = "NAV"  # Navigative (Along / via / trajectory)

    # Group 8: Temporal Cases (Sec. 4.9)
    CNR = "CNR"  # Concursive (While / during / at the time of)
    ASS = "ASS"  # Assessive (Per / at intervals of)
    PER = "PER"  # Periodic (During the period of)
    PRO = "PRO"  # Prolapsive (For the duration of)
    PCV = "PCV"  # Precursive (Before)
    PCR = "PCR"  # Postcursive (After)
    ELP = "ELP"  # Elapsive (Ago / time elapsed)
    PLM = "PLM"  # Prolimitive (By / before deadline)

    # Legacy alias retained for backward compatibility
    RSN = "RSN"  # Reason (Motive/Trigger)


class CaseScope(str, Enum):
    CCN = "CCN"  # Natural (default, h elided if Vn empty)
    CCA = "CCA"  # Antecedent head (hl)
    CCS = "CCS"  # Subaltern (hr)
    CCQ = "CCQ"  # Qualifier (hm)
    CCP = "CCP"  # Precedent (hn)
    CCV = "CCV"  # Successive (hň)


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
ReferentType = Literal["1m", "2m", "3ma", "3mi", "1p", "2p", "3pa", "3ob", "3rdp", "3pi", "3mx"]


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
    affiliation: Affiliation = Field(default=Affiliation.CSL)
    extension: Extension = Field(default=Extension.DEL)
    context: Context = Field(default=Context.EXS)
    specification: Specification = Field(default=Specification.BSC)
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
        description="Case Vc for the Carrier Adjunct (e.g. THM='a', ACT='o', DAT='ü', LOC='i\\'a')",
    )
    is_framed: bool = Field(
        default=False,
        description="True if verbal formative is subordinated inside a Case-Frame (antepenultimate stress + Vc)",
    )
    case_scope: CaseScope = Field(
        default=CaseScope.CCN,
        description="Slot VIII Case-Scope (CCN/CCA/CCS/CCQ/CCP/CCV) for framed verbs or nouns",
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

    @field_validator("case_scope", mode="before")
    @classmethod
    def coerce_case_scope(cls, v):
        if v is None or (isinstance(v, str) and v.strip().upper() in ("", "NONE", "NULL")):
            return CaseScope.CCN.value
        if isinstance(v, str):
            v_upper = v.strip().upper()
            if v_upper in {cs.value for cs in CaseScope}:
                return v_upper
            return CaseScope.CCN.value
        return v

    @field_validator("is_framed", mode="before")
    @classmethod
    def coerce_is_framed(cls, v):
        if v is None:
            return False
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "framed")
        return bool(v)

    @field_validator("referent", "object_referent", mode="before")
    @classmethod
    def normalize_referent_code(cls, v):
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")):
            return None
        if isinstance(v, str):
            low = v.strip().lower()
            aliases = {
                "obv": "3ob",
                "obviative": "3ob",
                "3m2": "3ob",
                "rdp": "3rdp",
                "resumptive": "3rdp",
                "mx": "3mx",
                "ma": "3ma",
                "mi": "3mi",
                "pa": "3pa",
                "pi": "3pi",
            }
            return aliases.get(low, low)
        return v


# Backward-compatibility alias
FormativeSpec = Formative


class Register(str, Enum):
    """New Ithkuil Register (Chapter 8.3): mode of personal communication.

    The default NRR value is unmarked; every other value is shown by an
    initial Register adjunct (before the clause) and an optional counterpart
    final adjunct (after the clause).
    """

    NRR = "NRR"  # Narrative (default register, unmarked)
    DSV = "DSV"  # Discursive (direct speech)
    PNT = "PNT"  # Parenthetical (parenthetical aside)
    SPF = "SPF"  # Specificative (proper name of preceding referent)
    EXM = "EXM"  # Exemplificative (for example, ...)
    CGT = "CGT"  # Cogitant (silent / subjective thoughts)
    END = "END"  # Carrier-end (end of term/phrase governed by carrier)


class TranslationPlan(BaseModel):
    """Wrapper containing decomposed clause formatives and discourse notes."""

    model_config = ConfigDict(populate_by_name=True)

    clauses: list[Formative] = Field(..., min_length=1)
    register_mode: Register = Field(
        default=Register.NRR,
        alias="register",
        description="Register of the whole plan (NRR default = unmarked). Stored as "
        "register_mode so the field name does not shadow BaseModel.register.",
    )
    discourse_notes: Optional[str] = Field(default=None)
    modern_vocabulary: dict[str, dict[str, str]] = Field(
        default_factory=dict,
        description="Optional new modern/technical concepts added by the AI: {concept: {'en': ..., 'id': ...}}",
    )

    @field_validator("modern_vocabulary", mode="before")
    @classmethod
    def coerce_modern_vocabulary(cls, v):
        if not v or not isinstance(v, dict):
            return {}
        normalized: dict[str, dict[str, str]] = {}
        for k, val in v.items():
            key = str(k).strip().lower()
            if not key:
                continue
            if isinstance(val, str):
                normalized[key] = {"en": val.strip(), "id": val.strip()}
            elif isinstance(val, dict):
                en_val = str(val.get("en") or val.get("gloss_en") or key).strip()
                id_val = str(val.get("id") or val.get("gloss_id") or en_val).strip()
                normalized[key] = {"en": en_val, "id": id_val}
        return normalized


class SentenceSpec(BaseModel):
    """Semantic representation of a multi-clause sentence (backward compatibility)."""

    model_config = ConfigDict(populate_by_name=True)

    original_text: str = Field(..., min_length=1)
    formatives: list[Formative] = Field(..., min_length=1)
    register_mode: Register = Field(
        default=Register.NRR,
        alias="register",
        description="Register of the sentence (NRR default = unmarked)",
    )
    notes: Optional[str] = Field(default=None)
