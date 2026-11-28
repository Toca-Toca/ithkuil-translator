"""Module 1: English Semantic Parser (llama.cpp / Ollama + Pydantic TranslationPlan).

Provides three backends:
1. LlamaCppSemanticParser: default backend using local llama.cpp (llama-server.exe + GGUF).
2. SemanticParser: Ollama client (e.g., qwen2.5:7b).
3. OfflineHeuristicParser: deterministic rule-based English parser for offline testing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

import ollama
from pydantic import ValidationError

from .lexicon import CONCEPT_ALIASES, ROOT_LEXICON, lookup_root, register_modern_concept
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

SYSTEM_PROMPT_PLAN = """You are a Semantic Parser for New Ithkuil (Ithkuil IV).
Your job is NOT to write Ithkuil words, but to decompose an English sentence into a structured `TranslationPlan` JSON containing a list of clauses/predicates (`clauses`).

REQUIRED JSON SCHEMA:
{
  "clauses": [
    {
      "source_token": "string (the exact English clause/phrase)",
      "root_concept": "string (STRICTLY ONE base English lemma, e.g. 'hunger', 'eat', 'drop', 'break', 'regret', 'reject', 'caution', 'rescue', 'understand')",
      "part_of_speech": "VERB | NOUN",
      "configuration": "UPX | DPX | MSS",
      "perspective": "M | G | N",
      "essence": "NRM | RPV",
      "version": "PRC | CPT",
      "function": "STA | DYN",
      "intensity": "LOW | NORMAL | HIGH | EXTREME",
      "polarity": "POSITIVE | NEGATIVE",
      "temporal_context": "PAST | PRESENT | FUTURE | TIMELESS",
      "agency_intent": "NEUTRAL | ACCIDENTAL | DELIBERATE | FORCED",
      "evidentiality": "EXPERIENTIAL | HEARSAY | INFERENCE | ASSUMED",
      "mood": "FAC | SUB | ASR | DUB",
      "illocution": "ASR | IRG",
      "aspect": "NONE | RTR | PRS | HAB | PRG | ICP | CNT | CSS",
      "emotion_valence": "NEUTRAL | SURPRISE | REGRET | ANGER | JOY | FEAR",
      "case": "THM | INS | ABS | AFF | STM | EFF | ERG | ACT | DAT | IND | POS | PRP | GEN | ATT | PDC | ITP | OGN | IDP | PAR | APL | PUR | TRA | DFR | CRS | TSP | CMM | CMP | CSD | FUN | TFM | CLA | RSL | CSM | CON | AVR | CVS | SIT | PRN | DSP | COR | CPS | COM | UTL | PRD | RLT | ATV | ASI | ESS | TRM | SEL | CFM | DEP | VOC | LOC | ATD | ALL | ABL | ORI | IRL | INV | NAV | CNR | ASS | PER | PRO | PCV | PCR | ELP | PLM | RSN",
      "is_framed": "boolean (true ONLY if this VERB formative is a subordinate/relative/complement Case-Frame)",
      "case_scope": "CCN | CCA | CCS | CCQ | CCP | CCV (use CCN by default)",
      "extra_affixes": ["optional official Cs/abbr codes with optional :D1..D9, e.g. 'TME:D7' (late), 'FRQ:D7' (frequently), 'SWR:D1' (nearest referent), 'SWR:D5' (first referent)"],
      "referent": "1m | 2m | 3ma | 3mi | 1p | 2p | 3pa | 3ob | 3rdp | 3pi | 3mx | null (subject/agent/experiencer; use 3ob for secondary/obviative 3rd party)",
      "referent_case": "DAT | THM | ACT | ERG | EFF | LOC | RLT",
      "object_referent": "1m | 2m | 3ma | 3mi | 1p | 2p | 3pa | 3ob | 3rdp | 3pi | 3mx | null (direct object/theme, e.g. '2m' in 'I hate you', '3ob' for secondary person)",
      "object_referent_case": "THM | ACT | ERG | ABS | DAT",
      "proper_noun": "string or null (person/place/foreign proper name in the clause, e.g. 'Yanto', 'Tacco', 'Clara')",
      "proper_noun_case": "THM | ACT | ERG | DAT | LOC | ABS | INS | COM"
    }
  ],
  "discourse_notes": "string or null",
  "modern_vocabulary": {
    "optional_new_term": {"en": "concise English gloss", "id": "arti singkat bahasa Indonesia"}
  }
}

STRICT RULES:
1. CLAUSE DECOMPOSITION: Split compound sentences into separate items in `clauses` for each predicate/event.
   Example: "I am extremely hungry because I didn't eat yesterday" MUST produce 2 items:
   - Clause 1: root_concept="hunger", function="STA", intensity="EXTREME", polarity="POSITIVE", temporal_context="PRESENT", agency_intent="NEUTRAL", evidentiality="EXPERIENTIAL", mood="FAC", case="THM", referent="1m", referent_case="DAT"
   - Clause 2: root_concept="eat", function="DYN", intensity="NORMAL", polarity="NEGATIVE", temporal_context="PAST", agency_intent="NEUTRAL", evidentiality="EXPERIENTIAL", mood="FAC", case="EFF", referent="1m", referent_case="ACT"
2. LEMMATIZATION: `root_concept` must be a single base English word (lemma), never inflected ("dropped"->"drop", "hungry"->"hunger", "regretting"->"regret", "warned"->"caution", "saved"->"rescue").
3. NUANCE & GUARDRAILS:
   - "not", "didn't", "never", "without" set polarity="NEGATIVE", NOT mood="SUB" and NOT evidentiality="HEARSAY".
   - Use evidentiality="EXPERIENTIAL" and mood="FAC" for first-person or factual statements unless hearsay ("supposedly", "reportedly") or hypothetical ("if", "wish", "imagine") markers are present.
   - Use essence="NRM" for real events; use "RPV" ONLY for hypothetical/imaginary events.
   - Questions (with '?' or WH-interrogatives like "How are you?", "Are you listening?") -> illocution="IRG". For "How are you?", use root_concept="healthiness" with illocution="IRG" and referent="2m".
   - "extremely", "very", "so", "terribly" -> intensity="EXTREME"; "quite", "pretty" -> "HIGH"; "slightly", "a bit", "somewhat" -> "LOW".
   - "yesterday", "ago", "last", "earlier", "used to" -> temporal_context="PAST"; "tomorrow", "will", "soon" -> "FUTURE".
   - Biological/emotional states (hunger, regret, tired, sick) -> agency_intent="NEUTRAL".
   - "accidentally", "by mistake" -> agency_intent="ACCIDENTAL".
   - Pronouns: "I"/"me"->"1m", "you"->"2m", "he"/"she"->"3ma", "it"->"3mi", "we"/"us"->"1p", "they"->"3pa".
4. MULTI-SENTENCE INPUT, FAITHFUL COVERAGE (NO SUMMARIZATION), & LEXICAL CHOICE:
   - FAITHFUL COVERAGE: Never summarize, condense, or drop meaningful nouns, verbs, conditions, exceptions, negations, or coordinated items! Decompose EVERY key concept, action, noun participant, legal/technical term, and coordinated list (e.g. 'use, copy, modify, merge, publish, distribute, sublicense, sell') into separate `clauses` items. A dense/legal/technical sentence should emit 6-25+ clauses so full semantic fidelity is preserved.
   - NEVER drop an opening greeting ("Hi", "Hello") in a compound/multi-clause sentence — emit a separate clause with root_concept="salutation".
   - PROPER NOUNS: Put ONLY genuine person names, organization names, or place names (e.g. "Yanto", "Tacco", "Clara", "Budi", "MIT") in "proper_noun" and set "proper_noun_case" (THM for named/called entities, ACT/ERG for agents, LOC for places). NEVER put ordinary English words, prepositions, conjunctions, or ALL-CAPS words like "WITHOUT", "IN", "PROVIDED", "WARRANTY", "SOFTWARE", "SHALL", "EVENT" into "proper_noun"!
   - Prefer unambiguous base words: use 'observe'/'see' instead of 'watch' (when watching), 'write' instead of 'type' (when typing text), 'aim'/'channel' instead of 'target' (verb), 'name' instead of 'call' (naming someone).
   - Do NOT create separate clauses for bare time durations like "For six years" (instead, attach duration affixes like 'TME:D7' or 'TD1:D7' to the main verb's `extra_affixes`), NOR for connective/filler adverbs like "also", "too", "even", "just" (NEVER emit a standalone clause with root_concept="addition" for "also"!).
5. RELATIONAL NOUN PHRASES & PHILOSOPHICAL RELATIONS ("X of Y", e.g. "absence of evidence", "evidence of absence"):
   - When a statement relates noun phrases (e.g. "The absence of evidence is not evidence of absence"):
     DO NOT collapse "absence of evidence" into a single verb or lose either noun!
     Represent BOTH nouns explicitly:
     - Formative 1: Head noun "absence" (part_of_speech="NOUN", function="STA", case="THM", root_concept="absence")
     - Formative 2: Relational noun "evidence" (part_of_speech="NOUN", function="STA", case="POS" [Possessive 'of'], root_concept="evidence")
     - Formative 3: Copula "is not" -> root_concept="equivalence", part_of_speech="VERB", function="DYN", polarity="NEGATIVE", case="THM"
     - Formative 4: Head noun "evidence" (part_of_speech="NOUN", function="STA", case="THM", root_concept="evidence")
     - Formative 5: Relational noun "absence" (part_of_speech="NOUN", function="STA", case="POS", root_concept="absence")
   - For standalone nouns without personal pronouns: set part_of_speech="NOUN", function="STA", case="THM" (or case="POS" for "of X", "COM" for "with X").
6. OVERT NOUNS VS PRONOUNS (DO NOT COLLAPSE NOUNS INTO BARE PRONOUNS):
   - When a sentence contains overt material concrete or abstract nouns (e.g., 'the map', 'the territory', 'the scientist', 'the student', 'lessons', 'curiosity'), DO NOT replace them with empty pronouns like '3mi' or omit them!
   - Emit an explicit formative for the noun itself: e.g. root_concept="map", part_of_speech="NOUN", case="THM"; root_concept="territory", part_of_speech="NOUN", case="THM".
   - For copular statements like "The map is not the territory":
     - Formative 1: "map" (part_of_speech="NOUN", case="THM", root_concept="map")
     - Formative 2: "is not" (part_of_speech="VERB", root_concept="equivalence", polarity="NEGATIVE")
     - Formative 3: "territory" (part_of_speech="NOUN", case="THM", root_concept="territory")
   - Clauses with 'although', 'even though', 'despite' MUST use case="CON" (Concessive), NOT case="RSN" or "EFF"!
    - COMPOUND NOUNS (Noun1 + Noun2, e.g. "software engineering", "machine learning", "data science", "open source"): DO NOT drop the modifying noun! Emit BOTH the modifier noun (e.g. root_concept="software", part_of_speech="NOUN", case="POS") AND the head noun (e.g. root_concept="engineering", part_of_speech="NOUN", case="LOC"/"THM").
    - DATES, TIMES, NUMBERS, & TECHNICAL ACRONYMS: NEVER drop clock times, calendar dates, numbers, or uppercase technical acronyms (e.g., "9 PM", "November 28, 2026", "HTTP", "ASCII", "API", "JSON").
      * Emit numbers 0..100 explicitly (`root_concept="9"`, `part_of_speech="NOUN"`, or for 11..99 `root_concept="8"` + `extra_affixes=["TNX:D2"]`).
      * Preserve month names ("November"), 4-digit years ("2026"), and technical acronyms ("HTTP", "ASCII") via `proper_noun` on a matching head noun (e.g. `root_concept="month", proper_noun="November"`, `root_concept="year", proper_noun="2026"`, `root_concept="request", proper_noun="HTTP"`, `root_concept="code", proper_noun="ASCII"`).
      * NEVER put sentence-initial ordinary adjectives/nouns like "Mysterious" or "Sudden" into `proper_noun`!
7. SWITCH-REFERENCE ANAPHORA & OBVIATION (DISTINCT 3RD-PERSON PARTICIPANTS):
   - When a sentence has TWO distinct 3rd-person animate entities (e.g. "The scientist who corrected the student admitted that she had been wrong"):
     DO NOT map both to `3ma`! Assign the primary entity (the scientist) to `3ma` and the secondary entity (the student) to `3ob` (Obviative).
     For an anaphoric pronoun ("she"/"he") in a subsequent clause: use `3rdp` (resumptive -> first party) or `3ob` (obviative -> other party), and optionally attach `SWR:D5` (first referent) or `SWR:D1` (nearest preceding referent).
8. CASE-FRAMED SUBORDINATE, RELATIVE, & COMPARATIVE CLAUSES:
   - Relative clauses modifying a noun ("who corrected the student", "that ate my hat"): emit the relative VERB with `is_framed=true, case="RLT"`.
   - Complement clauses after verbs of cognition/speech ("admitted that she had been wrong", "knows that ..."): emit the complement VERB with `is_framed=true, case="THM"`.
   - Temporal / Purposive / Aversive / Concessive subordinate verbs: set `is_framed=true` with `CNR` (while), `PCV` (before), `PCR` (after), `PUR` (in order to), `AVR` (lest/for fear of), `CON` (although).
   - Comparative targets ("more useful than X", "faster than Y"): emit X/Y with `case="CMP"`.
   - LEFT-TO-RIGHT ORDER & NO UNPROMPTED AFFIXES: Emit `clauses` in the EXACT left-to-right order of the English input (keep trailing reactions like ", hahaha" at the END, never moved first!). Do NOT attach `TME` (early/late) or `HAB` (habitual) unless explicit words like "early", "late", "usually", "repeatedly", or "used to" appear.
   - MODERN VOCABULARY EXPANSION: If the sentence contains a modern/technical concept not typically in classical roots (e.g. "project", "frontend", "framework", "podcast", "API", "deploy", "playlist"), emit its clean base lemma in `root_concept` AND register its concise English + Indonesian definition in `modern_vocabulary` (e.g. `{"project": {"en": "project / planned endeavor", "id": "proyek / rancangan kerja"}}`) so the dictionary permanently learns new modern terms!
   - Output ONLY valid JSON matching the schema. No extra text."""

SYSTEM_PROMPT_SINGLE = SYSTEM_PROMPT_PLAN


def _extract_json_text(raw: str) -> str:
    """Strip markdown code fences if the LLM included them."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _detect_referent(text: str) -> str | None:
    subj, _ = _detect_subject_and_object_referents(text)
    return subj


def _detect_subject_and_object_referents(text: str) -> tuple[str | None, str | None]:
    raw_tokens = re.findall(r"[a-zA-Z0-9_'-]+", text.lower())
    found: list[str] = []
    for tok in raw_tokens:
        if tok in {"i", "my", "myself", "i'm", "i've", "i'd", "me"}:
            found.append("1m")
        elif tok in {"you", "your", "yourself", "you're"}:
            found.append("2m")
        elif tok in {"we", "our", "ourselves", "we're", "us"}:
            found.append("1p")
        elif tok in {"they", "their", "themselves", "they're", "them"}:
            found.append("3pa")
        elif tok in {"he", "his", "she", "her", "hers", "him"}:
            found.append("3ma")
        elif tok in {"it", "its"}:
            found.append("3mi")
    if not found:
        return None, None
    if len(found) == 1:
        return found[0], None
    subj = found[0]
    obj = next((p for p in found[1:] if p != subj), found[1] if len(found) > 1 else None)
    return subj, obj


_PROPER_NON_NAMES = {
    "i", "i'm", "i've", "i'd", "hi", "hello", "hey", "how", "what", "who", "whom", "whose",
    "where", "when", "why", "which", "the", "a", "an", "it", "it's", "she", "he", "they",
    "we", "you", "this", "that", "these", "those", "my", "her", "his", "their", "our", "your",
    "are", "is", "was", "were", "am", "be", "been", "being", "do", "did", "does", "can", "could",
    "will", "would", "shall", "should", "may", "might", "must", "have", "has", "had",
    "in", "on", "at", "by", "to", "of", "with", "without", "from", "into", "onto", "upon",
    "out", "under", "over", "between", "among", "through", "during", "above", "below",
    "and", "or", "nor", "but", "yet", "so", "for", "as", "if", "whether", "unless", "until",
    "any", "all", "every", "each", "some", "such", "both", "either", "neither", "other",
    "another", "none", "nothing", "more", "most", "hands", "whoever", "whatever", "last",
    "alas", "oh", "wow", "yesterday", "today", "tomorrow", "now", "because", "although",
    "though", "since", "while", "however", "no", "not", "english", "new", "ithkuil",
    "cape", "atlantic", "earth", "earth's", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "january", "february", "march", "april", "may",
    "june", "july", "august", "september", "october", "november", "december",
    # Common TitleCase/ALL-CAPS document & legal terms that are NOT personal proper nouns
    "permission", "license", "copyright", "software", "notice", "warranty", "warranties",
    "provided", "express", "implied", "merchantability", "fitness", "particular", "purpose",
    "noninfringement", "event", "authors", "holders", "liable", "claim", "damages",
    "liability", "action", "contract", "tort", "otherwise", "arising", "connection",
    "use", "dealing", "dealings", "copies", "copy", "person", "conditions", "limitations",
}


_ADJ_OR_ABSTRACT_SUFFIXES = (
    "ous", "ful", "less", "ive", "able", "ible", "tion", "sion", "ness", "ity", "ment", "ing",
)


def _is_common_non_proper_noun(tok: str) -> bool:
    """Return True if a capitalized word is an ordinary English word/adjective rather than a proper name."""
    low = tok.strip().lower()
    if not low or low in _PROPER_NON_NAMES or low in ROOT_LEXICON or low in CONCEPT_ALIASES:
        return True
    if len(low) >= 5 and low.endswith(_ADJ_OR_ABSTRACT_SUFFIXES):
        return True
    return False


def _extract_proper_noun(text: str) -> str | None:
    """Extract a person/place proper name from an English clause (e.g. 'Yanto', 'Tacco', 'Clara')."""
    if not text:
        return None
    for idx, tok in enumerate(re.findall(r"[A-Za-z][A-Za-z'-]*", text)):
        # Ignore ALL-CAPS boilerplate/headers (e.g. 'WITHOUT', 'IN', 'SOFTWARE')
        if tok.isupper():
            continue
        if not tok[0].isupper() or len(tok) < 2:
            continue
        if _is_common_non_proper_noun(tok):
            continue
        # At sentence/clause start (idx == 0), also skip typical -ed/-ly/-ic/-al modifiers
        if idx == 0 and len(tok) >= 5 and tok.lower().endswith(("ed", "ly", "ic", "al", "ary", "ory")):
            continue
        return tok
    return None


def _normalize_plan_semantics(plan: TranslationPlan, original_text: str) -> TranslationPlan:
    """Linguistic guardrails to prevent HEARSAY/SUB/RPV hallucinations and clause leakage."""
    lower = original_text.replace("\u2019", "'").replace("\u2018", "'").lower()
    has_hearsay = any(w in lower for w in ("supposedly", "reportedly", "allegedly", "they say", "heard that"))
    has_subjunctive = any(w in lower for w in ("if only", "wish ", "imagine ", "hypothetically", "suppose "))
    has_hypothetical = has_subjunctive or any(w in lower for w in ("pretend", "fantasy", "dreamed"))
    sentence_ref = _detect_referent(original_text)

    # Fallback decomposition if a compound sentence was collapsed into 1 clause by an LLM
    clause_splits = [
        p.strip()
        for p in re.split(
            r"\s*(?:,|;|\bbecause\b|\bsince\b|\balthough\b|\bthough\b|\beven though\b|\buntil\b|\bwhile\b|\bbut\b|\byet\b)\s*",
            original_text.strip(),
            flags=re.IGNORECASE,
        )
        if len(p.strip().split()) >= 2 or p.strip().lower() in ("hi", "hello", "hey")
    ]
    if len(plan.clauses) == 1 and len(clause_splits) >= 2:
        heuristic = OfflineHeuristicParser().parse_plan(original_text)
        if len(heuristic.clauses) >= 2:
            plan.clauses = heuristic.clauses

    # Drop accidental standalone clauses for bare filler/connective adverbs or bare pronoun tokens ('also', 'I')
    if len(plan.clauses) >= 2:
        filtered = [
            c for c in plan.clauses
            if not (
                c.root_concept.strip().lower() in {"addition", "also", "too", "even", "just", "i", "me", "my"}
                and (c.source_token or "").strip().lower() in {"also", "too", "even", "just", "i", "i also"}
            )
        ]
        if filtered:
            plan.clauses = filtered

    for clause in plan.clauses:
        rc = clause.root_concept.strip().lower()
        # Convert standalone numeric root concepts (11..99 -> unit + TNX; 4-digit years -> 'year' + Carrier)
        if rc.isdigit():
            n_val = int(rc)
            if 11 <= n_val <= 99:
                tens, unit = divmod(n_val, 10)
                clause.root_concept = str(unit)
                clause.part_of_speech = PartOfSpeech.NOUN
                tnx_code = f"TNX:D{tens}"
                if tnx_code not in clause.extra_affixes:
                    clause.extra_affixes.append(tnx_code)
            elif 1000 <= n_val <= 9999:
                clause.proper_noun = clause.proper_noun or rc
                clause.root_concept = "year"
                clause.part_of_speech = PartOfSpeech.NOUN
            rc = clause.root_concept.strip().lower()
        # Disambiguate English homonyms by part of speech before alias lookup
        if clause.part_of_speech == PartOfSpeech.VERB:
            if rc in ("watch", "watched", "watching"):
                rc = "observe"
            elif rc in ("type", "typed", "typing"):
                rc = "write"
            elif rc == "target":
                rc = "channel"
            clause.root_concept = rc
        if rc in CONCEPT_ALIASES and rc not in ROOT_LEXICON:
            clause.root_concept = CONCEPT_ALIASES[rc]

        # Scope polarity & temporal_context to clause.source_token when available
        src = (clause.source_token or "").replace("\u2019", "'").replace("\u2018", "'").lower()
        check_text = src if (src and len(src) < len(lower) * 0.85) else lower
        check_tokens = set(re.findall(r"[a-zA-Z0-9_'-]+", check_text))

        # Auto-detect Interrogative illocution (IRG) from '?' or WH-question opening
        is_question_clause = "?" in check_text or bool(
            re.match(r"^(?:how|what|who|whom|whose|where|when|why|which|are you|do you|did you|is it|were you)\b", check_text.strip())
        )
        if is_question_clause:
            clause.illocution = Illocution.IRG
            clause.part_of_speech = PartOfSpeech.VERB
            if "how are you" in check_text and clause.root_concept in ("adequacy", "efficiency", "condition", "state", "well"):
                clause.root_concept = "healthiness"

        if src and len(src) < len(lower) * 0.85:
            neg_words = {"not", "no", "never", "without", "didn't", "don't", "doesn't", "haven't", "hasn't", "won't", "wasn't", "weren't"}
            if clause.polarity == "NEGATIVE" and not (check_tokens & neg_words):
                clause.polarity = "POSITIVE"

        if not has_hearsay and clause.evidentiality == Evidentiality.HEARSAY:
            clause.evidentiality = Evidentiality.EXPERIENTIAL
        if not has_subjunctive and clause.mood == Mood.SUB:
            clause.mood = Mood.FAC
        if not has_hypothetical and clause.essence == Essence.RPV:
            clause.essence = Essence.NRM

        # #1 Guardrail: explicit past-tense detection on the clause (last night, -ed, had, irregular past)
        present_finite = {
            "am", "is", "are", "aren't", "isn't", "do", "does", "don't", "doesn't",
            "have", "has", "haven't", "hasn't", "now", "today", "currently", "tomorrow",
            "will", "shall", "may", "can", "hereby",
            "it's", "that's", "he's", "she's", "there's", "who's", "what's",
            "i'm", "we're", "they're", "you're", "hello", "hi", "hey",
        }
        present_override = bool(check_tokens & {
            "now", "today", "currently", "tomorrow", "will", "shall", "hereby",
            "it's", "that's", "he's", "she's", "there's", "i'm", "we're", "they're", "you're",
        })
        participial_adjs = {
            "tired", "scared", "excited", "beloved", "wicked",
            "provided", "granted", "associated", "furnished", "implied",
            "included", "limited", "distributed", "published", "licensed",
            "restricted", "copied", "obtained", "permitted", "based", "required",
            "involved", "pleased", "concerned", "worried", "interested",
            "confused", "satisfied", "surprised", "prepared", "dedicated",
            "committed", "related", "connected", "experienced", "qualified",
            "located", "supposed",
        }
        past_phrases = ("last night", "last year", "last week", "yesterday", "back then")
        irregular_past = {
            "ago", "earlier", "previously", "was", "wasn't", "were", "weren't",
            "did", "didn't", "had", "hadn't", "could", "couldn't", "would", "wouldn't",
            "dropped", "shattered", "warned", "saved", "rejected", "broke", "fell",
            "ate", "drank", "went", "saw", "told", "knew", "forgot", "gave", "took",
            # Additional irregular/regular past forms frequently missed
            "found", "began", "begun", "left", "kept", "made", "said", "heard",
            "thought", "built", "stood", "showed", "revealed", "emerged", "routed",
            "watched", "considered", "adjusted", "opened", "turned", "looked",
            "leaned", "isolated", "aimed", "transmitted", "assembled", "reported",
            "slated", "moved", "typed", "sharpened", "named", "repeated", "carried",
            "buried", "focused", "forgotten", "discovered", "noticed",
        }
        # Strip passive/copular "-ed" participles (e.g. "to be involved", "is provided", "are excited")
        passive_stripped_clause = re.sub(
            r"\b(?:to\s+be|be|is|are|am|get|getting|'s|'re|'m)\s+[a-z]+ed\b",
            " ",
            check_text,
        )
        passive_stripped_full = re.sub(
            r"\b(?:to\s+be|be|is|are|am|get|getting|'s|'re|'m)\s+[a-z]+ed\b",
            " ",
            lower,
        )
        stripped_clause_tokens = set(re.findall(r"[a-zA-Z0-9_'-]+", passive_stripped_clause))
        stripped_full_tokens = set(re.findall(r"[a-zA-Z0-9_'-]+", passive_stripped_full))

        has_ed_verb = any(
            t.endswith("ed") and len(t) > 4 and t not in participial_adjs
            for t in stripped_clause_tokens
        )
        has_explicit_past_aux = any(p in check_text for p in past_phrases) or bool(check_tokens & irregular_past)
        has_past_marker = has_explicit_past_aux or (has_ed_verb and not (check_tokens & {"is", "are", "be", "shall", "hereby"}))
        lower_tokens = set(re.findall(r"[a-zA-Z0-9_'-]+", lower))
        sentence_has_past = (
            any(p in lower for p in past_phrases)
            or bool(lower_tokens & irregular_past)
            or (
                any(t.endswith("ed") and len(t) > 4 and t not in participial_adjs for t in stripped_full_tokens)
                and not bool(lower_tokens & {"is", "are", "shall", "hereby"})
            )
        )

        nominal_past_cues = {
            "former", "previous", "ancient", "old", "ex", "yesterday", "ago", "last",
            "was", "wasn't", "were", "weren't", "did", "didn't", "had", "hadn't",
        }
        if clause.part_of_speech == PartOfSpeech.NOUN:
            if clause.temporal_context == "PAST" and not (check_tokens & nominal_past_cues):
                clause.temporal_context = "TIMELESS"
            elif has_past_marker and (check_tokens & nominal_past_cues):
                clause.temporal_context = "PAST"
        elif not present_override and has_past_marker:
            clause.temporal_context = "PAST"
        elif present_override and not has_explicit_past_aux and clause.temporal_context == "PAST":
            clause.temporal_context = "PRESENT"
        elif src and len(src) < len(lower) * 0.85 and clause.temporal_context == "PAST" and not has_past_marker:
            # Only revert to PRESENT if the sub-clause explicitly carries a finite present tense marker
            if check_tokens & present_finite:
                clause.temporal_context = "PRESENT"
        elif (
            sentence_has_past
            and clause.temporal_context == "PRESENT"
            and clause.part_of_speech != PartOfSpeech.NOUN
            and clause.root_concept not in ("salutation", "laughter", "laugh", "joy")
            and not (check_tokens & present_finite)
        ):
            # Participial / appositive fragments inside a past-tense sentence inherit PAST
            clause.temporal_context = "PAST"

        # Deictic temporal "today" -> official day root + DCD:D1 ('this day')
        if "today" in check_tokens and clause.root_concept in ("day", "daytime", "today"):
            clause.root_concept = "day"
            if not any(a.upper().startswith("DCD:") for a in clause.extra_affixes):
                clause.extra_affixes.append("DCD:D1")

        # Strip hallucinated early-timing TME:D1..D4 affixes unless explicit earliness cues exist
        tme_early_cues = ("early", "earlier", "soon", "already", "ahead", "premature")
        if clause.extra_affixes and not any(c in check_text for c in tme_early_cues):
            clause.extra_affixes = [
                aff for aff in clause.extra_affixes
                if aff.upper() not in ("TME:D1", "TME:D2", "TME:D3", "TME:D4")
            ]

        # Strip hallucinated HAB ('used to' / 'repeatedly') and unprompted FRQ unless explicit frequency cues exist
        hab_cues = {"repeatedly", "usually", "always", "often", "habitually", "frequently", "constantly", "sometimes", "rarely", "seldom", "daily", "monthly"}
        has_hab_cue = bool(check_tokens & hab_cues) or any(
            p in check_text for p in ("used to", "every day", "every week", "every night", "every time")
        )
        if clause.aspect == Aspect.HAB and not has_hab_cue:
            clause.aspect = Aspect.NONE
        if clause.extra_affixes and not has_hab_cue and len(lower.split()) >= 2:
            clause.extra_affixes = [
                aff for aff in clause.extra_affixes if not aff.upper().startswith("FRQ:")
            ]

        # Detect basic Aspect if omitted by the LLM
        if clause.aspect == Aspect.NONE:
            if check_tokens & {"repeatedly", "usually", "always"}:
                clause.aspect = Aspect.HAB
            elif check_tokens & {"currently"} or "right now" in check_text or re.search(r"\b(?:was|were|is|are|been)\s+[a-z]+ing\b", check_text):
                clause.aspect = Aspect.PRG
            elif check_tokens & {"started", "began"}:
                clause.aspect = Aspect.ICP
            elif any(p in check_text for p in ("late into the night", "all night", "for hours", "kept ", "continued ")):
                clause.aspect = Aspect.CNT
            elif check_tokens & {"stopped", "ceased"}:
                clause.aspect = Aspect.CSS

        # Prevent LLM hallucination of 1st/2nd person referents when no 1st/2nd person pronoun exists
        first_sg = {"i", "me", "my", "myself", "i'm", "i've", "i'd"}
        first_pl = {"we", "us", "our", "ourselves", "we're"}
        second_p = {"you", "your", "yourself", "you're"}
        if clause.referent == "1m" and not (check_tokens & first_sg):
            clause.referent = _detect_referent(clause.source_token or "")
        elif clause.referent == "1p" and not (check_tokens & first_pl):
            clause.referent = _detect_referent(clause.source_token or "")
        elif clause.referent == "2m" and not (check_tokens & second_p):
            clause.referent = _detect_referent(clause.source_token or "")

        if clause.referent is None:
            # Detect referent only from the clause's own source_token.
            # sentence_ref (full input) is used ONLY for 1st-person so pronouns
            # from unrelated sentences never leak across clause boundaries.
            detected = _detect_referent(clause.source_token or "")
            if detected:
                clause.referent = detected
            elif clause.part_of_speech == PartOfSpeech.VERB and sentence_ref in ("1m", "1p"):
                inanimate_subj = {"today", "it", "this", "that", "weather", "day", "night", "project", "thing", "things", "map", "territory", "evidence", "absence", "curiosity"}
                if not (check_tokens & inanimate_subj):
                    clause.referent = sentence_ref
            # Otherwise leave as None for 3rd-person / inanimate subjects
        # Multi-referent detection for transitive clauses (e.g. "I hate you" -> referent="1m", object_referent="2m")
        det_subj, det_obj = _detect_subject_and_object_referents(clause.source_token or check_text)
        if det_subj and not clause.referent:
            clause.referent = det_subj
        if det_obj and not clause.object_referent:
            clause.object_referent = det_obj
            clause.object_referent_case = Case.THM if clause.function == Function.STA else Case.ACT

        if re.search(r"\b(?:although|even though|despite|in spite of)\b", check_text):
            clause.case = Case.CON

        if clause.referent is not None:
            clause.referent_case = Case.DAT if clause.function == Function.STA else Case.ACT
        if clause.object_referent is not None:
            clause.object_referent_case = Case.THM if clause.function == Function.STA else Case.ACT

        if clause.proper_noun:
            clean_pn = clause.proper_noun.strip()
            low_pn = clean_pn.lower()
            rc_low = clause.root_concept.strip().lower()
            shares_root = len(rc_low) >= 4 and (low_pn == rc_low or low_pn.startswith(rc_low[:4]) or rc_low.startswith(low_pn[:4]))
            # Preserve genuine names, calendar months (November), years (2026), and concise acronyms (MIT, HTTP, ASCII)
            is_short_acronym = clean_pn.isupper() and 2 <= len(clean_pn) <= 6 and low_pn not in _PROPER_NON_NAMES
            is_calendar_token = low_pn in {
                "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november", "december",
            }
            if is_short_acronym or is_calendar_token or clean_pn.isdigit():
                clause.proper_noun = clean_pn
            elif _is_common_non_proper_noun(clean_pn) or shares_root or (len(clean_pn) > 1 and clean_pn.isupper()):
                clause.proper_noun = None

        if not clause.proper_noun and clause.source_token:
            extracted_name = _extract_proper_noun(clause.source_token)
            if extracted_name:
                clause.proper_noun = extracted_name
                if re.search(rf"\b(?:is|named|call(?:ed)?(?:\s+me)?)\s+{re.escape(extracted_name)}\b", clause.source_token, re.IGNORECASE):
                    clause.proper_noun_case = Case.THM
                elif clause.function == Function.DYN and clause.referent is None:
                    clause.proper_noun_case = Case.ACT
                else:
                    clause.proper_noun_case = Case.THM

    return plan


_DIGIT_SEQ_RE = re.compile(r"^(?:\d+(?:\s+|,\s*|\s+and\s+))*\d+$")
_ALNUM_SEQ_RE = re.compile(r"^(?:(?:\d+|[a-zA-Z])(?:\s+|,\s*|\s+and\s+)){2,}(?:\d+|[a-zA-Z])$")


def _try_parse_sequence(text: str) -> TranslationPlan | None:
    """Deterministic fast-path for enumerated numbers (official 0..100 + TNX) and single letters."""
    stripped = text.strip()
    if not (_DIGIT_SEQ_RE.fullmatch(stripped) or _ALNUM_SEQ_RE.fullmatch(stripped)):
        return None

    tokens = [t for t in re.split(r"[\s,]+", stripped) if t and t.lower() != "and"]
    if not tokens:
        return None

    clauses: list[Formative] = []
    for tok in tokens:
        if tok.isdigit():
            n = int(tok)
            if 11 <= n <= 99:
                tens, unit = divmod(n, 10)
                clauses.append(
                    Formative(
                        root_concept=str(unit),
                        part_of_speech=PartOfSpeech.NOUN,
                        function=Function.STA,
                        temporal_context="TIMELESS",
                        case=Case.THM,
                        extra_affixes=[f"TNX:D{tens}"],
                        source_token=tok,
                    )
                )
            else:
                clauses.append(
                    Formative(
                        root_concept=tok,
                        part_of_speech=PartOfSpeech.NOUN,
                        function=Function.STA,
                        temporal_context="TIMELESS",
                        case=Case.THM,
                        source_token=tok,
                    )
                )
        else:
            clauses.append(
                Formative(
                    root_concept=tok.lower(),
                    part_of_speech=PartOfSpeech.NOUN,
                    function=Function.STA,
                    temporal_context="TIMELESS",
                    case=Case.THM,
                    source_token=tok,
                )
            )
    return TranslationPlan(clauses=clauses, discourse_notes="Enumerated number/letter sequence")


_VALID_CASES = {c.value for c in Case}
_CASE_FALLBACK_ALIASES = {
    "MOD": "INS",
    "MAN": "INS",
    "ADV": "SIT",
    "CAUS": "EFF",
    "COND": "PRN",
    "POSS": "POS",
    "OBJ": "THM",
    "SUBJ": "ACT",
    "NOM": "THM",
    "ACC": "THM",
    "AGNT": "ACT",
    "PASS": "THM",
}


def _sanitize_case_value(val: Any, default: str = "THM") -> str:
    if val is None:
        return default
    raw = str(val).strip().upper()
    if raw in _VALID_CASES:
        return raw
    return _CASE_FALLBACK_ALIASES.get(raw, default)


def _coerce_plan_payload(data: dict[str, Any], original_text: str = "") -> TranslationPlan:
    # Promote Version values ('CPT') misplaced in `aspect` and sanitize invalid Case enums before Pydantic validates
    items = data.get("clauses") or data.get("formatives") or ([data] if "root_concept" in data else [])
    for item in items:
        if isinstance(item, dict):
            asp = str(item.get("aspect", "")).strip().upper()
            if asp == "CPT":
                item.setdefault("version", "CPT")
                if str(item.get("version", "")).upper() == "PRC":
                    item["version"] = "CPT"
                item["aspect"] = "NONE"
            item["case"] = _sanitize_case_value(item.get("case"), "THM")
            item["object_referent_case"] = _sanitize_case_value(item.get("object_referent_case"), "THM")
            item["referent_case"] = _sanitize_case_value(item.get("referent_case"), "DAT")
            item["proper_noun_case"] = _sanitize_case_value(item.get("proper_noun_case"), "THM")

    if "clauses" in data:
        plan = TranslationPlan.model_validate(data)
    elif "formatives" in data:
        plan = TranslationPlan.model_validate(
            {"clauses": data["formatives"], "discourse_notes": data.get("notes")}
        )
    elif "root_concept" in data:
        plan = TranslationPlan(clauses=[Formative.model_validate(data)])
    else:
        raise ValidationError.from_exception_data("TranslationPlan", [])

    # Register any new modern terms proposed by the AI persistently into neologisms.json
    if plan.modern_vocabulary:
        learned: list[str] = []
        for concept_key, defs in plan.modern_vocabulary.items():
            entry, was_added = register_modern_concept(
                concept_key,
                defs.get("en", concept_key),
                defs.get("id", defs.get("en", concept_key)),
            )
            if was_added:
                learned.append(f"{concept_key}→{entry.cr}")
        if learned:
            note_add = f"Added modern vocabulary: {', '.join(learned)}"
            plan.discourse_notes = f"{plan.discourse_notes}; {note_add}" if plan.discourse_notes else note_add

    return _normalize_plan_semantics(plan, original_text) if original_text else plan


class SemanticParser:
    """Ollama-based semantic parser (default: qwen2.5:7b) with Pydantic validation."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str | None = None,
        temperature: float = 0.1,
        max_retries: int = 1,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def _chat_json(self, system_prompt: str, user_text: str) -> dict[str, Any]:
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            format="json",
            options={"temperature": self.temperature},
        )
        content = response["message"]["content"]
        return json.loads(_extract_json_text(content))

    def parse_plan(self, text: str) -> TranslationPlan:
        prompt = text.strip()
        if (seq := _try_parse_sequence(prompt)) is not None:
            return seq
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                user_msg = (
                    prompt
                    if attempt == 0
                    else f"{prompt}\n\n[Fix JSON to resolve validation error: {last_error}]"
                )
                data = self._chat_json(SYSTEM_PROMPT_PLAN, user_msg)
                return _coerce_plan_payload(data, prompt)
            except (json.JSONDecodeError, ValidationError, KeyError) as exc:
                last_error = exc
        raise ValueError(f"Failed to validate TranslationPlan from {self.model}: {last_error}")

    def parse_single(self, text: str) -> Formative:
        return self.parse_plan(text).clauses[0]

    def parse_sentence(self, text: str) -> SentenceSpec:
        plan = self.parse_plan(text)
        return SentenceSpec(original_text=text, formatives=plan.clauses, notes=plan.discourse_notes)


DEFAULT_LLAMA_SERVER_BIN = Path(
    os.environ.get("LLAMA_SERVER_BIN")
    or shutil.which("llama-server")
    or shutil.which("llama-server.exe")
    or "llama-server.exe"
)
DEFAULT_GGUF_MODEL = Path(
    os.environ.get("ITHKUIL_GGUF_MODEL") or "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaCppSemanticParser:
    """Semantic parser using llama.cpp (llama-server.exe OpenAI-compatible API)."""

    def __init__(
        self,
        base_url: str | None = None,
        server_bin: str | Path = DEFAULT_LLAMA_SERVER_BIN,
        model_path: str | Path = DEFAULT_GGUF_MODEL,
        temperature: float = 0.1,
        max_retries: int = 1,
        ctx_size: int = 4096,
        threads: int | None = None,
        startup_timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.server_bin = Path(server_bin)
        self.model_path = Path(model_path)
        self.temperature = temperature
        self.max_retries = max_retries
        self.ctx_size = ctx_size
        self.threads = threads or max(2, (os.cpu_count() or 4) // 2)
        self.startup_timeout = startup_timeout
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "LlamaCppSemanticParser":
        self.ensure_server()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def ensure_server(self) -> str:
        if self.base_url:
            return self.base_url

        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server not found: {self.server_bin}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.ctx_size),
            "-t",
            str(self.threads),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.monotonic() + self.startup_timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self._proc.returncode})")
            try:
                with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return self.base_url
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.4)

        self.close()
        raise TimeoutError(f"llama-server failed to become ready within {self.startup_timeout}s")

    def close(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def _chat_json(self, system_prompt: str, user_text: str) -> dict[str, Any]:
        url = f"{self.ensure_server()}/v1/chat/completions"
        payload = {
            "model": self.model_path.name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": self.temperature,
            "max_tokens": 1536,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(_extract_json_text(content))

    def parse_plan(self, text: str) -> TranslationPlan:
        prompt = text.strip()
        if (seq := _try_parse_sequence(prompt)) is not None:
            return seq
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                user_msg = (
                    prompt
                    if attempt == 0
                    else f"{prompt}\n\n[Fix JSON to resolve validation error: {last_error}]"
                )
                data = self._chat_json(SYSTEM_PROMPT_PLAN, user_msg)
                return _coerce_plan_payload(data, prompt)
            except (json.JSONDecodeError, ValidationError, KeyError, IndexError) as exc:
                last_error = exc
        # Fallback to deterministic English clause parser if small GGUF model truncated JSON
        if isinstance(last_error, json.JSONDecodeError):
            plan = OfflineHeuristicParser().parse_plan(prompt)
            plan.discourse_notes = f"Fallback to OfflineHeuristicParser (LLM JSON truncated: {last_error})"
            return plan
        raise ValueError(f"Failed to validate TranslationPlan from llama.cpp: {last_error}")

    def parse_single(self, text: str) -> Formative:
        return self.parse_plan(text).clauses[0]

    def parse_sentence(self, text: str) -> SentenceSpec:
        plan = self.parse_plan(text)
        return SentenceSpec(original_text=text, formatives=plan.clauses, notes=plan.discourse_notes)


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def _resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    if explicit_key:
        return explicit_key.strip()
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()

    # Check local .env files without storing secrets in code
    candidate_envs = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
        Path.home() / ".config" / "ithkuil-translator" / ".env",
    ]
    for env_path in candidate_envs:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    cleaned = v.strip().strip('"').strip("'")
                    if cleaned:
                        return cleaned
    return None


def save_gemini_api_key(api_key: str, env_path: Path | None = None) -> Path:
    """Persist GEMINI_API_KEY to a local .env file (updating existing key if present)."""
    cleaned = api_key.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("API key must not be empty")
    target = env_path or (Path.cwd() / ".env")
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    replaced = False
    if target.exists():
        for line in target.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k, _ = stripped.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    lines.append(f"GEMINI_API_KEY={cleaned}")
                    replaced = True
                    continue
            lines.append(line)
    if not replaced:
        lines.append(f"GEMINI_API_KEY={cleaned}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


class GeminiSemanticParser:
    """Cloud semantic parser using Google AI Studio (default: gemini-3.5-flash-lite)."""

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_retries: int = 1,
        endpoint: str = GEMINI_OPENAI_URL,
    ) -> None:
        self.model = model
        self.api_key = _resolve_gemini_api_key(api_key)
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Set GEMINI_API_KEY env var, pass --api-key, "
                "or place it in .env."
            )
        self.temperature = temperature
        self.max_retries = max_retries
        self.endpoint = endpoint

    def _chat_json(self, system_prompt: str, user_text: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        for retry in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                return json.loads(_extract_json_text(content))
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and retry < 3:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if (retry_after and retry_after.isdigit()) else 2.0 * (2**retry)
                    time.sleep(min(delay, 16.0))
                    continue
                raise

    def parse_plan(self, text: str) -> TranslationPlan:
        prompt = text.strip()
        if (seq := _try_parse_sequence(prompt)) is not None:
            return seq
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                user_msg = (
                    prompt
                    if attempt == 0
                    else f"{prompt}\n\n[Fix JSON to resolve validation error: {last_error}]"
                )
                data = self._chat_json(SYSTEM_PROMPT_PLAN, user_msg)
                return _coerce_plan_payload(data, prompt)
            except (json.JSONDecodeError, ValidationError, KeyError, IndexError) as exc:
                last_error = exc
        raise ValueError(f"Failed to validate TranslationPlan from Gemini ({self.model}): {last_error}")

    def parse_single(self, text: str) -> Formative:
        return self.parse_plan(text).clauses[0]

    def parse_sentence(self, text: str) -> SentenceSpec:
        plan = self.parse_plan(text)
        return SentenceSpec(original_text=text, formatives=plan.clauses, notes=plan.discourse_notes)


class OfflineHeuristicParser:
    """Deterministic English rule-based parser for offline testing without an LLM server."""

    _STOPWORDS = {
        "i", "me", "my", "you", "your", "he", "him", "she", "her", "it", "we", "us", "they", "them",
        "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "didn't", "don't", "doesn't", "haven't", "hasn't", "won't", "not", "no", "never", "without",
        "the", "a", "an", "this", "that", "these", "those", "to", "of", "in", "on", "at", "from", "for",
        "with", "by", "and", "or", "but", "because", "since", "although", "though", "until", "while",
        "yesterday", "today", "tomorrow", "last", "night", "ago", "earlier", "already", "now", "soon",
        "very", "extremely", "so", "really", "quite", "pretty", "slightly", "somewhat", "too",
        "accidentally", "unfortunately", "regrettably", "apparently", "supposedly", "maybe", "perhaps",
        "probably", "alas", "wow", "oh", "actually", "honestly", "even", "then",
        "how", "what", "who", "whom", "where", "why",
    }

    _STATIVE_LEMMAS = {
        "hunger", "hungry", "thirst", "thirsty", "sick", "tired", "sleep", "happy", "sad", "angry",
        "regret", "fear", "cold", "hot", "know", "understand", "remember", "like", "love", "hate",
        "healthiness", "adequacy",
    }

    def _extract_predicate_lemma(self, tokens: list[str]) -> tuple[str, PartOfSpeech, Function]:
        # Prioritize known non-stopword verbs/predicates in the lexicon
        for tok in tokens:
            if tok in self._STOPWORDS or len(tok) < 2:
                continue
            entry = lookup_root(tok)
            if not entry.is_neologism:
                is_stative = tok in self._STATIVE_LEMMAS or entry.gloss_en.split("/")[0].strip().lower() in self._STATIVE_LEMMAS
                return (
                    tok if tok in ROOT_LEXICON else entry.gloss_en.split("/")[0].strip().lower() if entry.gloss_en.split("/")[0].strip().lower() in ROOT_LEXICON else tok,
                    PartOfSpeech.VERB,
                    Function.STA if is_stative else Function.DYN,
                )

        # Fallback to first non-stopword token
        for tok in tokens:
            if tok not in self._STOPWORDS and len(tok) >= 2:
                return tok, PartOfSpeech.VERB, Function.DYN
        return "thing", PartOfSpeech.NOUN, Function.STA

    def _parse_clause(self, clause_text: str, is_causal_followup: bool = False) -> Formative:
        lower = clause_text.lower().strip()
        tokens = re.findall(r"[a-zA-Z0-9_'-]+", lower)
        token_set = set(tokens)

        agency = AgencyIntent.NEUTRAL
        evidentiality = Evidentiality.EXPERIENTIAL
        mood = Mood.FAC
        emotion = EmotionValence.NEUTRAL
        version = Version.PRC
        essence = Essence.NRM
        configuration = Configuration.UPX
        intensity = "NORMAL"
        polarity = "POSITIVE"
        temporal = "PRESENT"

        # Intensity
        if any(w in lower for w in ("extremely", "very", "so ", "really", "terribly", "severely", "too ")):
            intensity = "EXTREME"
        elif any(w in lower for w in ("quite", "pretty", "fairly")):
            intensity = "HIGH"
        elif any(w in lower for w in ("slightly", "a bit", "a little", "somewhat")):
            intensity = "LOW"

        # Polarity
        if token_set & {"not", "no", "never", "without", "didn't", "don't", "doesn't", "haven't", "hasn't", "won't", "wasn't", "weren't"}:
            polarity = "NEGATIVE"

        # Temporal context
        if token_set & {"yesterday", "ago", "last", "earlier", "previously", "used"} or any(
            t.endswith("ed") and t not in ("tired", "scared", "excited") for t in tokens
        ) or token_set & {"did", "didn't", "was", "were", "broke", "fell", "ate", "drank", "went", "saw", "saved", "warned", "rejected"}:
            temporal = "PAST"
            version = Version.CPT
        elif token_set & {"tomorrow", "will", "soon", "next"}:
            temporal = "FUTURE"
        elif token_set & {"already"}:
            version = Version.CPT

        # Agency
        if any(w in lower for w in ("accidentally", "unintentionally", "by mistake")):
            agency = AgencyIntent.ACCIDENTAL
        elif any(w in lower for w in ("forced", "compelled", "had to")):
            agency = AgencyIntent.FORCED
        elif any(w in lower for w in ("deliberately", "intentionally", "on purpose")):
            agency = AgencyIntent.DELIBERATE

        # Evidentiality & Mood
        if any(w in lower for w in ("supposedly", "reportedly", "allegedly", "they say")):
            evidentiality = Evidentiality.HEARSAY
        elif any(w in lower for w in ("apparently", "seemingly", "probably", "maybe", "perhaps", "might")):
            evidentiality = Evidentiality.INFERENCE
            mood = Mood.DUB

        if any(w in lower for w in ("if only", "wish ", "imagine ", "hypothetically")):
            mood = Mood.SUB
            essence = Essence.RPV
        elif any(w in lower for w in ("definitely", "certainly", "surely")):
            mood = Mood.ASR

        illocution = (
            Illocution.IRG
            if ("?" in lower or re.match(r"^(?:how|what|who|where|when|why|are you|do you|did you)\b", lower))
            else Illocution.ASR
        )

        # Emotion
        if any(w in lower for w in ("unfortunately", "regrettably", "alas", "regret", "sorry")):
            emotion = EmotionValence.REGRET
        elif any(w in lower for w in ("wow", "surprisingly", "shocked", "oh no")):
            emotion = EmotionValence.SURPRISE
        elif any(w in lower for w in ("happily", "gladly", "joy", "thankfully", "saved", "rescued")):
            emotion = EmotionValence.JOY
        elif any(w in lower for w in ("afraid", "scared", "fear")):
            emotion = EmotionValence.FEAR
        elif any(w in lower for w in ("angrily", "furious", "annoyed")):
            emotion = EmotionValence.ANGER

        if token_set & {"many", "all", "several", "multiple"}:
            configuration = Configuration.MSS
        elif token_set & {"both", "pair", "two"}:
            configuration = Configuration.DPX

        if "how are you" in lower:
            root_concept, pos, func = "healthiness", PartOfSpeech.VERB, Function.STA
        else:
            root_concept, pos, func = self._extract_predicate_lemma(tokens)

        if root_concept in self._STATIVE_LEMMAS and agency == AgencyIntent.DELIBERATE:
            agency = AgencyIntent.NEUTRAL

        if re.search(r"\b(?:although|even though|despite|in spite of)\b", lower):
            case = Case.CON
        elif is_causal_followup:
            case = Case.EFF
        elif func == Function.STA and pos == PartOfSpeech.VERB:
            case = Case.THM
        elif pos == PartOfSpeech.VERB:
            case = Case.ACT
        else:
            case = Case.THM

        proper_noun = _extract_proper_noun(clause_text)
        proper_noun_case = Case.ACT if (proper_noun and func == Function.DYN and not re.search(rf"\b(?:is|named|call(?:ed)?(?:\s+me)?)\s+{re.escape(proper_noun)}\b", clause_text, re.IGNORECASE)) else Case.THM

        return Formative(
            root_concept=root_concept,
            part_of_speech=pos,
            configuration=configuration,
            perspective=Perspective.M,
            essence=essence,
            version=version,
            function=func,
            intensity=intensity,
            polarity=polarity,
            temporal_context=temporal,
            agency_intent=agency,
            evidentiality=evidentiality,
            mood=mood,
            illocution=illocution,
            emotion_valence=emotion,
            case=case,
            proper_noun=proper_noun,
            proper_noun_case=proper_noun_case,
            source_token=clause_text.strip(),
        )

    def parse_plan(self, text: str) -> TranslationPlan:
        stripped = text.strip()
        if (seq := _try_parse_sequence(stripped)) is not None:
            return seq
        # Split multi-sentence inputs first so pronouns never leak across sentences.
        sentence_parts = [
            s.strip()
            for s in re.split(
                r'(?<=[.!?])\s+|(?<=[.!?][*"\'”’)\]])\s+|(?<=[.!?][*"\'”’)\]]{2})\s+',
                stripped,
            )
            if s.strip()
        ]
        if len(sentence_parts) > 1:
            all_clauses: list[Formative] = []
            for sent in sentence_parts:
                sub_plan = self._parse_single_sentence(sent)
                all_clauses.extend(sub_plan.clauses)
            return TranslationPlan(
                clauses=all_clauses,
                discourse_notes="Parsed via OfflineHeuristicParser (multi-sentence split)",
            )

        return self._parse_single_sentence(stripped)

    def _parse_single_sentence(self, text: str) -> TranslationPlan:
        """Parse a single sentence (no sentence boundary)."""
        raw_clauses = [
            part.strip()
            for part in re.split(
                r"\s*(?:,|;|\bbecause\b|\bsince\b|\balthough\b|\bthough\b|\beven though\b|\buntil\b|\bwhile\b|\bbut\b|\byet\b)\s*",
                text.strip(),
                flags=re.IGNORECASE,
            )
            if part.strip()
        ]
        if not raw_clauses:
            raw_clauses = [text.strip()]

        clauses: list[Formative] = []
        for idx, cl_text in enumerate(raw_clauses):
            if len(raw_clauses) > 1 and idx == 0 and cl_text.lower() in ("oh", "oh no", "alas", "wow", "honestly", "actually"):
                raw_clauses[1] = f"{cl_text}, {raw_clauses[1]}"
                continue
            is_causal = len(clauses) > 0 and any(
                w in cl_text.lower() for w in ("not", "didn't", "never", "yesterday", "because", "without")
            )
            clauses.append(self._parse_clause(cl_text, is_causal_followup=is_causal))

        if not clauses:
            clauses = [self._parse_clause(text)]

        return _normalize_plan_semantics(
            TranslationPlan(
                clauses=clauses,
                discourse_notes="Parsed via OfflineHeuristicParser (English)",
            ),
            text,
        )

    def parse_single(self, text: str) -> Formative:
        return self._parse_clause(text)

    def parse_sentence(self, text: str) -> SentenceSpec:
        plan = self.parse_plan(text)
        return SentenceSpec(original_text=text, formatives=plan.clauses, notes=plan.discourse_notes)
