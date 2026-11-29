"""Tests for the official New Ithkuil Register adjuncts (Grammar Chapter 8.3).

Register is a phrase-level category. Its values and adjunct forms below are
taken verbatim from the official Register Adjunct table, so this doubles as a
regression guard for ``ithkuil_translator.register``.
"""
from __future__ import annotations

import pytest

from ithkuil_translator.register import REGISTER_ADJUNCTS, register_adjuncts, wrap_register
from ithkuil_translator.morphology import MorphologicalCompiler
from ithkuil_translator.schemas import Formative, PartOfSpeech, Register, TranslationPlan


# register code -> (initial adjunct, final adjunct); None = unmarked
OFFICIAL = {
    "NRR": (None, None),
    "DSV": ("ha", "hai"),
    "PNT": ("he", "hei"),
    "SPF": ("hi", "hiu"),
    "EXM": ("ho", "hoi"),
    "CGT": ("hu", "hui"),
    "END": (None, "h"),
}


def test_official_table_is_mirrored():
    assert REGISTER_ADJUNCTS == OFFICIAL


@pytest.mark.parametrize("code,expected", list(OFFICIAL.items()), ids=list(OFFICIAL))
def test_register_adjuncts_lookup(code, expected):
    assert register_adjuncts(code) == expected
    assert register_adjuncts(Register(code)) == expected


def test_wrap_register_narrative_is_noop():
    assert wrap_register(["aaa", "bbb"], Register.NRR) == ["aaa", "bbb"]


def test_wrap_register_discursive():
    assert wrap_register(["aaa", "bbb"], Register.DSV) == ["ha", "aaa", "bbb", "hai"]


def test_wrap_register_cogitant():
    assert wrap_register(["aaa"], Register.CGT) == ["hu", "aaa", "hui"]


def test_wrap_register_carrier_end():
    assert wrap_register(["aaa"], Register.END) == ["aaa", "h"]


def _clause():
    return Formative(root_concept="run", part_of_speech=PartOfSpeech.VERB)


def test_plan_default_register_unmarked():
    plan = TranslationPlan(clauses=[_clause(), _clause()])
    compiled = MorphologicalCompiler().compile_plan(plan)
    assert all(c.register_initial is None and c.register_final is None for c in compiled)
    assert compiled[0].full_phrase == compiled[0].word


def test_plan_discursive_gets_adjuncts_on_edges():
    plan = TranslationPlan(clauses=[_clause(), _clause(), _clause()], register=Register.DSV)
    compiled = MorphologicalCompiler().compile_plan(plan)
    assert compiled[0].full_phrase.startswith("ha ")
    assert compiled[-1].full_phrase.endswith(" hai")
    # only the outer clauses carry the register adjuncts
    assert compiled[0].register_final is None
    assert compiled[-1].register_initial is None
    assert compiled[1].full_phrase == compiled[1].word


def test_plan_single_clause_gets_both_adjuncts():
    plan = TranslationPlan(clauses=[_clause()], register=Register.CGT)
    compiled = MorphologicalCompiler().compile_plan(plan)
    assert compiled[0].register_initial == "hu"
    assert compiled[0].register_final == "hui"
    assert compiled[0].full_phrase.startswith("hu ")
    assert compiled[0].full_phrase.endswith(" hui")
