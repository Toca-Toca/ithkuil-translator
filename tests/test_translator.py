"""Unit and integration tests for English -> New Ithkuil (Ithkuil IV) translator."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import xml.etree.ElementTree as ET

import pytest
from pydantic import ValidationError

from ithkuil_translator.cli import main as cli_main
from ithkuil_translator.lexicon import load_roots_json, lookup_affix, lookup_root
from ithkuil_translator.morphology import MorphologicalCompiler
from ithkuil_translator.parser import GeminiSemanticParser, LlamaCppSemanticParser, OfflineHeuristicParser, SemanticParser
from ithkuil_translator.schemas import (
    AgencyIntent,
    Aspect,
    Case,
    EmotionValence,
    Essence,
    Evidentiality,
    Formative,
    Function,
    Mood,
    PartOfSpeech,
    TranslationPlan,
    Version,
)
from ithkuil_translator.svg_script import render_formative_svg, render_sentence_png, render_sentence_svg


def test_translation_plan_schema_validation():
    plan_payload = {
        "clauses": [
            {
                "root_concept": "hunger",
                "part_of_speech": "VERB",
                "function": "STA",
                "intensity": "EXTREME",
                "polarity": "POSITIVE",
                "temporal_context": "PRESENT",
                "agency_intent": "NEUTRAL",
                "case": "THM",
                "referent": "1m",
                "referent_case": "DAT",
            },
            {
                "root_concept": "eat",
                "part_of_speech": "VERB",
                "function": "DYN",
                "intensity": "NORMAL",
                "polarity": "NEGATIVE",
                "temporal_context": "PAST",
                "agency_intent": "NEUTRAL",
                "case": "EFF",
                "referent": "1m",
                "referent_case": "ACT",
            },
        ],
        "discourse_notes": "Hungry due to not eating yesterday",
    }
    plan = TranslationPlan.model_validate(plan_payload)
    assert len(plan.clauses) == 2
    assert plan.clauses[0].root_concept == "hunger"
    assert plan.clauses[0].intensity == "EXTREME"
    assert plan.clauses[1].polarity == "NEGATIVE"
    assert plan.clauses[1].temporal_context == "PAST"
    assert plan.clauses[1].case == Case.EFF

    with pytest.raises(ValidationError):
        Formative.model_validate({"root_concept": "eat", "intensity": "ULTRA"})


def test_english_lemmatizer_in_lexicon():
    assert lookup_root("hungry").cr == "fn"
    assert not lookup_root("hungry").is_neologism
    assert not lookup_root("dropped").is_neologism
    assert not lookup_root("shattered").is_neologism
    assert not lookup_root("regretted").is_neologism
    assert not lookup_root("warned").is_neologism
    assert not lookup_root("saved").is_neologism


def test_offline_heuristic_parser_english_hunger_eat():
    parser = OfflineHeuristicParser()
    plan = parser.parse_plan("I am extremely hungry because I didn't eat yesterday")
    assert len(plan.clauses) == 2
    c1, c2 = plan.clauses
    assert c1.root_concept == "hunger"
    assert c1.intensity == "EXTREME"
    assert c1.agency_intent == AgencyIntent.NEUTRAL
    assert c1.referent == "1m"

    assert c2.root_concept == "eat"
    assert c2.polarity == "NEGATIVE"
    assert c2.temporal_context == "PAST"
    assert c2.case == Case.EFF
    assert c2.evidentiality == Evidentiality.EXPERIENTIAL
    assert c2.mood == Mood.FAC


def test_offline_heuristic_parser_english_accidental():
    parser = OfflineHeuristicParser()
    spec = parser.parse_single(
        "Unfortunately, Budi apparently accidentally dropped the glass yesterday."
    )
    assert spec.root_concept == "drop"
    assert spec.part_of_speech == PartOfSpeech.VERB
    assert spec.version == Version.CPT
    assert spec.agency_intent == AgencyIntent.ACCIDENTAL
    assert spec.evidentiality == Evidentiality.INFERENCE
    assert spec.mood == Mood.DUB
    assert spec.emotion_valence == EmotionValence.REGRET


def test_semantic_parser_with_mock_ollama_and_retry():
    bad_response = {"message": {"content": "```json\n{\"clauses\": [{\"root_concept\": \"eat\", \"mood\": \"BAD\"}]}\n```"}}
    good_payload = {
        "clauses": [
            {
                "root_concept": "hunger",
                "intensity": "EXTREME",
                "polarity": "POSITIVE",
                "temporal_context": "PRESENT",
                "agency_intent": "NEUTRAL",
                "case": "THM",
            }
        ]
    }
    good_response = {"message": {"content": f"```json\n{json.dumps(good_payload)}\n```"}}

    mock_client = MagicMock()
    mock_client.chat.side_effect = [bad_response, good_response]

    with patch("ithkuil_translator.parser.ollama.Client", return_value=mock_client):
        parser = SemanticParser(model="qwen2.5:7b", max_retries=1)
        plan = parser.parse_plan("I am extremely hungry")

    assert len(plan.clauses) == 1
    assert plan.clauses[0].root_concept == "hunger"
    assert plan.clauses[0].intensity == "EXTREME"
    assert mock_client.chat.call_count == 2


def test_morphological_compiler_slot_vii_and_referentials():
    compiler = MorphologicalCompiler()
    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="hunger",
                function=Function.STA,
                intensity="EXTREME",
                polarity="POSITIVE",
                temporal_context="PRESENT",
                case=Case.THM,
                referent="1m",
                referent_case=Case.DAT,
            ),
            Formative(
                root_concept="eat",
                function=Function.DYN,
                intensity="NORMAL",
                polarity="NEGATIVE",
                temporal_context="PAST",
                case=Case.EFF,
                referent="1m",
                referent_case=Case.ACT,
            ),
        ]
    )
    compiled = compiler.compile_plan(plan)
    assert len(compiled) == 2
    assert compiled[0].referential.word == "lü"  # 1m + official DAT=ü
    assert "üţm" in compiled[0].word   # Official ITY.D8 (extreme intensity)
    assert compiled[1].referential.word == "lo"
    assert ("öräkt" in compiled[1].word or "ôräkt" in compiled[1].word)  # Official NEG.D6 + TPP.D2 (antepenultimate framed)


def test_svg_and_png_generators(tmp_path: Path):
    compiler = MorphologicalCompiler()
    parser = OfflineHeuristicParser()
    plan = parser.parse_plan("I am extremely hungry because I didn't eat yesterday")
    compiled = compiler.compile_plan(plan)

    single_svg = render_formative_svg(compiled[0])
    assert ET.fromstring(single_svg).tag.endswith("svg")

    multi_svg = render_sentence_svg(compiled, title="Script Test")
    assert ET.fromstring(multi_svg).tag.endswith("svg")

    png_out = render_sentence_png(compiled, tmp_path / "test.png", title="PNG Test")
    assert png_out.exists()
    assert png_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Verify 8-per-row grid wrapping for 10 formatives (1..10)
    from PIL import Image

    num_plan = parser.parse_plan("1 2 3 4 5 6 7 8 9 10")
    num_compiled = compiler.compile_plan(num_plan)
    grid_svg = render_sentence_svg(num_compiled, title="1..10 Grid")
    root_el = ET.fromstring(grid_svg)
    assert int(root_el.attrib["width"]) == 28 * 2 + 156 * 8
    assert int(root_el.attrib["height"]) > 400

    grid_png = render_sentence_png(num_compiled, tmp_path / "grid.png", title="1..10 Grid")
    with Image.open(grid_png) as im:
        assert im.size[0] == (28 * 2 + 156 * 8) * 2
        assert im.size[1] > 800


def test_cli_offline_end_to_end(tmp_path: Path, capsys):
    png_out = tmp_path / "test.png"
    rc = cli_main(
        [
            "I am extremely hungry because I didn't eat yesterday",
            "--offline",
            "--svg",
            str(png_out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Formative #1" in captured
    assert "Formative #2" in captured
    assert png_out.exists()


def test_llamacpp_guardrails_and_custom_roots(tmp_path: Path):
    hallucinated_payload = {
        "clauses": [
            {
                "root_concept": "hunger",
                "function": "STA",
                "essence": "RPV",
                "intensity": "EXTREME",
                "evidentiality": "EXPERIENTIAL",
                "mood": "FAC",
                "case": "THM",
            },
            {
                "root_concept": "eat",
                "function": "DYN",
                "essence": "RPV",
                "polarity": "NEGATIVE",
                "temporal_context": "PAST",
                "evidentiality": "HEARSAY",
                "mood": "SUB",
                "case": "EFF",
            },
        ]
    }
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps(hallucinated_payload)}}]}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("ithkuil_translator.parser.urllib.request.urlopen", return_value=mock_resp):
        parser = LlamaCppSemanticParser(base_url="http://127.0.0.1:8080")
        plan = parser.parse_plan("I am extremely hungry because I didn't eat yesterday")

    assert plan.clauses[0].essence == Essence.NRM
    assert plan.clauses[1].evidentiality == Evidentiality.EXPERIENTIAL
    assert plan.clauses[1].mood == Mood.FAC
    assert plan.clauses[0].referent == "1m"

    custom_json = tmp_path / "extra_roots.json"
    custom_json.write_text(json.dumps([{"cr": "žk", "meaning": "telescope"}]), encoding="utf-8")
    assert load_roots_json(custom_json) == 1
    assert not lookup_root("telescope").is_neologism


def test_gemini_parser_with_mock_http():
    good_payload = {
        "clauses": [
            {
                "root_concept": "drop",
                "function": "DYN",
                "temporal_context": "PAST",
                "agency_intent": "ACCIDENTAL",
                "evidentiality": "INFERENCE",
                "mood": "DUB",
                "emotion_valence": "REGRET",
                "case": "ACT",
            },
            {
                "root_concept": "break",
                "function": "DYN",
                "temporal_context": "PAST",
                "case": "THM",
            },
        ]
    }
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps(good_payload)}}]}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("ithkuil_translator.parser.urllib.request.urlopen", return_value=mock_resp):
        parser = GeminiSemanticParser(model="gemini-3.5-flash-lite", api_key="test-key")
        plan = parser.parse_plan("Apparently Budi accidentally dropped the glass until it broke.")

    assert len(plan.clauses) == 2
    assert plan.clauses[0].root_concept == "drop"
    assert plan.clauses[0].agency_intent == AgencyIntent.ACCIDENTAL
    assert plan.clauses[1].root_concept == "break"


def test_official_number_roots_one_to_ten():
    parser = OfflineHeuristicParser()
    compiler = MorphologicalCompiler()
    plan = parser.parse_plan("1 2 3 4 5 6 7 8 9 10")
    assert len(plan.clauses) == 10
    compiled = compiler.compile_plan(plan)
    assert all(not c.root_entry.is_neologism for c in compiled)
    assert [c.root_entry.cr for c in compiled] == [
        "ll", "ks", "z", "pš", "st", "cp", "ns", "čk", "lẓ", "j"
    ]


def test_past_guardrail_aspect_cases_affixes_and_phonotactics():
    # #1: LLM marks "dropped" as PRESENT despite "last night"
    payload = {
        "clauses": [
            {
                "root_concept": "drop",
                "function": "DYN",
                "temporal_context": "PRESENT",
                "agency_intent": "ACCIDENTAL",
                "case": "ERG",
                "source_token": "last night Budi accidentally dropped my glass",
            },
            {
                "root_concept": "caution",
                "function": "DYN",
                "temporal_context": "PRESENT",
                "case": "INS",
                "extra_affixes": ["FRQ"],
                "source_token": "I had warned him repeatedly",
            },
        ]
    }
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps(payload)}}]}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("ithkuil_translator.parser.urllib.request.urlopen", return_value=mock_resp):
        parser = GeminiSemanticParser(model="gemini-3.5-flash-lite", api_key="test-key")
        plan = parser.parse_plan("Last night Budi accidentally dropped my glass, even though I had warned him repeatedly.")

    assert plan.clauses[0].temporal_context == "PAST"
    assert plan.clauses[1].temporal_context == "PAST"
    assert plan.clauses[1].aspect == Aspect.HAB

    # #2 & #3: Compiler emits Vn=u (HAB), extra_affix arp (FRQ), h elision, and INS=ä
    assert lookup_affix("FRQ") == ("rp", "FRQ:rp")
    compiler = MorphologicalCompiler()
    compiled = compiler.compile_plan(plan)
    assert compiled[0].slots["Slot VIII (VnCn - Aspect/Mood)"].startswith("∅")
    assert "uh" in compiled[1].word  # HAB Vn=u + FAC h
    assert ("arp" in compiled[1].word or "árp" in compiled[1].word)  # FRQ affix from affixes.json

    # Test CNT aspect (Vn=o) + extra_affixes with explicit degree (TME:D7 -> okm)
    cnt_spec = Formative(
        root_concept="study",
        aspect=Aspect.CNT,
        temporal_context="PAST",
        extra_affixes=["TME:D7"],
        case=Case.ACT,
    )
    cnt_compiled = compiler.compile_formative(cnt_spec)
    assert "okm" in cnt_compiled.word
    assert "oh" in cnt_compiled.word


def test_referent_no_cross_sentence_leakage():
    """Pronouns from another sentence must not leak into an unrelated clause."""
    parser = OfflineHeuristicParser()
    plan = parser.parse_plan("The rain was tapping the window. Are you still listening?")
    rain_clause = plan.clauses[0]
    assert rain_clause.referent != "2m", (
        f"Pronoun leakage: referent={rain_clause.referent!r}"
    )


def test_irregular_past_found_temporal():
    """'found' must trigger temporal_context=PAST instead of PRESENT."""
    from ithkuil_translator.parser import _normalize_plan_semantics

    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="find",
                temporal_context="PRESENT",
                case=Case.ACT,
                source_token="Clara finally found the signal",
            )
        ]
    )
    result = _normalize_plan_semantics(plan, "Clara finally found the signal")
    assert result.clauses[0].temporal_context == "PAST"


def test_listen_alias_resolves_to_official_root():
    """'listen' must resolve via alias to 'hear' (official root Cr=c)."""
    entry = lookup_root("listen")
    assert not entry.is_neologism
    assert entry.cr == "c", f"Expected Cr 'c' for 'listen', got: {entry.cr!r}"


def test_tap_alias_resolves_to_official_root():
    """'tap' must resolve via alias to 'strike' (official root)."""
    entry = lookup_root("tap")
    assert not entry.is_neologism


def test_per_sentence_split_story_mode():
    """Multi-sentence story (>=3 sentences) must yield >= 4 formatives including bold markdown."""
    from ithkuil_translator.cli import _split_sentences, _parse_with_sentence_split

    story = (
        "The rain was tapping the window. "
        "Clara found the signal. "
        "It was a question: **Are you still listening?** "
        "She listened carefully to the chime."
    )
    sentences = _split_sentences(story)
    assert len(sentences) == 4, f"Expected 4 sentences, got: {sentences}"

    parser = OfflineHeuristicParser()
    plan = _parse_with_sentence_split(parser, story)
    assert len(plan.clauses) >= 4, (
        f"Expected >= 4 clauses for 4-sentence story, got: {len(plan.clauses)}"
    )


def test_wasnt_and_homonym_and_participial_guardrails():
    """Guardrails handle wasn't -> PAST, VERB homonyms (watch/type), and participial sub-clauses."""
    from ithkuil_translator.parser import _normalize_plan_semantics

    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="caution",
                part_of_speech=PartOfSpeech.NOUN,
                temporal_context="PRESENT",
                polarity="NEGATIVE",
                case=Case.THM,
                source_token="It wasn't a warning",
            ),
            Formative(
                root_concept="watch",
                part_of_speech=PartOfSpeech.VERB,
                temporal_context="PRESENT",
                case=Case.ACT,
                source_token="isolating and watching the matrix",
            ),
            Formative(
                root_concept="type",
                part_of_speech=PartOfSpeech.VERB,
                temporal_context="PAST",
                case=Case.ACT,
                referent="1m",  # hallucinated 1m when no "I/me" exists in sentence
                source_token="began typing a reply",
            ),
        ]
    )
    full = "It wasn't a warning. She adjusted the filter, isolating and watching the matrix, and began typing a reply."
    norm = _normalize_plan_semantics(plan, full)
    assert norm.clauses[0].temporal_context == "PAST"
    assert norm.clauses[1].temporal_context == "PAST"
    assert norm.clauses[1].root_concept == "observe"
    assert norm.clauses[2].root_concept == "write"
    assert norm.clauses[2].referent != "1m"

    # LLM aspect='CPT' must promote to version='CPT' and not crash validation
    from ithkuil_translator.parser import _coerce_plan_payload

    coerced = _coerce_plan_payload(
        {"clauses": [{"root_concept": "find", "aspect": "CPT", "source_token": "found it"}]},
        "found it",
    )
    assert coerced.clauses[0].version == Version.CPT
    assert coerced.clauses[0].aspect == Aspect.NONE
    assert lookup_root("move").is_neologism is False
    assert lookup_root("leave").is_neologism is False
    assert lookup_root("repeat").is_neologism is False


def test_extra_affixes_string_coercion_and_alnum_sequence():
    """Empty/CSV extra_affixes must coerce cleanly, and 1..100 + a..z must compile via fast-path + TNX."""
    from ithkuil_translator.parser import _coerce_plan_payload

    coerced = _coerce_plan_payload(
        {"clauses": [{"root_concept": "eat", "extra_affixes": "", "source_token": "eat"}]},
        "eat",
    )
    assert coerced.clauses[0].extra_affixes == []

    coerced_csv = _coerce_plan_payload(
        {"clauses": [{"root_concept": "eat", "extra_affixes": "FRQ:D3, TME:D7", "source_token": "eat"}]},
        "eat",
    )
    assert coerced_csv.clauses[0].extra_affixes == ["FRQ:D3", "TME:D7"]

    tokens = [str(i) for i in range(1, 101)] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    seq_text = " ".join(tokens)
    parser = LlamaCppSemanticParser(base_url="http://127.0.0.1:9999")  # fast-path never calls server
    plan = parser.parse_plan(seq_text)
    assert len(plan.clauses) == 126
    compiler = MorphologicalCompiler()
    compiled = compiler.compile_plan(plan)
    # 1..100 must all use official roots (0 neologisms for numbers; TNX for 11..99)
    assert all(not c.root_entry.is_neologism for c in compiled[:100])
    assert "ars" in compiled[10].word   # 11 = 1 + TNX:D1 (ars)
    assert "urs" in compiled[98].word   # 99 = 9 + TNX:D9 (urs)
    assert compiled[99].root_entry.cr == "gz"  # 100 = gz


def test_cli_save_api_key_and_missing_key_error(tmp_path: Path, monkeypatch, capsys):
    """Passing --api-key without text saves GEMINI_API_KEY to .env; missing key returns exit 1 cleanly."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    rc = cli_main(["--api-key", "fake-demo-key-123"])
    assert rc == 0
    env_file = tmp_path / ".env"
    assert env_file.exists()
    assert "GEMINI_API_KEY=fake-demo-key-123" in env_file.read_text(encoding="utf-8")

    # Verify update-in-place preserves other entries
    env_file.write_text("OTHER_VAR=keep\nGEMINI_API_KEY=old\n", encoding="utf-8")
    assert cli_main(["--api-key", "new-key-456"]) == 0
    content = env_file.read_text(encoding="utf-8")
    assert "OTHER_VAR=keep" in content
    assert "GEMINI_API_KEY=new-key-456" in content

    # Verify clean error message (exit code 1) when key is absent
    env_file.unlink()
    with patch("ithkuil_translator.parser._resolve_gemini_api_key", return_value=None):
        assert cli_main(["Hello", "--gemini"]) == 1
        assert "GEMINI_API_KEY not found" in capsys.readouterr().err


def test_decompiler_greeting_and_roundtrip_morphology():
    """New Ithkuil -> English decompiler accurately decodes slots, affixes, biases, and round-trips."""
    from ithkuil_translator.decompiler import decompile_sentence

    dec = decompile_sentence("attulurjó gzz sü afţalá")
    assert len(dec.formatives) == 2
    assert dec.formatives[0].root_entry.cr == "tt"
    assert dec.formatives[0].spec.agency_intent == AgencyIntent.DELIBERATE
    assert dec.formatives[0].spec.emotion_valence == EmotionValence.JOY
    assert dec.formatives[1].spec.referent == "2m"
    assert dec.formatives[1].spec.referent_case == Case.DAT
    assert dec.formatives[1].root_entry.cr == "fţ"
    assert dec.formatives[1].spec.evidentiality == Evidentiality.EXPERIENTIAL
    assert dec.formatives[1].spec.illocution.value == "ASR"
    assert "?" not in dec.literal_english

    # Round-trip complex compiled sentences back through decompiler & re-compiler
    compiler = MorphologicalCompiler()
    complex_specs = [
        Formative(
            root_concept="study",
            aspect=Aspect.CNT,
            temporal_context="PAST",
            agency_intent=AgencyIntent.DELIBERATE,
            extra_affixes=["TME:D7"],
            case=Case.ACT,
            referent="1m",
            referent_case=Case.ACT,
        ),
        Formative(
            root_concept="eat",
            version=Version.CPT,
            polarity="NEGATIVE",
            temporal_context="PAST",
            mood=Mood.SUB,
            essence=Essence.RPV,
            case=Case.EFF,
            referent="1m",
            referent_case=Case.ACT,
        ),
        Formative(
            root_concept="hunger",
            function=Function.STA,
            intensity="EXTREME",
            emotion_valence=EmotionValence.REGRET,
            case=Case.THM,
            referent="1m",
            referent_case=Case.DAT,
        ),
    ]
    compiled = [compiler.compile_formative(s) for s in complex_specs]
    ithkuil_text = " ".join(c.full_phrase for c in compiled)
    re_decoded = decompile_sentence(ithkuil_text)
    assert len(re_decoded.formatives) == 3
    for orig, dec_item in zip(compiled, re_decoded.formatives):
        recompiled = compiler.compile_formative(dec_item.spec)
        assert recompiled.full_phrase == orig.full_phrase

    # Verify primary roots resolve accurately for hungry / eat
    dec_hungry = decompile_sentence("lü afnalüţmá lo âtxulöräktö")
    assert "hungry" in dec_hungry.natural_english.lower()
    assert "didn't eat" in dec_hungry.natural_english.lower()


def test_decompiler_numbers_zero_to_hundred():
    """Numbers 0..10, 11..99 (TNX), and 100 must decompile back to exact digits."""
    from ithkuil_translator.decompiler import decompile_sentence

    parser = OfflineHeuristicParser()
    compiler = MorphologicalCompiler()
    plan = parser.parse_plan("0 1 2 10 11 25 50 99 100")
    compiled = compiler.compile_plan(plan)
    text = " ".join(c.full_phrase for c in compiled)

    dec = decompile_sentence(text)
    assert [f.literal_english for f in dec.formatives] == ["0", "1", "2", "10", "11", "25", "50", "99", "100"]


def test_neologism_no_collision_and_stative_verbs():
    """Neologisms never collide with official Cr roots (e.g. 'vr'), and name/hear STA read naturally."""
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.lexicon import ROOT_LEXICON

    official_crs = {e.cr for e in ROOT_LEXICON.values()}
    neo = lookup_root("zzq_unlikely_neologism_xyz")
    assert neo.is_neologism
    assert neo.cr not in official_crs

    # 'call' resolves to official root 'name' (dn), and 'learn' resolves to 'study' (rţt)
    assert lookup_root("call").cr == "dn"
    assert lookup_root("learn").cr == "rţt"

    dec = decompile_sentence("lü adnalá so adnulurjó zü acaloţmé gzz")
    assert "I am named." in dec.natural_english
    assert "It apparently sounds strongly (joyfully)." in dec.natural_english


def test_cli_to_en_offline_and_mock_gemini(capsys):
    """CLI --to-en is 100% deterministic pure Python by default and supports optional --llm-polish."""
    rc = cli_main(["attulurjó gzz sü afţalá", "--to-en"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "NEW ITHKUIL (ITHKUIL IV) -> ENGLISH DECOMPILATION" in out
    assert out.index("--- Formative #1:") < out.index("=== NEW ITHKUIL (ITHKUIL IV) -> ENGLISH DECOMPILATION ===")
    assert "Greetings joyfully! You are adequate." in out
    assert "Slot III (Cr - Root): tt" in out

    # Passing --gemini without --llm-polish stays 100% deterministic Python (no LLM call)
    rc_det = cli_main(["attuló sü ažfaleí", "--to-en", "--gemini"])
    assert rc_det == 0
    out_det = capsys.readouterr().out
    assert "Greetings! How are you?" in out_det

    # Explicit --llm-polish uses the selected LLM backend
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps({"english": "Hi! How are you doing?", "notes": "Joyful greeting"})}}]}
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("ithkuil_translator.parser.urllib.request.urlopen", return_value=mock_resp):
        rc2 = cli_main(["attulurjó gzz sü afţalá", "--to-en", "--gemini", "--llm-polish", "--api-key", "test-key"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Hi! How are you doing?" in out2


def test_interrogative_irg_vk_roundtrip():
    """Questions get official Slot IX Vk='ei' (eí) and decompile back as IRG questions."""
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.schemas import Illocution

    compiler = MorphologicalCompiler()
    q_spec = Formative(
        root_concept="healthiness",
        function=Function.STA,
        illocution=Illocution.IRG,
        referent="2m",
        referent_case=Case.DAT,
    )
    compiled = compiler.compile_formative(q_spec)
    assert compiled.full_phrase.endswith("eí")
    assert "Vk:IRG" in compiled.slots["Slot IX (Vc/Vk - Case/Validation)"]

    dec = decompile_sentence(f"attulurjó gzz {compiled.full_phrase}")
    assert len(dec.formatives) == 2
    assert dec.formatives[0].spec.case == Case.ACT
    assert dec.formatives[1].spec.illocution == Illocution.IRG
    assert dec.formatives[1].root_entry.cr == "žf"
    assert dec.formatives[1].literal_english.endswith("?")

    # Verify offline parser flags questions as IRG automatically
    plan = OfflineHeuristicParser().parse_plan("How are you?")
    assert plan.clauses[0].illocution == Illocution.IRG


def test_carrier_adjunct_proper_nouns_roundtrip():
    """Proper names compile via official Carrier Adjunct (hl+Vc) and round-trip cleanly."""
    from ithkuil_translator.decompiler import decompile_sentence

    parser = OfflineHeuristicParser()
    compiler = MorphologicalCompiler()
    plan = parser.parse_plan("Hi, my name is Yanto, you can call me Tacco")
    assert plan.clauses[1].proper_noun == "Yanto"
    assert plan.clauses[2].proper_noun == "Tacco"

    compiled = compiler.compile_plan(plan)
    ith_phrase = " ".join(c.full_phrase for c in compiled)
    assert "hla Yanto" in ith_phrase
    assert "hla Tacco" in ith_phrase

    dec = decompile_sentence(ith_phrase)
    assert dec.formatives[1].spec.proper_noun == "Yanto"
    assert dec.formatives[2].spec.proper_noun == "Tacco"
    assert "Yanto" in dec.natural_english
    assert "Tacco" in dec.natural_english

    # Agentive proper noun (e.g. Budi) uses hlo (ACT/ERG) and becomes subject in English
    budi_spec = Formative(
        root_concept="drop",
        function=Function.DYN,
        temporal_context="PAST",
        agency_intent=AgencyIntent.ACCIDENTAL,
        case=Case.ERG,
        proper_noun="Budi",
        proper_noun_case=Case.ACT,
    )
    budi_compiled = compiler.compile_formative(budi_spec)
    assert "hlo Budi" in budi_compiled.full_phrase
    budi_dec = decompile_sentence(budi_compiled.full_phrase)
    assert budi_dec.formatives[0].spec.proper_noun == "Budi"
    assert "Budi accidentally dropped" in budi_dec.natural_english


def test_interest_curiosity_and_neologism_persistence():
    """Interest, curiosity, and neologisms must resolve consistently in both compiler and decompiler."""
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.lexicon import lookup_root

    # 'interest' and 'curiosity' now map to official roots without neologisms
    root_interest = lookup_root("interest")
    assert root_interest.cr == "ļc"
    assert not root_interest.is_neologism

    # User's previous sentence with 'kg' and 'kvw' decompiles to natural English
    dec = decompile_sentence("lňü akgalüţmeí gzz lňü akvwalüţmäktá gzz")
    assert "interested" in dec.natural_english.lower()
    assert "cool" in dec.natural_english.lower()

    # Guardrail prevents 'today' from leaking 1st-person pronoun '1p'
    parser = OfflineHeuristicParser()
    plan = parser.parse_plan("Today is very interesting, right? the project we made was very cool")
    assert plan.clauses[0].referent is None


def test_dual_referential_transitive_clauses():
    """Transitive clauses with subject and object referentials must compile and decompile accurately."""
    from ithkuil_translator.decompiler import decompile_sentence

    parser = OfflineHeuristicParser()
    compiler = MorphologicalCompiler()

    # "I hate you" compiles to dual referentials: lü affxalá sa
    plan = parser.parse_plan("I hate you")
    assert plan.clauses[0].referent == "1m"
    assert plan.clauses[0].object_referent == "2m"
    compiled = compiler.compile_plan(plan)
    phrase = compiled[0].full_phrase
    assert "lü" in phrase
    assert "sa" in phrase
    assert "affxalá" in phrase

    # Decompilation of "lü affxalá sa" produces "I hate you."
    dec = decompile_sentence(phrase)
    assert dec.formatives[0].spec.referent == "1m"
    assert dec.formatives[0].spec.object_referent == "2m"
    assert "I hate you" in dec.natural_english

    # Decompilation of "lo asčularjäktó zo" produces "I accidentally broke it."
    dec_broke = decompile_sentence("lo asčularjäktó zo")
    assert dec_broke.formatives[0].spec.referent == "1m"
    assert dec_broke.formatives[0].spec.object_referent == "3mi"
    assert "I accidentally broke it" in dec_broke.natural_english


def test_relational_noun_phrases_and_copula():
    """Relational noun phrases (X of Y) and copular equivalence (be / is not) round-trip accurately."""
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.lexicon import lookup_root

    root_evidence = lookup_root("evidence")
    assert root_evidence.cr == "mţt"

    root_absence = lookup_root("absence")
    assert root_absence.cr == "r"

    root_equiv = lookup_root("equivalence")
    assert root_equiv.cr == "č"

    # "The absence of evidence is not evidence of absence."
    # Ithkuil: arala amţtalai ačulörá amţtala aralai
    phrase = "arala amţtalai ačulörá amţtala aralai"
    dec = decompile_sentence(phrase)
    assert len(dec.formatives) == 5
    assert dec.formatives[0].spec.case == Case.THM
    assert dec.formatives[1].spec.case == Case.POS
    assert str(dec.formatives[2].spec.polarity) in ("NEGATIVE", "Polarity.NEGATIVE")
    assert dec.formatives[3].spec.case == Case.THM
    assert dec.formatives[4].spec.case == Case.POS
    assert "Absence of evidence is not evidence of absence" in dec.natural_english


def test_all_68_cases_switch_reference_and_case_frames():
    """Verify all 68 official cases, Obv/Rdp switch-reference, and antepenultimate Case-Frames round-trip."""
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.morphology import SLOT_IX_VC
    from ithkuil_translator.schemas import CaseScope

    compiler = MorphologicalCompiler()

    # 1. All 68 official cases + aliases compile cleanly and decode uniquely
    for c in Case:
        assert c in SLOT_IX_VC, f"Missing Vc mapping for {c}"
        spec = Formative(
            root_concept="book",
            part_of_speech=PartOfSpeech.NOUN,
            function=Function.STA,
            case=c,
        )
        compiled = compiler.compile_formative(spec)
        dec = decompile_sentence(compiled.full_phrase)
        assert len(dec.formatives) == 1
        # Check non-alias official cases map back identically
        if c not in (Case.ERG,):  # ERG shares 'o' with legacy ACT alias
            assert dec.formatives[0].spec.case == c, f"Case mismatch for {c}: got {dec.formatives[0].spec.case}"

    # 2. Switch-reference anaphora: 3ma (mo) vs 3ob (llo) vs 3rdp (thü) + SWR affix
    obv_spec = Formative(
        root_concept="correct",
        function=Function.DYN,
        temporal_context="PAST",
        referent="3ma",
        referent_case=Case.ACT,
        object_referent="3ob",
        object_referent_case=Case.ACT,
        is_framed=True,
        case=Case.RLT,
    )
    obv_compiled = compiler.compile_formative(obv_spec)
    assert obv_compiled.stress == "antepenultimate (FRAMED VERB)"
    assert "llo" in obv_compiled.full_phrase
    assert "u'u" in obv_compiled.word

    rdp_spec = Formative(
        root_concept="mistake",
        function=Function.STA,
        temporal_context="PAST",
        referent="3rdp",
        referent_case=Case.DAT,
        is_framed=True,
        case=Case.THM,
        case_scope=CaseScope.CCA,
    )
    rdp_compiled = compiler.compile_formative(rdp_spec)
    assert rdp_compiled.stress == "antepenultimate (FRAMED VERB)"
    assert "thü" in rdp_compiled.full_phrase
    assert "hl" in rdp_compiled.word  # CaseScope.CCA

    # 3. Round-trip framed relative + complement sentence
    framed_phrase = f"{obv_compiled.full_phrase} {rdp_compiled.full_phrase}"
    dec_framed = decompile_sentence(framed_phrase)
    assert len(dec_framed.formatives) == 2
    assert dec_framed.formatives[0].spec.is_framed is True
    assert dec_framed.formatives[0].spec.case == Case.RLT
    assert dec_framed.formatives[0].spec.object_referent == "3ob"
    assert dec_framed.formatives[1].spec.is_framed is True
    assert dec_framed.formatives[1].spec.case == Case.THM
    assert dec_framed.formatives[1].spec.case_scope == CaseScope.CCA
    assert dec_framed.formatives[1].spec.referent == "3rdp"
    assert "who/which" in dec_framed.natural_english.lower()
    assert "that" in dec_framed.natural_english.lower()

    # 4. Official Concessive (CON = -öe) on framed/noun clauses
    con_spec = Formative(
        root_concept="know",
        polarity="NEGATIVE",
        is_framed=True,
        case=Case.CON,
        referent="1p",
        referent_case=Case.DAT,
    )
    con_compiled = compiler.compile_formative(con_spec)
    assert "öe" in con_compiled.word
    dec_con = decompile_sentence(con_compiled.full_phrase)
    assert dec_con.formatives[0].spec.case == Case.CON
    assert dec_con.formatives[0].spec.is_framed is True
    assert "although" in dec_con.natural_english.lower()


def test_zsnout_oracle_validation_and_script(tmp_path: Path):
    """Compiled sentences must pass official @zsnout/ithkuil parser validation and SVG script rendering."""
    import shutil
    import subprocess

    validator_dir = Path(__file__).resolve().parents[1] / "tools" / "zsnout-validator"
    validate_js = validator_dir / "validate.mjs"
    if not (shutil.which("node") and validate_js.exists() and (validator_dir / "node_modules" / "@zsnout" / "ithkuil").exists()):
        pytest.skip("@zsnout/ithkuil validator not installed")

    parser = OfflineHeuristicParser()
    compiler = MorphologicalCompiler()

    test_inputs = [
        "I am extremely hungry because I didn't eat yesterday",
        "I hate you",
        "Hi, my name is Yanto, you can call me Tacco",
    ]
    for text in test_inputs:
        plan = parser.parse_plan(text)
        compiled = compiler.compile_plan(plan)
        ithkuil_phrase = " ".join(c.full_phrase for c in compiled)
        res = subprocess.run(
            ["node", str(validate_js), "--validate", ithkuil_phrase],
            cwd=str(validator_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        data = json.loads(res.stdout)
        assert data["ok"] is True, f"zSnout rejected '{ithkuil_phrase}': {data}"

    # Verify official Case-Framed & Relational phrases also validate 100% in @zsnout/ithkuil
    framed_spec = Formative(
        root_concept="correct",
        function=Function.DYN,
        temporal_context="PAST",
        referent="3ma",
        referent_case=Case.ACT,
        object_referent="3ob",
        object_referent_case=Case.ACT,
        is_framed=True,
        case=Case.RLT,
    )
    framed_phrase = compiler.compile_formative(framed_spec).full_phrase
    res_frm = subprocess.run(
        ["node", str(validate_js), "--validate", framed_phrase],
        cwd=str(validator_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    frm_data = json.loads(res_frm.stdout)
    assert frm_data["ok"] is True, f"zSnout rejected framed '{framed_phrase}': {frm_data}"

    # Verify official @zsnout/ithkuil SVG calligraphy script generation
    svg_out = tmp_path / "zsnout_script.svg"
    res_svg = subprocess.run(
        ["node", str(validate_js), "--script", "arala amţtalai ačulörá amţtala aralai", "--out", str(svg_out)],
        cwd=str(validator_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    svg_data = json.loads(res_svg.stdout)
    assert svg_data["ok"] is True
    assert svg_data["glyphs"] > 0
    assert svg_out.exists()
    assert "<svg" in svg_out.read_text(encoding="utf-8")


def test_official_ruled_script_svg_png_and_cli(tmp_path: Path) -> None:
    from PIL import Image

    from ithkuil_translator.svg_script import (
        has_official_script_renderer,
        render_official_script_png,
        render_official_script_svg,
    )

    if not has_official_script_renderer():
        pytest.skip("Node.js + @zsnout/ithkuil not available")

    ithkuil_phrase = "arala amţtalai ačulörá amţtala aralai"
    svg_text = render_official_script_svg(ithkuil_phrase, title="Absence of evidence")
    assert 'y1="-35"' in svg_text and 'y1="0"' in svg_text and 'y1="35"' in svg_text
    assert "<path" in svg_text
    assert "Absence of evidence" in svg_text

    png_std = tmp_path / "std.png"
    png_hw = tmp_path / "hw.png"
    render_official_script_png(ithkuil_phrase, png_std, title="Standard")
    render_official_script_png(ithkuil_phrase, png_hw, title="Handwritten", handwritten=True)
    assert png_std.exists() and png_std.stat().st_size > 5000
    assert png_hw.exists() and png_hw.stat().st_size > 5000
    with Image.open(png_std) as im:
        assert im.width >= 960 and im.height >= 320

    cli_svg = tmp_path / "cli_out.svg"
    cli_grid = tmp_path / "cli_grid.svg"
    rc1 = cli_main([ithkuil_phrase, "--to-en", "--svg", str(cli_svg)])
    rc2 = cli_main(["I study.", "--offline", "--script-style", "grid", "--svg", str(cli_grid)])
    assert rc1 == 0 and rc2 == 0
    assert 'y1="0"' in cli_svg.read_text(encoding="utf-8")
    grid_svg = cli_grid.read_text(encoding="utf-8")
    assert 'y1="-35"' not in grid_svg
    assert "arţtuló" in grid_svg


def test_legal_boilerplate_guardrails_chunking_and_decompiler_grammar() -> None:
    from ithkuil_translator.cli import _chunk_text_segments
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.parser import _extract_proper_noun, _normalize_plan_semantics
    from ithkuil_translator.schemas import TranslationPlan

    # ALL-CAPS boilerplate must NOT be extracted as person proper nouns
    assert _extract_proper_noun("THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY") is None
    assert _extract_proper_noun("IN NO EVENT SHALL AUTHORS BE LIABLE") is None
    assert _extract_proper_noun("MIT License Copyright (c) 2026 Tacco") == "Tacco"

    # Passive/present legal participles ("is provided", "is hereby granted") stay PRESENT, not PAST
    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="provide",
                part_of_speech=PartOfSpeech.VERB,
                function=Function.STA,
                temporal_context="PAST",
                proper_noun="WITHOUT",
                source_token="THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY",
            ),
            Formative(
                root_concept="grant",
                part_of_speech=PartOfSpeech.VERB,
                function=Function.DYN,
                temporal_context="PAST",
                proper_noun="IN",
                source_token="Permission is hereby granted to any person obtaining associated files",
            ),
        ]
    )
    norm = _normalize_plan_semantics(
        plan,
        "Permission is hereby granted. THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY.",
    )
    assert norm.clauses[0].temporal_context == "PRESENT"
    assert norm.clauses[1].temporal_context == "PRESENT"
    assert norm.clauses[0].proper_noun is None
    assert norm.clauses[1].proper_noun is None

    # Dense legal paragraph chunking keeps every chunk compact (<= 40 words)
    long_text = (
        "Permission is hereby granted, free of charge, to any person obtaining a copy "
        "of this software and associated documentation files, to deal in the Software without "
        "restriction, including without limitation the rights to use, copy, modify, merge, "
        "publish, distribute, sublicense, and sell copies of the Software."
    )
    chunks = _chunk_text_segments(long_text, max_words=28)
    assert len(chunks) >= 2
    assert all(len(c.split()) <= 28 for c in chunks)

    # Decompiler spelling & syntax: permitted, provided, personally responsible, in order that
    compiler = MorphologicalCompiler()
    p_verb = compiler.compile_formative(
        Formative(root_concept="permit", function=Function.DYN, temporal_context="PAST", referent="3ma")
    ).full_phrase
    p_sta = compiler.compile_formative(
        Formative(root_concept="provide", function=Function.STA, temporal_context="PRESENT")
    ).full_phrase
    p_liab = compiler.compile_formative(
        Formative(root_concept="liability", function=Function.STA, polarity="NEGATIVE", temporal_context="FUTURE", referent="3ma")
    ).full_phrase
    assert "permitted" in decompile_sentence(p_verb).natural_english.lower()
    assert "provided" in decompile_sentence(p_sta).natural_english.lower()
    assert "will not be personally responsible" in decompile_sentence(p_liab).natural_english.lower()
    p_mod = compiler.compile_formative(
        Formative(root_concept="modify", function=Function.DYN, referent="3ma")
    ).full_phrase
    p_mit = compiler.compile_formative(
        Formative(root_concept="license", part_of_speech=PartOfSpeech.NOUN, function=Function.STA, proper_noun="MIT")
    ).full_phrase
    assert "modifies" in decompile_sentence(p_mod).natural_english.lower()
    assert "license mit" in decompile_sentence(p_mit).natural_english.lower()


def test_decompiler_coordination_and_chained_relative_and_loc_clauses() -> None:
    from ithkuil_translator.decompiler import decompile_sentence

    c = MorphologicalCompiler()
    w_warranty = c.compile_formative(Formative(root_concept="warranty", part_of_speech=PartOfSpeech.NOUN)).full_phrase
    w_contract = c.compile_formative(Formative(root_concept="contract", part_of_speech=PartOfSpeech.NOUN, case=Case.LOC)).full_phrase
    mit_sample = (
        "asšala aksfulúrju'u zo aztmulúrju'u zo atpsulúrju'u zo aštkulúrju'u "
        f"{w_warranty} arkţálu'u alpzálu'u agmlalôru'u "
        "ňü abldalo agnvaluo ňü avlgalo "
        f"{w_contract} aflrali'a avkšali'a"
    )
    en = decompile_sentence(mit_sample).natural_english
    assert "uses, copies, modifies, merges" in en
    assert "explicit, implicit, is not limited" in en
    assert "They are author or holder" in en
    assert "at contractual agreement, tort, otherwise" in en or "at contract, tort, otherwise" in en
    assert "It is disjunction" not in en


def test_passive_involved_no_past_bleed_and_svg_8_glyphs_per_row(tmp_path: Path) -> None:
    from ithkuil_translator.parser import _normalize_plan_semantics
    from ithkuil_translator.schemas import TranslationPlan
    from ithkuil_translator.svg_script import (
        has_official_script_renderer,
        render_official_script_png,
        render_official_script_svg,
    )

    # Curly apostrophe "it’s" and "to be involved" must NOT leak PAST onto greeting/pleasure
    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="salutation",
                part_of_speech=PartOfSpeech.VERB,
                function=Function.DYN,
                temporal_context="PRESENT",
                source_token="Hello everyone",
            ),
            Formative(
                root_concept="pleasure",
                part_of_speech=PartOfSpeech.NOUN,
                function=Function.STA,
                temporal_context="PRESENT",
                referent="3mi",
                source_token="it’s a pleasure",
            ),
            Formative(
                root_concept="involve",
                part_of_speech=PartOfSpeech.VERB,
                function=Function.STA,
                temporal_context="PRESENT",
                case=Case.PUR,
                is_framed=True,
                source_token="to be involved in software engineering",
            ),
        ]
    )
    norm = _normalize_plan_semantics(
        plan,
        "Hello everyone, it’s a pleasure to be involved in software engineering.",
    )
    assert all(c.temporal_context == "PRESENT" for c in norm.clauses)

    if not has_official_script_renderer():
        pytest.skip("Node.js + @zsnout/ithkuil not available")

    # 11-glyph sentence wraps into 2 vertical rows (8 + 3 glyphs, 10 horizontal guide lines)
    svg = render_official_script_svg("arala amţtalai ačulörá amţtala aralai", title="Wrapped 8-per-row")
    assert svg.count("<line ") == 10
    assert svg.count('transform="translate(') == 2

    png_out = tmp_path / "wrapped_8.png"
    render_official_script_png("arala amţtalai ačulörá amţtala aralai", png_out, title="Wrapped 8-per-row")
    assert png_out.exists() and png_out.stat().st_size > 5000


def test_sentence_initial_adj_proper_noun_filter_and_dates_acronyms() -> None:
    from ithkuil_translator.parser import _extract_proper_noun, _normalize_plan_semantics
    from ithkuil_translator.schemas import TranslationPlan

    # Sentence-initial adjectives/common nouns like "Mysterious" must NOT become Carrier proper nouns
    assert _extract_proper_noun("Mysterious") is None
    assert _extract_proper_noun("Mysterious HTTP requests are flooding my logs.") is None

    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="mystery",
                part_of_speech=PartOfSpeech.NOUN,
                proper_noun="Mysterious",
                case=Case.POS,
                source_token="Mysterious",
            ),
            Formative(
                root_concept="request",
                part_of_speech=PartOfSpeech.NOUN,
                proper_noun="HTTP",
                case=Case.ACT,
                source_token="HTTP requests",
            ),
            Formative(
                root_concept="28",
                part_of_speech=PartOfSpeech.NOUN,
                case=Case.THM,
                source_token="28",
            ),
            Formative(
                root_concept="2026",
                part_of_speech=PartOfSpeech.NOUN,
                case=Case.THM,
                source_token="2026",
            ),
        ]
    )
    norm = _normalize_plan_semantics(plan, "November 28, 2026. Mysterious HTTP requests.")
    assert norm.clauses[0].proper_noun is None
    assert norm.clauses[1].proper_noun == "HTTP"
    assert norm.clauses[2].root_concept in ("8", "eight")
    assert "TNX:D2" in norm.clauses[2].extra_affixes
    assert norm.clauses[3].root_concept == "year"
    assert norm.clauses[3].proper_noun == "2026"


def test_official_new_ithkuil_shortcuts_and_ithkuil_2011_error() -> None:
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.svg_script import has_official_script_renderer

    # Ithkuil 2011 (III) tone diacritics produce a clear, helpful error
    with pytest.raises(ValueError, match="Ithkuil 2011"):
        decompile_sentence("ˉQe ˉkéi'iulöt' izap'alarxondü tu skhal ˉqau.")

    if not has_official_script_renderer():
        pytest.skip("Node.js + @zsnout/ithkuil not available")

    # Official New Ithkuil IV sentence using Slot I w/y shortcuts, Type-2 affixes, ADM, and 2m-POS
    dec = decompile_sentence("Wezvwaušburdóu  yaizxra  sai.")
    assert len(dec.formatives) == 3
    assert "fox" in dec.natural_english.lower()
    assert "your" in dec.natural_english.lower() and "fork" in dec.natural_english.lower()


def test_stability_no_hallucinated_tme_hab_and_project_identity() -> None:
    from ithkuil_translator.lexicon import lookup_root
    from ithkuil_translator.parser import _normalize_plan_semantics
    from ithkuil_translator.schemas import Aspect, TranslationPlan

    assert lookup_root("project").gloss_en == "project"

    plan = TranslationPlan(
        clauses=[
            Formative(
                root_concept="finish",
                function=Function.DYN,
                temporal_context="PAST",
                extra_affixes=["TME:D1", "EXS:D1"],
                source_token="I also finished my weekly project today",
            ),
            Formative(
                root_concept="laughter",
                function=Function.DYN,
                temporal_context="PRESENT",
                aspect=Aspect.HAB,
                source_token="hahaha",
            ),
        ]
    )
    norm = _normalize_plan_semantics(plan, "I also finished my weekly project today, hahaha")
    assert "TME:D1" not in norm.clauses[0].extra_affixes
    assert norm.clauses[1].aspect == Aspect.NONE
    assert norm.clauses[1].temporal_context == "PRESENT"

    # Filler adverb 'also' -> 'addition' standalone clause and unprompted FRQ affixes are dropped
    plan2 = TranslationPlan(
        clauses=[
            Formative(root_concept="addition", source_token="also"),
            Formative(root_concept="week", extra_affixes=["FRQ:D7"], source_token="weekly"),
            Formative(root_concept="laugh", extra_affixes=["FRQ:D5"], source_token="hahaha"),
        ]
    )
    norm2 = _normalize_plan_semantics(plan2, "I also finished my weekly project today, hahaha")
    assert len(norm2.clauses) == 2
    assert all(not any(a.startswith("FRQ:") for a in c.extra_affixes) for c in norm2.clauses)


def test_multi_stem_zsnout_lexicon_today_and_ai_modern_vocabulary(tmp_path: Path, monkeypatch) -> None:
    import ithkuil_translator.lexicon as lex_mod
    from ithkuil_translator.decompiler import decompile_sentence
    from ithkuil_translator.lexicon import NEOLOGISMS_LEXICON, lookup_root
    from ithkuil_translator.parser import _coerce_plan_payload

    # Multi-stem official roots from zSnout: week (ř Stem 2), month (ř Stem 3), laugh (jw Stem 1), software (kţgy Stem 1)
    assert lookup_root("week").cr == "ř" and lookup_root("week").stem == 2
    assert lookup_root("month").cr == "ř" and lookup_root("month").stem == 3
    assert lookup_root("laugh").cr == "jw" and not lookup_root("laugh").is_neologism
    assert lookup_root("software").cr == "kţgy" and not lookup_root("software").is_neologism

    compiler = MorphologicalCompiler()
    week_word = compiler.compile_formative(Formative(root_concept="week", part_of_speech=PartOfSpeech.NOUN, case=Case.POS)).full_phrase
    assert week_word.startswith("eř")
    assert "week" in decompile_sentence(week_word).natural_english.lower()

    # Noun PAST exclusion + 'today' -> day + DCD:D1
    tmp_neo = tmp_path / "neologisms.json"
    monkeypatch.setattr(lex_mod, "_DEFAULT_NEOLOGISMS_PATH", tmp_neo)
    try:
        coerced = _coerce_plan_payload(
            {
                "clauses": [
                    {
                        "root_concept": "finish",
                        "function": "DYN",
                        "temporal_context": "PAST",
                        "referent": "1m",
                        "source_token": "I finished",
                    },
                    {
                        "root_concept": "promptcraft",
                        "part_of_speech": "NOUN",
                        "temporal_context": "PAST",
                        "source_token": "my promptcraft",
                    },
                    {
                        "root_concept": "today",
                        "part_of_speech": "NOUN",
                        "case": "LOC",
                        "source_token": "today",
                    },
                ],
                "modern_vocabulary": {
                    "promptcraft": {"en": "prompt engineering craft", "id": "rekayasa prompt"}
                },
            },
            "I finished my promptcraft today",
        )
        assert coerced.clauses[1].temporal_context == "TIMELESS"
        assert "DCD:D1" in coerced.clauses[2].extra_affixes
        assert "promptcraft" in NEOLOGISMS_LEXICON
        assert NEOLOGISMS_LEXICON["promptcraft"].gloss_id == "rekayasa prompt"
        assert "prompt engineering" in NEOLOGISMS_LEXICON["promptcraft"].gloss_en

        today_word = compiler.compile_formative(coerced.clauses[2]).full_phrase
        assert "today" in decompile_sentence(today_word).natural_english.lower()
    finally:
        NEOLOGISMS_LEXICON.pop("promptcraft", None)













