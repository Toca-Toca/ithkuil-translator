"""CLI for the English -> New Ithkuil (Ithkuil IV) Translator."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

from .decompiler import decompile_sentence
from .lexicon import load_roots_json
from .morphology import MorphologicalCompiler
from .parser import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GGUF_MODEL,
    DEFAULT_LLAMA_SERVER_BIN,
    GeminiSemanticParser,
    LlamaCppSemanticParser,
    OfflineHeuristicParser,
    SemanticParser,
    save_gemini_api_key,
)
from .svg_script import (
    has_official_script_renderer,
    render_official_script_png,
    render_official_script_svg,
    render_sentence_png,
    render_sentence_svg,
)


def _export_script_file(
    out_path: Path,
    ithkuil_text: str,
    compiled_list: list,
    title: str | None = None,
    script_style: str = "auto",
    handwritten: bool = False,
) -> None:
    """Write either an .svg or .png Ithkuil script image using the selected renderer."""
    use_official = script_style == "official" or (
        script_style == "auto" and has_official_script_renderer()
    )
    is_png = out_path.suffix.lower() == ".png"

    if use_official:
        try:
            if is_png:
                render_official_script_png(ithkuil_text, out_path, title=title, handwritten=handwritten)
                print(f"PNG script saved to: {out_path}")
            else:
                svg_content = render_official_script_svg(ithkuil_text, title=title, handwritten=handwritten)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(svg_content, encoding="utf-8")
                print(f"SVG script saved to: {out_path}")
            return
        except Exception as exc:
            if script_style == "official":
                raise
            print(f"[Script Warning] Official renderer fallback to schematic grid ({exc})", file=sys.stderr)

    if is_png:
        render_sentence_png(compiled_list, out_path, title=title)
        print(f"PNG script saved to: {out_path}")
    else:
        svg_content = render_sentence_svg(compiled_list, title=title)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(svg_content, encoding="utf-8")
        print(f"SVG script saved to: {out_path}")


def _build_parser_instance(args: argparse.Namespace):
    if args.offline or args.backend == "offline":
        return OfflineHeuristicParser(), nullcontext()
    if args.gemini or args.backend == "gemini":
        gemini_model = args.gemini_model or DEFAULT_GEMINI_MODEL
        return GeminiSemanticParser(model=gemini_model, api_key=args.api_key), nullcontext()
    if args.llama_cpp or args.backend == "llamacpp":
        parser = LlamaCppSemanticParser(
            base_url=args.llamacpp_url,
            server_bin=args.llamacpp_bin,
            model_path=args.gguf,
        )
        return parser, parser
    return SemanticParser(model=args.model, host=args.host), nullcontext()


import re as _re
from .schemas import TranslationPlan as _TranslationPlan


def _split_sentences(text: str) -> list[str]:
    """Split text into individual sentences for multi-sentence story mode."""
    parts = _re.split(
        r'(?<=[.!?])\s+|(?<=[.!?][*"\'”’)\]])\s+|(?<=[.!?][*"\'”’)\]]{2})\s+',
        text.strip(),
    )
    return [s.strip() for s in parts if s.strip()]


def _chunk_text_segments(text: str, max_words: int = 38, max_sentences: int = 3) -> list[str]:
    """Break long/dense multi-sentence inputs into ~25-38 word chunks so LLMs preserve full fidelity."""
    raw_sentences = _split_sentences(text)
    expanded: list[str] = []
    for sent in raw_sentences:
        if len(sent.split()) <= max_words:
            expanded.append(sent)
            continue
        # Sub-split very long sentences (e.g. legal clauses) along ';' or ',' boundaries
        subparts = [p.strip() for p in _re.split(r"(?<=[;,\n])\s+", sent) if p.strip()]
        buf = ""
        for part in subparts:
            candidate = f"{buf} {part}".strip() if buf else part
            if buf and len(candidate.split()) > max_words:
                expanded.append(buf)
                buf = part
            else:
                buf = candidate
        if buf:
            expanded.append(buf)

    chunks: list[str] = []
    cur_batch: list[str] = []
    cur_words = 0
    for seg in expanded:
        w = len(seg.split())
        if cur_batch and (len(cur_batch) >= max_sentences or cur_words + w > max_words):
            chunks.append(" ".join(cur_batch))
            cur_batch = [seg]
            cur_words = w
        else:
            cur_batch.append(seg)
            cur_words += w
    if cur_batch:
        chunks.append(" ".join(cur_batch))
    return chunks


def _parse_with_sentence_split(parser, text: str) -> _TranslationPlan:
    """Chunk multi-sentence or dense long texts cleanly so LLMs do not over-summarize."""
    if isinstance(parser, OfflineHeuristicParser):
        return parser.parse_plan(text)

    chunks = _chunk_text_segments(text)
    if len(chunks) <= 1:
        return parser.parse_plan(text)

    all_clauses = []
    notes_parts = []
    for chunk in chunks:
        try:
            sub = parser.parse_plan(chunk)
            all_clauses.extend(sub.clauses)
            if sub.discourse_notes:
                notes_parts.append(sub.discourse_notes)
        except Exception as exc:  # noqa: BLE001
            notes_parts.append(f"[skip: {exc}]")

    if not all_clauses:
        return parser.parse_plan(text)

    return _TranslationPlan(
        clauses=all_clauses,
        discourse_notes=f"Batched semantic split ({len(chunks)} chunks). " + "; ".join(notes_parts) if notes_parts else None,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ithkuil-translate",
        description="English -> New Ithkuil (Ithkuil IV) Translator",
    )
    ap.add_argument("text", nargs="?", help="English text to translate")
    ap.add_argument(
        "--multi",
        action="store_true",
        help="Enable multi-clause decomposition (enabled by default)",
    )
    ap.add_argument(
        "--single",
        action="store_true",
        help="Restrict output to the first primary formative only",
    )
    ap.add_argument(
        "--backend",
        choices=["llamacpp", "gemini", "ollama", "offline"],
        default="llamacpp",
        help="Semantic parser backend (default: llamacpp; use 'gemini' for Google AI Studio)",
    )
    ap.add_argument(
        "--gemini",
        action="store_true",
        help="Shortcut for --backend gemini (Google AI Studio)",
    )
    ap.add_argument(
        "--gemini-model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Google AI Studio model name (default: {DEFAULT_GEMINI_MODEL})",
    )
    ap.add_argument(
        "--api-key",
        default=None,
        help="Google AI Studio API key (pass alone or with --save-key to store in .env)",
    )
    ap.add_argument(
        "--save-key",
        action="store_true",
        help="Save the provided --api-key to .env for future --gemini runs",
    )
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Shortcut for --backend offline",
    )
    ap.add_argument(
        "--llama-cpp",
        action="store_true",
        help="Shortcut for --backend llamacpp",
    )
    ap.add_argument(
        "--gguf",
        type=Path,
        default=DEFAULT_GGUF_MODEL,
        help=f"Path to GGUF model for llama.cpp (default: {DEFAULT_GGUF_MODEL})",
    )
    ap.add_argument(
        "--llamacpp-bin",
        type=Path,
        default=DEFAULT_LLAMA_SERVER_BIN,
        help=f"Path to llama-server binary (default: {DEFAULT_LLAMA_SERVER_BIN})",
    )
    ap.add_argument(
        "--llamacpp-url",
        default=None,
        help="URL of a running llama-server instance (e.g. http://127.0.0.1:8080)",
    )
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model name (default: qwen2.5:7b)")
    ap.add_argument("--host", default=None, help="Optional Ollama host URL")
    ap.add_argument(
        "--svg",
        type=Path,
        default=None,
        help="Save rendered script (.svg or .png) to file path",
    )
    ap.add_argument(
        "--script-style",
        choices=["auto", "official", "grid"],
        default="auto",
        help="Script rendering style: 'official' (@zsnout calligraphic + guide lines), 'grid' (schematic), or 'auto' (default)",
    )
    ap.add_argument(
        "--handwritten",
        action="store_true",
        help="Render official @zsnout script in handwritten calligraphic mode",
    )
    ap.add_argument(
        "--roots-json",
        type=Path,
        default=None,
        help="Optional path to an additional root lexicon JSON file",
    )
    ap.add_argument(
        "--to-en",
        "--decode",
        dest="to_en",
        action="store_true",
        help="Reverse mode: deterministically decompile New Ithkuil (Ithkuil IV) back into English",
    )
    ap.add_argument(
        "--llm-polish",
        action="store_true",
        help="Optional for --to-en: polish deterministic English output using the selected LLM backend",
    )
    ap.add_argument("--json-only", action="store_true", help="Print only the Semantic Parser JSON plan")

    args = ap.parse_args(argv)
    if args.api_key and (args.save_key or not args.text):
        saved_to = save_gemini_api_key(args.api_key)
        print(f"Saved GEMINI_API_KEY to {saved_to}")
        if not args.text:
            return 0

    if not args.text:
        ap.print_help()
        return 1

    if args.roots_json:
        load_roots_json(args.roots_json)

    compiler = MorphologicalCompiler()

    if args.to_en:
        try:
            if args.llm_polish:
                parser, ctx = _build_parser_instance(args)
                with ctx:
                    decoded = decompile_sentence(args.text, llm_parser=parser)
            else:
                decoded = decompile_sentence(args.text)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.json_only:
            payload = {
                "input": decoded.input_text,
                "literal_english": decoded.literal_english,
                "natural_english": decoded.natural_english,
                "notes": decoded.notes,
                "formatives": [f.spec.model_dump(mode="json") for f in decoded.formatives],
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        for idx, item in enumerate(decoded.formatives, start=1):
            print(f"--- Formative #{idx}: {item.source_phrase} ---")
            if item.referential_gloss:
                print(f"Referent: {item.referential_gloss}")
            if item.object_referential_gloss:
                print(f"Object  : {item.object_referential_gloss}")
            if item.carrier_gloss:
                print(f"Carrier : {item.carrier_gloss}")
            print(f"Gloss   : {item.gloss}")
            print(f"Literal : {item.literal_english}")
            print(f"Stress  : {item.stress}")
            print("Slot Breakdown:")
            for k, v in item.slots.items():
                print(f"  - {k}: {v}")
            print()

        print("=== NEW ITHKUIL (ITHKUIL IV) -> ENGLISH DECOMPILATION ===")
        print(f"Ithkuil : {decoded.input_text}")
        print(f"English : {decoded.natural_english}")
        if decoded.literal_english != decoded.natural_english:
            print(f"Literal : {decoded.literal_english}")
        if decoded.notes:
            print(f"Notes   : {decoded.notes}")
        print()

        if args.svg:
            compiled_for_svg = (
                [compiler.compile_formative(f.spec) for f in decoded.formatives if f.root_entry.cr != "-"]
                if args.script_style == "grid" or not decoded.formatives
                else []
            )
            _export_script_file(
                args.svg,
                args.text,
                compiled_for_svg,
                title=decoded.natural_english,
                script_style=args.script_style,
                handwritten=args.handwritten,
            )
        return 0

    try:
        parser, ctx = _build_parser_instance(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    with ctx:
        plan = _parse_with_sentence_split(parser, args.text)
        if args.single:
            plan.clauses = plan.clauses[:1]
        if args.json_only:
            print(plan.model_dump_json(indent=2))
            return 0
        compiled = compiler.compile_plan(plan)

    for idx, item in enumerate(compiled, start=1):
        print(f"--- Formative #{idx}: {item.full_phrase} ---")
        if item.referential:
            print(f"Referent: {item.referential.word} ({item.referential.gloss})")
        if item.carrier:
            print(f"Carrier : {item.carrier.word} ({item.carrier.gloss})")
        print(f"Gloss   : {item.gloss}")
        print(f"Stress  : {item.stress}")
        print("JSON    :", json.dumps(item.spec.model_dump(mode="json"), ensure_ascii=False))
        print("Slot Breakdown:")
        for k, v in item.slots.items():
            print(f"  - {k}: {v}")
        print()

    print("=== NEW ITHKUIL (ITHKUIL IV) TRANSLATION ===")
    print(f"Input   : {args.text}")
    print(f"Ithkuil : {' '.join(c.full_phrase for c in compiled)}")
    if plan.discourse_notes:
        print(f"Notes   : {plan.discourse_notes}")
    print()

    if args.svg:
        ithkuil_sentence = " ".join(c.full_phrase for c in compiled)
        _export_script_file(
            args.svg,
            ithkuil_sentence,
            compiled,
            title=args.text,
            script_style=args.script_style,
            handwritten=args.handwritten,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
