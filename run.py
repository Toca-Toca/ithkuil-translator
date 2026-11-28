"""Batch tester for English -> New Ithkuil (Ithkuil IV) translator with automatic round-trip decompilation."""

from __future__ import annotations

import argparse
import sys
import time

from ithkuil_translator.cli import _build_parser_instance, _parse_with_sentence_split
from ithkuil_translator.decompiler import decompile_sentence
from ithkuil_translator.morphology import MorphologicalCompiler

DEFAULT_SENTENCES = [
    "The map is not the territory, but a useful map can change how we see the territory.",
    "The absence of evidence is not evidence of absence.",
    "The scientist who corrected the student admitted that she had been wrong.",
    "Although we do not know all the answers, curiosity keeps us learning.",
]


def run_batch(sentences: list[str], backend: str = "gemini", delay: float = 1.0) -> None:
    args = argparse.Namespace(
        offline=(backend == "offline"),
        gemini=(backend == "gemini"),
        llama_cpp=(backend == "llamacpp"),
        backend=backend,
        model="qwen2.5:7b",
        host="http://localhost:11434",
        api_key=None,
        gemini_model=None,
        llamacpp_url="http://127.0.0.1:8080",
        llamacpp_bin=None,
        gguf=None,
    )

    try:
        parser, ctx = _build_parser_instance(args)
    except Exception as exc:
        print(f"[FATAL ERROR] Failed to initialize parser ({backend}): {exc}", file=sys.stderr)
        return

    compiler = MorphologicalCompiler()

    print("=" * 80)
    print(f"ITHKUIL IV BATCH EVALUATOR (Backend: {backend.upper()})")
    print(f"Total Sentences: {len(sentences)}")
    print("=" * 80)
    print()

    with ctx:
        for idx, text in enumerate(sentences, start=1):
            print(f"[{idx}/{len(sentences)}] Processing:")
            print(f"  English : {text}")

            t0 = time.perf_counter()
            try:
                plan = _parse_with_sentence_split(parser, text)
                compiled = compiler.compile_plan(plan)
                ithkuil_phrase = " ".join(c.full_phrase for c in compiled)
                elapsed = time.perf_counter() - t0

                # Decompile back to English (Round-Trip)
                dec = decompile_sentence(ithkuil_phrase)

                print(f"  Ithkuil : {ithkuil_phrase} ({elapsed:.2f}s)")
                print(f"  Back    : {dec.natural_english}")
                if plan.discourse_notes:
                    print(f"  Notes   : {plan.discourse_notes}")
            except Exception as exc:
                print(f"  [ERROR] Translation failed: {exc}", file=sys.stderr)

            print("-" * 80)
            if idx < len(sentences) and delay > 0:
                time.sleep(delay)


if __name__ == "__main__":
    cli_parser = argparse.ArgumentParser(description="Batch test Ithkuil translator.")
    cli_parser.add_argument("--backend", default="gemini", choices=["gemini", "offline", "llamacpp"], help="Parser backend")
    cli_parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between API requests (prevents 429 rate limits)")
    cli_parser.add_argument("sentences", nargs="*", default=DEFAULT_SENTENCES, help="Sentences to translate (defaults to benchmark suite)")
    cli_args = cli_parser.parse_args()

    run_batch(cli_args.sentences, backend=cli_args.backend, delay=cli_args.delay)
