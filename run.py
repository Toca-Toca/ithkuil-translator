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


def compute_retention_score(original_text: str, decompiled_text: str) -> tuple[float, list[str], list[str]]:
    """Compute semantic concept retention ratio between original English and decompiled English."""
    import re
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "and", "or", "in", "on", "at", "for", "with", "about",
        "that", "this", "these", "those", "it", "its", "he", "she", "him", "her",
        "they", "them", "their", "we", "us", "our", "you", "your", "i", "me", "my",
        "can", "could", "would", "should", "will", "do", "does", "did", "how", "what",
        "one", "deliberately", "repeatedly", "extremely", "very", "slightly", "himself", "herself",
    }
    def get_keywords(text: str) -> set[str]:
        words = re.findall(r"[a-zA-Z]+", text.lower())
        keywords = set()
        for w in words:
            if len(w) > 2 and w not in stop_words:
                stem = w
                if stem.endswith("ing") and len(stem) > 4:
                    stem = stem[:-3]
                elif stem.endswith("ed") and len(stem) > 3:
                    stem = stem[:-2]
                elif stem.endswith("s") and len(stem) > 3:
                    stem = stem[:-1]
                keywords.add(stem)
        return keywords

    orig_kws = get_keywords(original_text)
    back_kws = get_keywords(decompiled_text)
    if not orig_kws:
        return 1.0, [], []
    matched = orig_kws & back_kws
    missing = orig_kws - back_kws
    score = len(matched) / len(orig_kws)
    return score, sorted(matched), sorted(missing)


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

                # Compute retention score
                score, matched, missing = compute_retention_score(text, dec.natural_english)
                pct = score * 100
                status_icon = "🟢" if pct >= 80 else ("🟡" if pct >= 50 else "🔴")

                # Validate against official @zsnout/ithkuil oracle if installed
                zsnout_line = None
                from pathlib import Path
                import json
                import shutil
                import subprocess

                validator_dir = Path(__file__).resolve().parent / "tools" / "zsnout-validator"
                validate_js = validator_dir / "validate.mjs"
                if shutil.which("node") and validate_js.exists() and (validator_dir / "node_modules").exists():
                    try:
                        z_res = subprocess.run(
                            ["node", str(validate_js), "--validate", ithkuil_phrase],
                            cwd=str(validator_dir),
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            timeout=10,
                        )
                        if z_res.returncode == 0:
                            z_data = json.loads(z_res.stdout)
                            z_icon = "✅" if z_data["ok"] else "⚠️"
                            bad_words = [f"{w['word']} ({w['error']})" for w in z_data["words"] if not w["ok"]]
                            zsnout_line = f"{z_icon} {z_data['valid_count']}/{z_data['total']} words valid"
                            if bad_words:
                                zsnout_line += f" | Invalid: {', '.join(bad_words)}"
                    except Exception:
                        pass

                print(f"  Ithkuil   : {ithkuil_phrase} ({elapsed:.2f}s)")
                print(f"  Back      : {dec.natural_english}")
                print(f"  Retention : {status_icon} {pct:.0f}% ({len(matched)}/{len(matched)+len(missing)} concepts: {', '.join(matched) or 'none'})")
                if zsnout_line:
                    print(f"  zSnout    : {zsnout_line}")
                if missing:
                    print(f"  Lost      : {', '.join(missing)}")
                if plan.discourse_notes:
                    print(f"  Notes     : {plan.discourse_notes}")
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
