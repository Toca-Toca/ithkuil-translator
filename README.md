<div align="center">

# Bidirectional English ↔ New Ithkuil (Ithkuil IV) Translator

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Ithkuil IV](https://img.shields.io/badge/Spec-New%20Ithkuil%20(IV)-0F766E?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-26%20Passing-16A34A?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-0F172A?style=for-the-badge)

A bidirectional neuro-symbolic **English ↔ New Ithkuil (Ithkuil IV)** translator combining structured LLM semantic parsing, a deterministic rule-based morphological compiler & decompiler, and a schematic script renderer.

</div>

```
Forward (EN → ITH): English ──▶ Semantic Parser (LLM / Offline) ──▶ Morphological Compiler (Slots II–X) ──▶ SVG/PNG Grid
Reverse (ITH → EN): New Ithkuil ──▶ Deterministic Decompiler (Slots II–X) ──▶ Literal English / LLM Realizer
```

---

## Architecture

1. **Semantic Parser (`src/ithkuil_translator/parser.py`, `schemas.py`)**
   Decomposes English sentences into a validated Pydantic `TranslationPlan` capturing base lemmas, stem, version, function, configuration, perspective, essence, intensity, polarity, temporal context, aspect, agency, evidentiality, mood, emotional bias, case, affixes, and personal referentials (`1m`–`3pa`).
   - **Local LLM (`--backend llamacpp`, default)**: Runs via `llama-server` with any local GGUF model (configurable via `LLAMA_SERVER_BIN` / `ITHKUIL_GGUF_MODEL` or `--llamacpp-bin` / `--gguf`).
   - **Cloud LLM (`--gemini` / `--backend gemini`)**: Google AI Studio (`gemini-3.5-flash-lite`) with automatic 3-sentence batching for multi-sentence narratives and exponential backoff on rate limits.
   - **Ollama (`--backend ollama`)**: Local Ollama client (`qwen2.5:7b` or custom `--model`).
   - **Offline (`--offline` / `--backend offline`)**: Deterministic rule-based English parser requiring no LLM server, plus an alphanumeric sequence fast-path covering official base-10 numbers `0–100` (`TNX` affix `rs`).

2. **Morphological Compiler (`src/ithkuil_translator/morphology.py`, `lexicon.py`)**
   Compiles each `Formative` into New Ithkuil Slots II–X:
   - **Slot II (`Vv`)**: Stem (`0–3`) × Version (`PRC`/`CPT`).
   - **Slot III (`Cr`)**: **2,366 official New Ithkuil roots** + **1,721 English aliases** (`data/roots.json`) with irregular lemmatization, verb-vs-noun homonym disambiguation (`watch`, `type`, `target`), and deterministic neologism fallback.
   - **Slot IV (`Vr`)**: Function (`STA`/`DYN`).
   - **Slot VI (`Ca`)**: 18 official `Configuration × Perspective × Essence` consonants (`l`, `tļ`, `r`, `ř`, `w`, `h`, etc.).
   - **Slot VII (`VxCs`)**: **422 official affixes** (`data/affixes.json`) with Type-1 degrees `D1–D9` (`ITY`, `NEG`, `TPP`, `DLB`, `FRQ`, `TME`, `TD1`, `TNX`, etc.).
   - **Slot VIII (`VnCn`)**: Official Aspect vowels (`RTR`, `PRS`, `HAB`, `PRG`, `ICP`, `CNT`, `CSS`) and Mood consonants (`FAC`/`SUB`/`ASR`/`DUB` under `CCN`), including official `h` elision when `Vn` is empty.
   - **Slot IX (`Vc/Vk`)**: 13 official Cases (`THM`, `INS`, `ABS`, `AFF`, `EFF`, `ERG`, `ACT`, `DAT`, `POS`, `PRP`, `COM`, `LOC`, `RSN`) and unframed main-verb Validation (`EXPERIENTIAL`, `INFERENCE`, `HEARSAY`, `ASSUMED`).
   - **Slot X (`Stress + Cb`)**: Penultimate stress (`NOUN`) vs. ultimate stress (`VERB`) and official Bias suffixes (`kšš`, `mmh`, `řř`, `llh`, `žž`).
   - **Phonotactics**: Automatic glottal-stop hiatus resolution (`'`) and epenthetic `ë` insertion for invalid consonant clusters (`>= 4` consonants or geminates) across slot boundaries.

3. **Schematic Script Renderer (`src/ithkuil_translator/svg_script.py`)**
   Renders compiled phrases into vector `.svg` or high-DPI `.png` grids (8 formatives per row by default).

   > **Note:** The SVG/PNG output is a **schematic slot-based visualization** (encoding root spine, version/function, configuration/mood/temporal modifiers, and case/bias strokes) designed for structural inspection—not John Quijada's hand-drawn calligraphic New Ithkuil orthography.

4. **Morphological Decompiler (`src/ithkuil_translator/decompiler.py`)**
   Deterministically parses New Ithkuil formatives, referentials, and bias suffixes back into Slots II–X (including official `affixes.json` degrees, `TNX` numbers `0–100`, aspect, mood, case, and evidentiality), producing a literal English breakdown offline or fluent English when paired with an LLM (`--to-en` / `--decode`).

## Examples

### Complex Multi-Clause Sentence (`--gemini`)
Input: *"Last night Budi accidentally dropped my glass, even though I had warned him repeatedly."*

![Complex sentence schematic script](examples/complex_sentence.png)

### Multi-Sentence Narrative Grid (8 per row)
![Multi-sentence narrative schematic grid](examples/story_grid.png)

## Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

## Docker

For a pinned Python 3.13 environment with preinstalled dependencies and DejaVu Unicode fonts for PNG rendering:

```bash
# Build image
docker build -t ithkuil-translator .

# Offline mode (writes out.png into your current directory)
docker run --rm -v "${PWD}:/work" ithkuil-translator \
  "I am extremely hungry because I didn't eat yesterday" --offline --svg out.png

# Cloud Gemini mode
docker run --rm -e GEMINI_API_KEY -v "${PWD}:/work" ithkuil-translator \
  "I studied late into the night yesterday." --gemini --svg out.png

# Or via Docker Compose
docker compose run --rm ithkuil "1 2 3 4 5 6 7 8 9 10" --offline --svg numbers.png
```

## Configuration

Set optional environment variables (or place them in a local `.env` file):

```bash
# Cloud parser (--gemini)
GEMINI_API_KEY=your_google_ai_studio_key
# Or save via CLI once:
ithkuil-translate --api-key your_google_ai_studio_key

# Local llama.cpp parser (--backend llamacpp)
LLAMA_SERVER_BIN=/path/to/llama-server
ITHKUIL_GGUF_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

## Usage

```bash
# Offline deterministic mode
ithkuil-translate "I am extremely hungry because I didn't eat yesterday" --offline --svg out.png

# Google AI Studio (Gemini)
ithkuil-translate "I studied late into the night yesterday." --gemini --svg out.png

# Local llama.cpp server (or point to an existing server with --llamacpp-url)
ithkuil-translate "She adjusted the filter, isolating the carrier wave." --llamacpp-url http://127.0.0.1:8080

# Official numbers 0..100 (Section 6.4.1 + TNX affix) rendered as 8-per-row grid
ithkuil-translate "1 2 3 4 5 6 7 8 9 10 11 25 99 100" --offline --svg numbers.png

# Inspect JSON semantic plan only
ithkuil-translate "Clara finally found the signal." --gemini --json-only

# Reverse mode: New Ithkuil -> English (100% deterministic pure Python)
ithkuil-translate "attulurjó llh cü afţalá" --to-en

# Reverse mode with optional LLM phrasing polish
ithkuil-translate "lo arţtulurjäktokmohó" --to-en --gemini --llm-polish
```

## Running Tests

```bash
pytest -v
```

---

<p align="center">
  <i>Built with 🐍 Python and ❤️ by <a href="https://github.com/Toca-Toca">Toca-Toca</a></i>
</p>
