"""Phase 3: Schematic New Ithkuil (Ithkuil IV) SVG & PNG Script Renderer."""

from __future__ import annotations

import hashlib
from html import escape
import math
from pathlib import Path
import textwrap

from .morphology import CompiledFormative
from .schemas import (
    AgencyIntent,
    Case,
    Configuration,
    EmotionValence,
    Function,
    Mood,
    Version,
)


def _spine_points(cr: str, cx: float, cy: float) -> list[tuple[float, float]]:
    digest = hashlib.sha256(cr.encode("utf-8")).digest()
    top_dx = -14 + (digest[0] % 29)
    mid_dx = -18 + (digest[1] % 37)
    bot_dx = -14 + (digest[2] % 29)
    hook = 8 + (digest[3] % 10)
    return [
        (cx + top_dx - hook, cy - 24),
        (cx + top_dx, cy - 32),
        (cx + mid_dx, cy),
        (cx + bot_dx, cy + 32),
        (cx + bot_dx + hook, cy + 24),
    ]


def _root_spine_path(cr: str, cx: float, cy: float) -> str:
    """Build the primary glyph spine path deterministically from Cr."""
    pts = _spine_points(cr, cx, cy)
    cmds = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"] + [f"L {x:.1f} {y:.1f}" for x, y in pts[1:]]
    return " ".join(cmds)


def _version_function_diacritic(version: Version, function: Function, cx: float, cy: float) -> str:
    """Top diacritics for Slot II (Version) and Slot IV (Function)."""
    y = cy - 44
    parts = []
    if version == Version.PRC:
        parts.append(f'<path d="M {cx - 14} {y} L {cx} {y - 8} L {cx + 14} {y}" fill="none" stroke="#1e293b" stroke-width="2.6" stroke-linecap="round"/>')
    else:
        parts.append(f'<path d="M {cx - 14} {y - 6} L {cx + 14} {y - 6} M {cx} {y - 12} L {cx} {y}" fill="none" stroke="#1e293b" stroke-width="2.6" stroke-linecap="round"/>')

    if function == Function.DYN:
        parts.append(f'<circle cx="{cx + 18}" cy="{y - 4}" r="3.2" fill="#0f766e"/>')
    else:
        parts.append(f'<rect x="{cx + 15}" y="{y - 7}" width="6" height="6" fill="none" stroke="#0f766e" stroke-width="2"/>')
    return "\n    ".join(parts)


def _ca_mood_modifier(
    config: Configuration,
    mood: Mood,
    agency: AgencyIntent,
    intensity: str,
    polarity: str,
    temporal: str,
    cx: float,
    cy: float,
) -> str:
    """Side modifiers for Configuration (Ca), Mood (Cn), Agency, Intensity, Polarity, Temporal."""
    parts = []
    lx = cx - 28
    if config == Configuration.UPX:
        parts.append(f'<line x1="{lx}" y1="{cy - 12}" x2="{lx}" y2="{cy + 12}" stroke="#334155" stroke-width="2.5" stroke-linecap="round"/>')
    elif config == Configuration.DPX:
        parts.append(
            f'<line x1="{lx - 3}" y1="{cy - 12}" x2="{lx - 3}" y2="{cy + 12}" stroke="#334155" stroke-width="2.2"/>'
            f'<line x1="{lx + 3}" y1="{cy - 12}" x2="{lx + 3}" y2="{cy + 12}" stroke="#334155" stroke-width="2.2"/>'
        )
    else:
        parts.append(f'<polygon points="{lx},{cy - 12} {lx + 8},{cy} {lx},{cy + 12} {lx - 8},{cy}" fill="none" stroke="#334155" stroke-width="2.2"/>')

    rx = cx + 28
    if mood == Mood.FAC:
        parts.append(f'<line x1="{rx}" y1="{cy - 10}" x2="{rx}" y2="{cy + 10}" stroke="#1d4ed8" stroke-width="2.4"/>')
    elif mood == Mood.SUB:
        parts.append(f'<path d="M {rx - 5} {cy - 10} Q {rx + 8} {cy} {rx - 5} {cy + 10}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
    elif mood == Mood.ASR:
        parts.append(f'<path d="M {rx - 5} {cy - 10} L {rx + 5} {cy} L {rx - 5} {cy + 10}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
    else:
        parts.append(f'<path d="M {rx - 4} {cy - 10} L {rx + 4} {cy - 3} L {rx - 4} {cy + 4} L {rx + 4} {cy + 11}" fill="none" stroke="#b45309" stroke-width="2.4"/>')

    if agency == AgencyIntent.ACCIDENTAL:
        parts.append(f'<path d="M {cx - 10} {cy + 10} L {cx + 10} {cy - 10}" stroke="#dc2626" stroke-width="2" stroke-dasharray="3,2"/>')
    elif agency == AgencyIntent.FORCED:
        parts.append(f'<path d="M {cx - 12} {cy} L {cx + 12} {cy}" stroke="#9333ea" stroke-width="2.4"/>')

    # Intensity marker (top right)
    if intensity in ("HIGH", "EXTREME"):
        parts.append(f'<path d="M {rx - 4} {cy - 24} L {rx + 4} {cy - 20} L {rx - 4} {cy - 16}" fill="none" stroke="#d97706" stroke-width="2.2"/>')
        if intensity == "EXTREME":
            parts.append(f'<path d="M {rx + 3} {cy - 24} L {rx + 11} {cy - 20} L {rx + 3} {cy - 16}" fill="none" stroke="#dc2626" stroke-width="2.2"/>')

    # Negative polarity marker (red diagonal slash)
    if polarity == "NEGATIVE":
        parts.append(f'<line x1="{cx - 16}" y1="{cy - 18}" x2="{cx + 16}" y2="{cy + 18}" stroke="#dc2626" stroke-width="2.4" stroke-linecap="round"/>')

    # Past / Future temporal marker (top left)
    if temporal == "PAST":
        parts.append(f'<path d="M {lx + 4} {cy - 24} L {lx - 6} {cy - 20} L {lx + 4} {cy - 16}" fill="none" stroke="#0284c7" stroke-width="2.2"/>')
    elif temporal == "FUTURE":
        parts.append(f'<path d="M {lx - 4} {cy - 24} L {lx + 6} {cy - 20} L {lx - 4} {cy - 16}" fill="none" stroke="#0284c7" stroke-width="2.2"/>')

    return "\n    ".join(parts)


def _case_bias_understroke(case: Case, emotion: EmotionValence, cx: float, cy: float) -> str:
    """Understroke glyph for Slot IX (Case) and Slot X (Emotion Bias)."""
    y = cy + 44
    case_shapes = {
        Case.THM: f'<line x1="{cx - 14}" y1="{y}" x2="{cx + 14}" y2="{y}" stroke="#0f172a" stroke-width="2.6"/>',
        Case.ACT: f'<path d="M {cx - 14} {y + 4} L {cx} {y - 4} L {cx + 14} {y + 4}" fill="none" stroke="#0f172a" stroke-width="2.6"/>',
        Case.EFF: f'<path d="M {cx - 14} {y - 4} L {cx + 14} {y + 4}" fill="none" stroke="#0f172a" stroke-width="2.6"/>',
        Case.RSN: f'<path d="M {cx - 14} {y + 4} L {cx + 14} {y - 4}" fill="none" stroke="#0f172a" stroke-width="2.6"/>',
        Case.DAT: f'<path d="M {cx - 14} {y} Q {cx} {y + 10} {cx + 14} {y}" fill="none" stroke="#0f172a" stroke-width="2.6"/>',
        Case.LOC: f'<rect x="{cx - 10}" y="{y - 4}" width="20" height="8" fill="none" stroke="#0f172a" stroke-width="2.2"/>',
    }
    parts = [case_shapes.get(case, f'<line x1="{cx - 14}" y1="{y}" x2="{cx + 14}" y2="{y}" stroke="#0f172a" stroke-width="2.6"/>')]

    if emotion != EmotionValence.NEUTRAL:
        color = {
            EmotionValence.REGRET: "#7c3aed",
            EmotionValence.SURPRISE: "#ea580c",
            EmotionValence.ANGER: "#dc2626",
            EmotionValence.JOY: "#16a34a",
            EmotionValence.FEAR: "#475569",
        }[emotion]
        parts.append(f'<circle cx="{cx}" cy="{y + 12}" r="3.5" fill="{color}"/>')

    return "\n    ".join(parts)


def _truncate_label(text: str, max_len: int = 18) -> str:
    cleaned = text.strip()
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1].rstrip() + "…"


def _compute_grid_layout(
    count: int,
    header: str,
    max_per_row: int = 8,
) -> tuple[int, int, int, int, int, int, list[str]]:
    """Compute canvas grid dimensions (at most `max_per_row` glyphs per row)."""
    cols_cap = max(1, max_per_row)
    cols = min(count, cols_cap)
    rows = math.ceil(count / cols_cap)
    cell_w = 156
    row_h = 200
    pad_x = 28
    width = max(320, pad_x * 2 + cell_w * cols)

    chars_per_line = max(28, (width - pad_x * 2) // 7)
    wrapped = textwrap.wrap(header, width=chars_per_line) or [header]
    if len(wrapped) > 2:
        wrapped = [wrapped[0], _truncate_label(wrapped[1], max(12, chars_per_line - 1))]
    top_offset = 24 + 16 * len(wrapped) + 8
    height = top_offset + row_h * rows + 8
    return width, height, cell_w, row_h, pad_x, top_offset, wrapped


def _render_glyph_group(compiled: CompiledFormative, cx: float, cy: float) -> str:
    spec = compiled.spec
    spine = _root_spine_path(compiled.root_entry.cr, cx, cy)
    top = _version_function_diacritic(spec.version, spec.function, cx, cy)
    mid = _ca_mood_modifier(
        spec.configuration,
        spec.mood,
        spec.agency_intent,
        spec.intensity,
        spec.polarity,
        spec.temporal_context,
        cx,
        cy,
    )
    bot = _case_bias_understroke(spec.case, spec.emotion_valence, cx, cy)

    label_word = escape(compiled.full_phrase)
    root_gloss = _truncate_label(compiled.root_entry.gloss_en.split("/")[0], 16)
    tags = [root_gloss, spec.case.value]
    if spec.polarity == "NEGATIVE":
        tags.append("NEG")
    if spec.intensity in ("HIGH", "EXTREME"):
        tags.append(spec.intensity)
    label_gloss = escape(" | ".join(tags))

    word_size = 11 if len(compiled.full_phrase) > 15 else 13
    return f"""  <g class="ithkuil-glyph">
    <rect x="{cx - 58}" y="{cy - 68}" width="116" height="136" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
    <path d="{spine}" fill="none" stroke="#0f172a" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
    {top}
    {mid}
    {bot}
    <text x="{cx}" y="{cy + 86}" text-anchor="middle" font-family="Segoe UI, Inter, sans-serif" font-size="{word_size}" font-weight="700" fill="#0f172a">{label_word}</text>
    <text x="{cx}" y="{cy + 103}" text-anchor="middle" font-family="Segoe UI, Inter, sans-serif" font-size="10" fill="#475569">{label_gloss}</text>
  </g>"""


def render_formative_svg(compiled: CompiledFormative, title: str | None = None) -> str:
    """Render a single CompiledFormative into an SVG document."""
    return render_sentence_svg([compiled], title=title or compiled.word)


def render_sentence_svg(
    compiled_list: list[CompiledFormative],
    title: str | None = None,
    max_per_row: int = 8,
) -> str:
    """Render a list of CompiledFormatives into a multi-row SVG grid (default 8 per row)."""
    if not compiled_list:
        raise ValueError("compiled_list must not be empty")

    header = title or "New Ithkuil (Ithkuil IV) Script"
    width, height, cell_w, row_h, pad_x, top_offset, header_lines = _compute_grid_layout(
        len(compiled_list), header, max_per_row=max_per_row
    )
    cols_cap = max(1, max_per_row)

    groups = []
    for idx, item in enumerate(compiled_list):
        row = idx // cols_cap
        col = idx % cols_cap
        cx = pad_x + cell_w * col + cell_w / 2
        cy = top_offset + row_h * row + 72
        groups.append(_render_glyph_group(item, cx, cy))

    header_svg = "\n".join(
        f'  <text x="{width / 2}" y="{22 + i * 16}" text-anchor="middle" font-family="Segoe UI, Inter, sans-serif" font-size="12" font-weight="600" fill="#334155">{escape(line)}</text>'
        for i, line in enumerate(header_lines)
    )
    body = "\n".join(groups)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
{header_svg}
{body}
</svg>
"""


def _load_font(candidates: tuple[str, ...], size: int):
    """Load the first available TrueType font from candidates, falling back to Pillow default."""
    from PIL import ImageFont

    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_sentence_png(
    compiled_list: list[CompiledFormative],
    out_path: str | Path,
    title: str | None = None,
    max_per_row: int = 8,
) -> Path:
    """Render a list of CompiledFormatives into a high-DPI PNG grid (default 8 per row)."""
    from PIL import Image, ImageDraw

    if not compiled_list:
        raise ValueError("compiled_list must not be empty")

    scale = 2
    header = title or "New Ithkuil (Ithkuil IV) Script"
    width, height, cell_w, row_h, pad_x, top_offset, header_lines = _compute_grid_layout(
        len(compiled_list), header, max_per_row=max_per_row
    )
    cols_cap = max(1, max_per_row)

    img = Image.new("RGB", (width * scale, height * scale), "#ffffff")
    draw = ImageDraw.Draw(img)

    regular_fonts = (
        "arial.ttf",
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    bold_fonts = (
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    )
    font_hdr = _load_font(regular_fonts, 12 * scale)
    font_word = _load_font(bold_fonts, 13 * scale)
    font_sub = _load_font(regular_fonts, 10 * scale)

    def s(v: float) -> float:
        return v * scale

    for i, line in enumerate(header_lines):
        draw.text((s(width / 2), s(14 + i * 16)), line, fill="#334155", font=font_hdr, anchor="ma")

    for idx, item in enumerate(compiled_list):
        spec = item.spec
        row = idx // cols_cap
        col = idx % cols_cap
        cx = pad_x + cell_w * col + cell_w / 2
        cy = top_offset + row_h * row + 72
        # Card
        draw.rounded_rectangle(
            [s(cx - 58), s(cy - 68), s(cx + 58), s(cy + 68)],
            radius=s(10),
            fill="#f8fafc",
            outline="#cbd5e1",
            width=2,
        )
        # Primary spine
        pts = [(s(x), s(y)) for x, y in _spine_points(item.root_entry.cr, cx, cy)]
        draw.line(pts, fill="#0f172a", width=int(3.6 * scale), joint="curve")

        # Version / Function top diacritic
        ty = cy - 44
        if spec.version == Version.PRC:
            draw.line([(s(cx - 14), s(ty)), (s(cx), s(ty - 8)), (s(cx + 14), s(ty))], fill="#1e293b", width=5)
        else:
            draw.line([(s(cx - 14), s(ty - 6)), (s(cx + 14), s(ty - 6))], fill="#1e293b", width=5)
            draw.line([(s(cx), s(ty - 12)), (s(cx), s(ty))], fill="#1e293b", width=5)

        if spec.function == Function.DYN:
            draw.ellipse([s(cx + 15), s(ty - 7), s(cx + 21), s(ty - 1)], fill="#0f766e")
        else:
            draw.rectangle([s(cx + 15), s(ty - 7), s(cx + 21), s(ty - 1)], outline="#0f766e", width=3)

        # Left config + temporal
        lx = cx - 28
        if spec.configuration == Configuration.UPX:
            draw.line([(s(lx), s(cy - 12)), (s(lx), s(cy + 12))], fill="#334155", width=5)
        elif spec.configuration == Configuration.DPX:
            draw.line([(s(lx - 3), s(cy - 12)), (s(lx - 3), s(cy + 12))], fill="#334155", width=4)
            draw.line([(s(lx + 3), s(cy - 12)), (s(lx + 3), s(cy + 12))], fill="#334155", width=4)
        else:
            draw.polygon([(s(lx), s(cy - 12)), (s(lx + 8), s(cy)), (s(lx), s(cy + 12)), (s(lx - 8), s(cy))], outline="#334155", width=4)

        if spec.temporal_context == "PAST":
            draw.line([(s(lx + 4), s(cy - 24)), (s(lx - 6), s(cy - 20)), (s(lx + 4), s(cy - 16))], fill="#0284c7", width=4)
        elif spec.temporal_context == "FUTURE":
            draw.line([(s(lx - 4), s(cy - 24)), (s(lx + 6), s(cy - 20)), (s(lx - 4), s(cy - 16))], fill="#0284c7", width=4)

        # Right mood + intensity
        rx = cx + 28
        draw.line([(s(rx), s(cy - 10)), (s(rx), s(cy + 10))], fill="#1d4ed8", width=5)
        if spec.intensity in ("HIGH", "EXTREME"):
            draw.line([(s(rx - 4), s(cy - 24)), (s(rx + 4), s(cy - 20)), (s(rx - 4), s(cy - 16))], fill="#d97706", width=4)
            if spec.intensity == "EXTREME":
                draw.line([(s(rx + 3), s(cy - 24)), (s(rx + 11), s(cy - 20)), (s(rx + 3), s(cy - 16))], fill="#dc2626", width=4)

        # Negative slash
        if spec.polarity == "NEGATIVE":
            draw.line([(s(cx - 16), s(cy - 18)), (s(cx + 16), s(cy + 18))], fill="#dc2626", width=5)

        # Bottom case
        by = cy + 44
        if spec.case == Case.EFF:
            draw.line([(s(cx - 14), s(by - 4)), (s(cx + 14), s(by + 4))], fill="#0f172a", width=5)
        elif spec.case == Case.RSN:
            draw.line([(s(cx - 14), s(by + 4)), (s(cx + 14), s(by - 4))], fill="#0f172a", width=5)
        elif spec.case == Case.ACT:
            draw.line([(s(cx - 14), s(by + 4)), (s(cx), s(by - 4)), (s(cx + 14), s(by + 4))], fill="#0f172a", width=5)
        elif spec.case == Case.LOC:
            draw.rectangle([s(cx - 10), s(by - 4), s(cx + 10), s(by + 4)], outline="#0f172a", width=4)
        else:
            draw.line([(s(cx - 14), s(by)), (s(cx + 14), s(by))], fill="#0f172a", width=5)

        # Labels
        draw.text((s(cx), s(cy + 78)), item.full_phrase, fill="#0f172a", font=font_word, anchor="ma")
        root_gloss = _truncate_label(item.root_entry.gloss_en.split("/")[0], 16)
        tags = [root_gloss, spec.case.value]
        if spec.polarity == "NEGATIVE":
            tags.append("NEG")
        if spec.intensity in ("HIGH", "EXTREME"):
            tags.append(spec.intensity)
        draw.text((s(cx), s(cy + 98)), " | ".join(tags), fill="#475569", font=font_sub, anchor="ma")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target, format="PNG")
    return target
