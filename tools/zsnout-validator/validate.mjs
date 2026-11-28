/**
 * Official New Ithkuil (Ithkuil IV) validator and SVG calligraphic script generator
 * powered by @zsnout/ithkuil (MIT License, by sakawi / zsakowitz).
 */

import fs from 'node:fs';
import path from 'node:path';

function parseSvgPathBounds(d) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  const expand = (x, y) => {
    if (Number.isFinite(x) && Number.isFinite(y)) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  };
  const tokens = d.match(/[a-zA-Z]|[-+]?\d*\.?\d+(?:e[-+]?\d+)?/g) || [];
  let i = 0;
  let cmd = '';
  let cx = 0, cy = 0;
  let sx = 0, sy = 0;
  const isNum = (tok) => tok !== undefined && !/^[a-zA-Z]$/.test(tok);

  while (i < tokens.length) {
    if (/^[a-zA-Z]$/.test(tokens[i])) {
      cmd = tokens[i++];
      if (cmd === 'z' || cmd === 'Z') {
        cx = sx;
        cy = sy;
        continue;
      }
    }
    if (!cmd) {
      i++;
      continue;
    }
    if (cmd === 'M' || cmd === 'L') {
      while (isNum(tokens[i]) && isNum(tokens[i + 1])) {
        cx = parseFloat(tokens[i++]);
        cy = parseFloat(tokens[i++]);
        expand(cx, cy);
        if (cmd === 'M') {
          sx = cx;
          sy = cy;
          cmd = 'L';
        }
      }
    } else if (cmd === 'm' || cmd === 'l') {
      while (isNum(tokens[i]) && isNum(tokens[i + 1])) {
        cx += parseFloat(tokens[i++]);
        cy += parseFloat(tokens[i++]);
        expand(cx, cy);
        if (cmd === 'm') {
          sx = cx;
          sy = cy;
          cmd = 'l';
        }
      }
    } else if (cmd === 'H') {
      while (isNum(tokens[i])) {
        cx = parseFloat(tokens[i++]);
        expand(cx, cy);
      }
    } else if (cmd === 'h') {
      while (isNum(tokens[i])) {
        cx += parseFloat(tokens[i++]);
        expand(cx, cy);
      }
    } else if (cmd === 'V') {
      while (isNum(tokens[i])) {
        cy = parseFloat(tokens[i++]);
        expand(cx, cy);
      }
    } else if (cmd === 'v') {
      while (isNum(tokens[i])) {
        cy += parseFloat(tokens[i++]);
        expand(cx, cy);
      }
    } else if (cmd === 'Q') {
      while (isNum(tokens[i]) && isNum(tokens[i + 3])) {
        const x1 = parseFloat(tokens[i++]), y1 = parseFloat(tokens[i++]);
        cx = parseFloat(tokens[i++]);
        cy = parseFloat(tokens[i++]);
        expand(x1, y1);
        expand(cx, cy);
      }
    } else if (cmd === 'q') {
      while (isNum(tokens[i]) && isNum(tokens[i + 3])) {
        const dx1 = parseFloat(tokens[i++]), dy1 = parseFloat(tokens[i++]);
        const dx = parseFloat(tokens[i++]), dy = parseFloat(tokens[i++]);
        expand(cx + dx1, cy + dy1);
        cx += dx;
        cy += dy;
        expand(cx, cy);
      }
    } else if (cmd === 'C') {
      while (isNum(tokens[i]) && isNum(tokens[i + 5])) {
        const x1 = parseFloat(tokens[i++]), y1 = parseFloat(tokens[i++]);
        const x2 = parseFloat(tokens[i++]), y2 = parseFloat(tokens[i++]);
        cx = parseFloat(tokens[i++]);
        cy = parseFloat(tokens[i++]);
        expand(x1, y1);
        expand(x2, y2);
        expand(cx, cy);
      }
    } else if (cmd === 'c') {
      while (isNum(tokens[i]) && isNum(tokens[i + 5])) {
        const dx1 = parseFloat(tokens[i++]), dy1 = parseFloat(tokens[i++]);
        const dx2 = parseFloat(tokens[i++]), dy2 = parseFloat(tokens[i++]);
        const dx = parseFloat(tokens[i++]), dy = parseFloat(tokens[i++]);
        expand(cx + dx1, cy + dy1);
        expand(cx + dx2, cy + dy2);
        cx += dx;
        cy += dy;
        expand(cx, cy);
      }
    } else {
      i++;
    }
  }
  return { minX, minY, maxX, maxY };
}

class MockSvgNode {
  constructor(tag) {
    this.tag = tag;
    this.attrs = {};
    this.children = [];
    this.parentNode = null;
  }
  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 && idx + 1 < this.parentNode.children.length
      ? this.parentNode.children[idx + 1]
      : null;
  }
  setAttribute(k, v) {
    if (v != null && v !== false) this.attrs[k] = String(v);
  }
  getAttribute(k) {
    return this.attrs[k] ?? null;
  }
  append(...items) {
    for (const item of items) {
      if (Array.isArray(item)) {
        this.append(...item);
      } else if (item != null) {
        if (typeof item === 'object') {
          if (item.remove) item.remove();
          item.parentNode = this;
        }
        this.children.push(item);
      }
    }
  }
  appendChild(item) {
    this.append(item);
    return item;
  }
  insertBefore(item, refNode) {
    if (item && typeof item === 'object' && item.remove) {
      item.remove();
    }
    if (item && typeof item === 'object') {
      item.parentNode = this;
    }
    const idx = refNode ? this.children.indexOf(refNode) : -1;
    if (idx >= 0) {
      this.children.splice(idx, 0, item);
    } else {
      this.children.push(item);
    }
    return item;
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
      this.parentNode = null;
    }
  }
  cloneNode(deep = false) {
    const copy = new this.constructor(this.tag);
    copy.attrs = { ...this.attrs };
    if (deep) {
      for (const c of this.children) {
        copy.append(c && typeof c === 'object' && c.cloneNode ? c.cloneNode(true) : c);
      }
    }
    return copy;
  }
  createSVGPoint() {
    return { x: 0, y: 0 };
  }
  isPointInStroke() {
    return false;
  }
  isPointInFill() {
    return false;
  }
  getPointAtLength() {
    return { x: 0, y: 0 };
  }
  querySelectorAll(sel) {
    return this.getElementsByTagName(sel);
  }
  getElementsByTagName(tagName) {
    const target = tagName.toLowerCase();
    const found = [];
    for (const c of this.children) {
      if (c && typeof c === 'object') {
        if ((c.tag || '').toLowerCase() === target) found.push(c);
        if (c.getElementsByTagName) found.push(...c.getElementsByTagName(tagName));
      }
    }
    return found;
  }
  getBBox() {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const expand = (x, y) => {
      if (Number.isFinite(x) && Number.isFinite(y)) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    };

    let tx = 0, ty = 0;
    const tr = this.attrs.transform || '';
    const tm = tr.match(/translate\(\s*([-\d.]+)(?:[\s,]+([-\d.]+))?\s*\)/);
    if (tm) {
      tx = parseFloat(tm[1]) || 0;
      ty = parseFloat(tm[2]) || 0;
    }

    if (this.attrs.d) {
      const b = parseSvgPathBounds(this.attrs.d);
      expand(b.minX + tx, b.minY + ty);
      expand(b.maxX + tx, b.maxY + ty);
    }
    if (this.attrs.cx !== undefined && this.attrs.cy !== undefined) {
      const cx = parseFloat(this.attrs.cx) || 0;
      const cy = parseFloat(this.attrs.cy) || 0;
      const r = parseFloat(this.attrs.r) || 0;
      expand(cx - r + tx, cy - r + ty);
      expand(cx + r + tx, cy + r + ty);
    }

    for (const c of this.children) {
      if (c && typeof c === 'object' && c.getBBox) {
        const b = c.getBBox();
        if (b && b.width >= 0 && b.height >= 0 && Number.isFinite(b.x)) {
          expand(b.x + tx, b.y + ty);
          expand(b.x + b.width + tx, b.y + b.height + ty);
        }
      }
    }

    if (!Number.isFinite(minX)) {
      return { x: 0, y: -35, width: 0, height: 70 };
    }
    return { x: minX, y: minY, width: Math.max(1, maxX - minX), height: Math.max(1, maxY - minY) };
  }
  toSvgString() {
    const attrStr = Object.entries(this.attrs)
      .map(([k, v]) => ` ${k}="${String(v).replace(/"/g, '&quot;')}"`)
      .join('');
    const inner = this.children
      .map((c) => (typeof c === 'object' && c.toSvgString ? c.toSvgString() : String(c)))
      .join('');
    return inner ? `<${this.tag}${attrStr}>${inner}</${this.tag}>` : `<${this.tag}${attrStr}/>`;
  }
}

class MockSvgPathElement extends MockSvgNode {}
class MockSvgGElement extends MockSvgNode {}

if (typeof globalThis.document === 'undefined') {
  globalThis.SVGGraphicsElement = MockSvgNode;
  globalThis.SVGPathElement = MockSvgPathElement;
  globalThis.SVGGElement = MockSvgGElement;
  globalThis.document = {
    body: new MockSvgNode('body'),
    createElement: (tag) => new MockSvgNode(tag),
    createElementNS: (_ns, tag) => {
      if (tag === 'path') return new MockSvgPathElement(tag);
      if (tag === 'g') return new MockSvgGElement(tag);
      return new MockSvgNode(tag);
    },
  };
}

import { parseWord } from '@zsnout/ithkuil/parse/index.js';
import { glossWord } from '@zsnout/ithkuil/gloss/index.js';
import { Anchor, CharacterRow, getBBox, textToScript } from '@zsnout/ithkuil/script/index.js';

function cleanToken(tok) {
  return tok.replace(/^[.,!?;:"]+|[.,!?;:"]+$/g, '');
}

function validateSentence(text, includeParsed = false) {
  const rawTokens = text.trim().split(/\s+/).map(cleanToken).filter(Boolean);
  const results = [];
  let skipNextAsProperNoun = false;

  for (const word of rawTokens) {
    if (skipNextAsProperNoun) {
      skipNextAsProperNoun = false;
      results.push({
        word,
        ok: true,
        kind: 'PROPER_NOUN',
        gloss: `PROPER_NOUN:${word}`,
      });
      continue;
    }

    let parsed;
    let errMsg = null;
    try {
      parsed = parseWord(word);
    } catch (err) {
      errMsg = err?.message || String(err);
    }

    if (parsed) {
      const g = glossWord(parsed);
      if (parsed.type === 'CAR' || g.short === '[CAR]' || (g.short && g.short.toLowerCase().includes('carrier'))) {
        skipNextAsProperNoun = true;
      }
      const entry = {
        word,
        ok: true,
        kind: parsed.type || 'WORD',
        gloss: g.short,
      };
      if (includeParsed) {
        entry.glossFull = g.full;
        entry.parsed = {
          type: parsed.type || null,
          shortcut: parsed.shortcut || null,
          stem: parsed.stem ?? null,
          version: parsed.version || null,
          root: parsed.root || null,
          ca: parsed.ca || null,
          case: parsed.case || null,
          illocutionValidation: parsed.illocutionValidation || null,
          referents: parsed.referents || null,
          slotVAffixes: parsed.slotVAffixes || [],
          slotVIIAffixes: parsed.slotVIIAffixes || [],
          vn: parsed.vn || null,
          cn: parsed.cn || null,
          mood: parsed.mood || null,
          caseScope: parsed.caseScope || null,
        };
      }
      results.push(entry);
    } else {
      results.push({
        word,
        ok: false,
        kind: 'INVALID',
        gloss: null,
        error: errMsg || `Unrecognized by @zsnout/ithkuil parser: ${word}`,
      });
    }
  }

  const validCount = results.filter((r) => r.ok).length;
  return {
    ok: validCount === results.length && results.length > 0,
    total: results.length,
    valid_count: validCount,
    words: results,
  };
}

function wrapTextLines(str, maxChars) {
  const words = String(str).trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const lines = [];
  let cur = '';
  for (const w of words) {
    const next = cur ? `${cur} ${w}` : w;
    if (cur && next.length > maxChars) {
      lines.push(cur);
      cur = w;
    } else {
      cur = next;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

function generateScriptSvg(text, outPath, options = {}) {
  const handwritten = Boolean(options.handwritten);
  const perRow = Math.max(1, Number(options.perRow) || 8);
  const res = textToScript(text, { handwritten });
  if (!res.ok) {
    throw new Error(`textToScript failed: ${res.reason}`);
  }

  // Split all aksara glyphs into a single vertical column with at most `perRow` (default 8) glyphs per row
  const glyphs = res.value;
  const rowSlices = [];
  for (let i = 0; i < glyphs.length; i += perRow) {
    rowSlices.push(glyphs.slice(i, i + perRow));
  }

  const rowData = rowSlices.map((slice) => {
    const row = CharacterRow({ children: slice, compact: true, handwritten });
    const anchored = Anchor({ at: 'cc', children: row });
    const svgStr = anchored.toSvgString ? anchored.toSvgString() : String(anchored);
    let box = { x: -200, y: -60, width: 400, height: 120 };
    try {
      const b = getBBox(anchored);
      if (b && Number.isFinite(b.width) && b.width > 0) {
        box = b;
      }
    } catch {
      // keep fallback box
    }
    return { box, svgStr };
  });

  const maxContentW = Math.max(...rowData.map((r) => r.box.width), 320);
  const maxRowH = Math.max(...rowData.map((r) => r.box.height), 140);
  const rowStep = Math.max(185, Math.ceil(maxRowH + 52));
  const padX = 56;
  const vw = maxContentW + padX * 2;
  const vx = -vw / 2;
  const leftX = -maxContentW / 2;

  const guideYs = [-70, -35, 0, 35, 70];
  const allGuideLines = [];
  const rowGroups = [];

  rowData.forEach((r, idx) => {
    const cy = Math.round(idx * rowStep);
    const dx = rowData.length === 1 ? 0 : Number((leftX - r.box.x).toFixed(3));
    for (const gyOffset of guideYs) {
      const gy = cy + gyOffset;
      const stroke = gyOffset === 0 ? '#cbd5e1' : '#e2e8f0';
      const sw = gyOffset === 0 ? '1.1' : '0.85';
      allGuideLines.push(
        `<line x1="${Number(vx.toFixed(3))}" y1="${gy}" x2="${Number((vx + vw).toFixed(3))}" y2="${gy}" stroke="${stroke}" stroke-width="${sw}"/>`
      );
    }
    rowGroups.push(`<g transform="translate(${dx}, ${cy})">${r.svgStr}</g>`);
  });

  const firstBox = rowData[0].box;
  const lastCy = (rowData.length - 1) * rowStep;
  const lastBox = rowData[rowData.length - 1].box;
  const topExtent = Math.min(-75, firstBox.y - 34);
  const bottomExtent = Math.max(lastCy + 78, lastCy + lastBox.y + lastBox.height + 28);

  const escapeXml = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const maxLabelChars = Math.max(36, Math.floor(maxContentW / 7.5));

  const titleLines = options.title ? wrapTextLines(options.title, maxLabelChars) : [];
  const titleBlockH = titleLines.length ? titleLines.length * 20 + 12 : 0;
  const svgVy = topExtent - titleBlockH;
  const titleHeader = titleLines
    .map(
      (line, i) =>
        `<text x="0" y="${svgVy + 20 + i * 20}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="#1e293b">${escapeXml(line)}</text>`
    )
    .join('\n  ');

  const captionLines = options.caption !== false ? wrapTextLines(text, maxLabelChars) : [];
  const captionBlockH = captionLines.length ? captionLines.length * 20 + 14 : 0;
  const romanizedCaption = captionLines
    .map(
      (line, i) =>
        `<text x="0" y="${bottomExtent + 16 + i * 20}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="14" fill="#475569">${escapeXml(line)}</text>`
    )
    .join('\n  ');

  const totalH = bottomExtent - svgVy + captionBlockH;
  const glyphGroupAttrs = handwritten
    ? 'fill="none" stroke="#0f172a" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"'
    : 'fill="#0f172a"';
  const svgContent = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vx} ${svgVy} ${vw} ${totalH}" width="${Math.max(480, Math.round(vw * 1.35))}" height="${Math.max(200, Math.round(totalH * 1.35))}">
  <rect x="${vx}" y="${svgVy}" width="${vw}" height="${totalH}" fill="#ffffff"/>
  ${titleHeader}
  ${allGuideLines.join('\n  ')}
  <g ${glyphGroupAttrs}>
    ${rowGroups.join('\n    ')}
  </g>
  ${romanizedCaption}
</svg>`;
  if (outPath) {
    fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
    fs.writeFileSync(outPath, svgContent, 'utf8');
  }
  const result = {
    ok: true,
    glyphs: glyphs.length,
    rows: rowData.length,
    perRow,
    outPath: outPath || null,
    svgPreview: svgContent.slice(0, 240),
  };
  if (options.includeSvg) {
    result.svg = svgContent;
  }
  return result;
}

const args = process.argv.slice(2);
const modeIdx = args.indexOf('--script');
if (modeIdx !== -1) {
  const text = args[modeIdx + 1] || '';
  const outIdx = args.indexOf('--out');
  const outPath = outIdx !== -1 ? args[outIdx + 1] : null;
  const titleIdx = args.indexOf('--title');
  const title = titleIdx !== -1 ? args[titleIdx + 1] : null;
  const perRowIdx = args.indexOf('--per-row');
  const perRow = perRowIdx !== -1 ? parseInt(args[perRowIdx + 1], 10) : 8;
  const handwritten = args.includes('--handwritten');
  const includeSvg = args.includes('--include-svg');
  console.log(JSON.stringify(generateScriptSvg(text, outPath, { handwritten, title, includeSvg, perRow }), null, 2));
} else if (args.includes('--parse')) {
  const parseIdx = args.indexOf('--parse');
  const text = parseIdx !== -1 ? args[parseIdx + 1] || '' : args.join(' ');
  console.log(JSON.stringify(validateSentence(text, true), null, 2));
} else {
  const valIdx = args.indexOf('--validate');
  const text = valIdx !== -1 ? args[valIdx + 1] || '' : args.join(' ');
  console.log(JSON.stringify(validateSentence(text, false), null, 2));
}
