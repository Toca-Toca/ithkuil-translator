/**
 * Official New Ithkuil (Ithkuil IV) validator and SVG calligraphic script generator
 * powered by @zsnout/ithkuil (MIT License, by sakawi / zsakowitz).
 */

import fs from 'node:fs';
import path from 'node:path';

class MockSvgNode {
  constructor(tag) {
    this.tag = tag;
    this.attrs = {};
    this.children = [];
    this.parentNode = null;
    this.nextSibling = null;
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
  insertBefore(item, _ref) {
    this.append(item);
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
      const nums = this.attrs.d.match(/[-+]?\d*\.?\d+(?:e[-+]?\d+)?/gi) || [];
      for (let i = 0; i + 1 < nums.length; i += 2) {
        expand(parseFloat(nums[i]) + tx, parseFloat(nums[i + 1]) + ty);
      }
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
      return { x: -20, y: -30, width: 40, height: 60 };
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

function validateSentence(text) {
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
      results.push({
        word,
        ok: true,
        kind: parsed.type || 'WORD',
        gloss: g.short,
      });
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

function generateScriptSvg(text, outPath) {
  const res = textToScript(text);
  if (!res.ok) {
    throw new Error(`textToScript failed: ${res.reason}`);
  }
  const row = CharacterRow({ children: res.value, compact: true });
  const anchored = Anchor({ at: 'cc', children: row });
  const innerSvg = anchored.toSvgString ? anchored.toSvgString() : String(anchored);

  let vx = -600;
  let vy = -120;
  let vw = 1200;
  let vh = 240;
  try {
    const box = getBBox(anchored);
    if (box && Number.isFinite(box.width) && box.width > 0) {
      const pad = 32;
      vx = box.x - pad;
      vy = box.y - pad;
      vw = box.width + pad * 2;
      vh = box.height + pad * 2;
    }
  } catch {
    // fallback default viewBox
  }

  const svgContent = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vx} ${vy} ${vw} ${vh}" width="${Math.max(400, Math.round(vw * 1.4))}" height="${Math.max(180, Math.round(vh * 1.4))}">
  <rect x="${vx}" y="${vy}" width="${vw}" height="${vh}" fill="#f8fafc"/>
  <g fill="#0f172a">${innerSvg}</g>
</svg>`;
  if (outPath) {
    fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
    fs.writeFileSync(outPath, svgContent, 'utf8');
  }
  return { ok: true, glyphs: res.value.length, outPath: outPath || null, svgPreview: svgContent.slice(0, 220) };
}

const args = process.argv.slice(2);
const modeIdx = args.indexOf('--script');
if (modeIdx !== -1) {
  const text = args[modeIdx + 1] || '';
  const outIdx = args.indexOf('--out');
  const outPath = outIdx !== -1 ? args[outIdx + 1] : null;
  console.log(JSON.stringify(generateScriptSvg(text, outPath), null, 2));
} else {
  const valIdx = args.indexOf('--validate');
  const text = valIdx !== -1 ? args[valIdx + 1] || '' : args.join(' ');
  console.log(JSON.stringify(validateSentence(text), null, 2));
}
