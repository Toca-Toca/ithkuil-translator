"""Sync all 4 stems (0..3) of official New Ithkuil roots from @zsnout/ithkuil into roots.json."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess


def clean_text(s: str) -> str:
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = re.sub(r"\s*\[[^\]]*\]", "", s)
    s = s.replace("†", "").replace("?", "").replace("⏰", "").strip()
    return re.sub(r"\s+", " ", s).strip()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dump_path = Path(__file__).resolve().parent / "zsnout_roots_dump.json"
    roots_path = repo_root / "src" / "ithkuil_translator" / "data" / "roots.json"

    if not dump_path.exists():
        subprocess.run(
            [
                "node",
                "-e",
                "import('./tools/zsnout-validator/node_modules/@zsnout/ithkuil/data/roots-latest.js')"
                ".then(async m => { const fs = await import('node:fs'); "
                "fs.writeFileSync('tools/zsnout-validator/zsnout_roots_dump.json', JSON.stringify(m.roots)); })",
            ],
            cwd=str(repo_root),
            check=True,
        )

    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    data = json.loads(roots_path.read_text(encoding="utf-8"))
    existing_roots = data.setdefault("roots", {})
    stem_glosses: dict[str, dict[str, str]] = {}

    added = 0
    for item in dump:
        cr = item["cr"]
        stems = item.get("stems") or []
        cr_map: dict[str, str] = {}
        for idx, raw_s in enumerate(stems):
            if raw_s:
                cr_map[str(idx)] = raw_s.strip()
        if cr_map:
            stem_glosses[cr] = cr_map

        # Priority: Stem 1, 2, 3 first, then Stem 0 fallback
        for idx in (1, 2, 3, 0):
            if idx >= len(stems) or not stems[idx]:
                continue
            raw_s = stems[idx]
            if (raw_s.startswith("[") and raw_s.endswith("]")) or "* for " in raw_s.lower() or "stem 1:" in raw_s.lower():
                continue
            effective_stem = idx if idx in (1, 2, 3) else 1
            parts = [clean_text(p) for p in re.split(r"[/;]", raw_s) if clean_text(p)]
            for part in parts:
                low = part.lower().strip(".,\"' ")
                if not low or len(low) < 2 or len(low.split()) > 4:
                    continue
                if low.startswith(("a ", "an ", "the ", "to ", "of ", "for ", "in ", "on ")):
                    continue
                if low not in existing_roots:
                    existing_roots[low] = {
                        "cr": cr,
                        "stem": effective_stem,
                        "gloss_en": " / ".join(parts[:3]),
                        "gloss_id": " / ".join(parts[:3]),
                    }
                    added += 1

    data["stem_glosses"] = stem_glosses
    roots_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    dump_path.unlink(missing_ok=True)
    print(f"Added multi-stem keywords: {added} | Total roots: {len(existing_roots)} | Stem gloss CRs: {len(stem_glosses)}")
    for k in ("week", "month", "laugh", "snicker", "chuckle", "software", "firmware", "operating system", "keyboard", "mouse", "programming", "project"):
        print(f"  {k}: {existing_roots.get(k)}")


if __name__ == "__main__":
    main()
