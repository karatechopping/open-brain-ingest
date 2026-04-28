#!/usr/bin/env python3
"""
ingest.py — Extract teaching concepts from a transcript and capture to Open Brain.

Three-pass process:
  Pass 1 (structure):  LLM returns line numbers for topic headings → Python inserts
                       them safely → written back to the same file
  Pass 2 (extract):    Each heading section sent to LLM separately → individual
                       concepts upserted to Open Brain
  Pass 3 (synthesise): All concepts sent to LLM → 8-12 themed synthesis paragraphs
                       upserted to Open Brain + Teaching Extract written to the same
                       folder as the transcript

The Teaching Extract (<title> - Teaching Extract.md) is always written — dry-run or
not. It contains themed summaries at the top and all individual concepts below.

Usage (run from the folder containing the transcript):
  ingest transcript.md
  ingest "My Training Session.md" --dry-run
  ingest transcript.md --model anthropic/claude-sonnet-4-6
  ingest transcript.md --dry-run --preview-all
  ingest transcript.md --structure-only
  ingest transcript.md --synthesis-only
  ingest transcript.md --concepts-file reviewed-concepts.md
"""

import argparse
import hashlib
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import requests
except ImportError:
    print("Missing dependency: requests")
    print("Run: pip install requests")
    sys.exit(1)


# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_EXTRACTION_MODEL = "anthropic/claude-haiku-4.5"
DEFAULT_HEADING_MODEL = "anthropic/claude-haiku-4.5"
EMBEDDING_MODEL = "openai/text-embedding-3-small"

MAX_RETRIES = 3
RETRY_BACKOFF = 2
OPENING_TRIM_SCAN_LINES = 220


# ── Prompts ───────────────────────────────────────────────────────────────────

HEADING_PROMPT = """\
You are analyzing a training or educational transcript. Identify where the topic changes.

This is a transcript, so it may contain housekeeping and admin chatter. Ignore pure admin:
audio checks, "can you hear me", tech problems, scheduling, replay or release timing,
people joining/leaving, chat moderation, payment/logistics, and other non-teaching asides.
Also ignore end-of-session selling and wrap-up: closing remarks, offers, enrollment pitches,
discounts, bonuses, deadlines, payment plans, and next-step purchase instructions.

Do preserve teaching Q&A. The instructor often answers questions during or after a section;
if their answer expands, clarifies, gives an example, handles an objection, or teaches an
edge case, that belongs in the nearest relevant teaching section or its own heading.

The transcript lines are numbered. Return ONLY a list of line numbers and heading text \
where a new topic begins, one per line, in EXACTLY this format:
42: The Core Framework
87: Three Types of Examples
156: How to Handle Objections

Rules:
- Return NOTHING else — no intro, no explanation, no markdown, just the list
- Line numbers must exactly match numbers in the transcript
- Headings should describe what is being taught in that section (title case)
- Aim for 8-15 headings for a long transcript (one per major topic shift)
- Do not place a heading in the first 20 lines
- Do not place headings on consecutive lines
- Do not create headings for pure admin or logistics sections
- Do not create headings for closing remarks, offers, enrollment pitches,
  discounts, bonuses, payment plans, deadlines, or other sales logistics
- Keep Q&A sections when the answer contains substantive teaching content

Numbered transcript:
{numbered_content}"""

OPENING_CUT_PROMPT = """\
You are locating the point where a transcript stops doing opening housekeeping and starts substantive teaching.

Housekeeping includes greetings, audio or tech checks, webinar/show intro, recap of previous episode,
self-introduction, group/community plug, logistics, handout/replay notes, admin, banter, disclaimers,
"we'll start in a minute", permission to interrupt, notes about what will be covered, agenda/setup,
and other preamble.

Substantive teaching starts at the first line that belongs in a teaching extract: the speaker has begun
explaining the lesson, framework, tactic, example, objection, positioning idea, or real conceptual setup.

Important:
- Do NOT pick a line that merely says teaching is about to start soon
- If lines like "Let's dive right in" or "Today we're going to talk about..." directly begin the lesson,
  they count as the teaching start
- Do NOT pick lines that only describe the session plan, checklist, categories of notes, recording setup,
  or invitation to ask questions later
- If there is no substantive teaching anywhere in this excerpt, return NONE

Return EXACTLY one line in one of these formats:
START_LINE: 47
START_LINE: NONE

Numbered transcript excerpt:
{numbered_content}"""

SYNTHESIS_PROMPT = """\
You are synthesizing extracted concepts from a training transcript into \
themed reference summaries for a personal knowledge base.

Training: {title}
Total concepts: {n}

Read all concepts below. Group them into 8-12 themes and write a 250-350 word \
synthesis for each theme. Each synthesis must:
- Stand alone — readable with zero prior context
- Cover every key idea in that theme using the instructor's own logic and language
- Name specific techniques, frameworks, and examples from the concepts
- Be immediately useful as a quick reference

Return ONLY the themed summaries in EXACTLY this format (nothing else):
THEME: Theme Name Here
SYNTHESIS:
[synthesis text]
<<<END>>>

Concepts:
{concepts}"""

EXTRACTION_PROMPT = """\
You are extracting teaching concepts from a section of a training transcript.

Section: {section_title}
Source: {source}

This is a transcript. Ignore pure admin and housekeeping content: audio checks, "can you
hear me", tech problems, scheduling, replay or release timing, people joining/leaving,
chat moderation, payment/logistics, and other non-teaching asides.

Also ignore end-of-session selling and wrap-up: closing remarks, offers, enrollment pitches,
discounts, bonuses, deadlines, payment plans, and next-step purchase instructions.

Do keep Q&A when the instructor's answer teaches something. Questions and answers often
contain clarifications, examples, objections, edge cases, or practical applications.
Extract the teaching substance from those answers.

Extract EVERY distinct concept, framework, technique, formula, story, and example \
from this section. For each one write:

TITLE: short concept name
CONTENT:
150-300 word standalone thought. Use the instructor's own logic and language. Include \
SPECIFIC example stories with their ACTUAL details — not "the instructor gave an example" \
but the real content: names, scenarios, what happened. Must make sense to someone with \
zero prior context.
<<<END>>>

Repeat for every concept. Do not skip anything. Do not add commentary outside the format.

Section content:
{content}"""


# ── Credentials ───────────────────────────────────────────────────────────────

def load_env():
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# ── Helpers ───────────────────────────────────────────────────────────────────

def source_slug(path: Path) -> str:
    """Derive a stable lowercase source tag from the transcript's parent folder name."""
    name = path.parent.name or path.stem
    name = re.sub(r"\s+-\s+Transcript$", "", name.strip(), flags=re.IGNORECASE)
    return re.sub(r"[^a-zA-Z0-9]+", "-", name.lower()).strip("-") or "transcript"


def source_label(path: Path) -> str:
    """Human-readable source label from the parent folder name."""
    return path.parent.name or path.stem


def teaching_extract_title(title: str) -> str:
    """Remove transcript suffixes from generated Teaching Extract filenames."""
    return re.sub(r"\s+-\s+Transcript$", "", title.strip(), flags=re.IGNORECASE)


def parse_meta_args(pairs: list[str]) -> dict:
    """Parse ['key=value', ...] into a dict; comma-separated values become lists."""
    result = {}
    for kv in pairs:
        if "=" not in kv:
            print(f"Warning: ignoring --meta {kv!r} (expected KEY=VALUE)", file=sys.stderr)
            continue
        k, _, v = kv.partition("=")
        k = k.strip()
        result[k] = [s.strip() for s in v.split(",") if s.strip()] if "," in v else v.strip()
    return result


def merge_meta(base: dict, extra: dict) -> dict:
    """Merge extra into base; for 'topics' and 'people' extend the list rather than replace."""
    result = {**base}
    for k, v in extra.items():
        if k in ("topics", "people") and k in result:
            existing = result[k] if isinstance(result[k], list) else [result[k]]
            new = v if isinstance(v, list) else [v]
            result[k] = list(dict.fromkeys(existing + new))
        else:
            result[k] = v
    return result


# ── Pre-processing ────────────────────────────────────────────────────────────

def rewrap_if_needed(content: str) -> str:
    """Split a blob transcript into one-sentence-per-line if it's too dense to structure."""
    lines = [l for l in content.splitlines() if l.strip()]
    if not lines:
        return content
    avg_words = len(content.split()) / len(lines)
    if avg_words < 80:
        return content
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"])', content)
    word_count = len(content.split())
    # Speech transcripts often lack uppercase after punctuation — fall back to word chunks
    if len(sentences) < word_count / 100:
        words = content.split()
        sentences = [" ".join(words[i:i + 150]) for i in range(0, len(words), 150)]
    return "\n".join(s.strip() for s in sentences if s.strip())


# ── Pass 0/1: Opening Cut + Structure ────────────────────────────────────────

def detect_teaching_start_line(
    content: str,
    api_key: str,
    model: str,
    max_scan_lines: int = OPENING_TRIM_SCAN_LINES,
) -> int:
    lines = content.splitlines()
    excerpt = lines[:max_scan_lines]
    numbered = "\n".join(f"{i + 1}: {line}" for i, line in enumerate(excerpt))
    prompt = OPENING_CUT_PROMPT.format(numbered_content=numbered)

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 80,
                },
                timeout=60,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"] or ""
            start_line = _parse_start_line_response(raw, max_line=len(excerpt))
            if start_line is not None:
                return start_line
            raise ValueError(f"Unparseable teaching start response: {raw!r}")
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                print(f"  Opening cut retry in {wait}s: {e}", flush=True)
                time.sleep(wait)
            else:
                print(f"  Opening cut failed: {e}", flush=True)
    return 1


def _parse_start_line_response(raw: str, max_line: int) -> int | None:
    match = re.search(r"START_LINE:\s*(NONE|\d+)", raw.strip(), re.IGNORECASE)
    if not match:
        return None
    value = match.group(1).upper()
    if value == "NONE":
        return 1
    line_num = int(value)
    if 1 <= line_num <= max_line:
        return line_num
    return None


def detect_headings(
    content: str,
    api_key: str,
    model: str,
    start_line: int = 1,
) -> list[tuple[int, str]]:
    lines = content.splitlines()
    excerpt = lines[start_line - 1:] if start_line > 1 else lines
    numbered = "\n".join(
        f"{start_line + i}: {line}"
        for i, line in enumerate(excerpt)
    )
    prompt = HEADING_PROMPT.format(numbered_content=numbered)

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 2000,
                },
                timeout=120,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"] or ""
            return _parse_heading_response(raw, total_lines=len(lines), min_line=start_line)
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                print(f"  Heading detection retry in {wait}s: {e}", flush=True)
                time.sleep(wait)
            else:
                print(f"  Heading detection failed: {e}", flush=True)
    return []


def _parse_heading_response(
    raw: str,
    total_lines: int,
    min_line: int = 1,
) -> list[tuple[int, str]]:
    headings = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+):\s*(.+)$", line)
        if not m:
            continue
        line_num = int(m.group(1))
        heading_text = m.group(2).strip()
        if min_line <= line_num <= total_lines and heading_text:
            headings.append((line_num, heading_text))
    seen = set()
    result = []
    for line_num, text in sorted(headings):
        if line_num not in seen:
            seen.add(line_num)
            result.append((line_num, text))
    return result


def insert_headings(content: str, headings: list[tuple[int, str]]) -> str:
    lines = content.splitlines()
    for line_num, heading_text in sorted(headings, reverse=True):
        insert_pos = max(0, min(line_num - 1, len(lines)))
        lines.insert(insert_pos, f"\n## {heading_text}\n")
    return "\n".join(lines)


# ── Pass 2: Chunk + Extract ───────────────────────────────────────────────────

def build_extraction_content(
    content: str,
    teaching_start_line: int,
    headings: list[tuple[int, str]],
) -> str:
    trimmed_lines = content.splitlines()[teaching_start_line - 1:]
    trimmed_content = "\n".join(trimmed_lines).strip()
    if not trimmed_content:
        return ""
    adjusted_headings = [
        (line_num - teaching_start_line + 1, text)
        for line_num, text in headings
        if line_num >= teaching_start_line
    ]
    return insert_headings(trimmed_content, adjusted_headings)


def chunk_by_headings(content: str, fallback_title: str) -> list[tuple[str, str]]:
    parts = re.split(r"^(##\s+.+)$", content, flags=re.MULTILINE)
    chunks = []
    current_title = fallback_title
    current_lines = []

    for part in parts:
        if re.match(r"^##\s+", part.strip()):
            text = "\n".join(current_lines).strip()
            if text and len(text.split()) > 30:
                chunks.append((current_title, text))
            current_title = part.strip().lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(part)

    text = "\n".join(current_lines).strip()
    if text and len(text.split()) > 30:
        chunks.append((current_title, text))

    return chunks


def extract_from_section(
    section_content: str,
    section_title: str,
    source: str,
    api_key: str,
    model: str,
) -> list[dict]:
    prompt = EXTRACTION_PROMPT.format(
        section_title=section_title,
        source=source,
        content=section_content,
    )

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 4000,
                },
                timeout=120,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"] or ""
            if not raw.strip():
                raise ValueError("Empty response from model")
            thoughts = _parse_delimiter_response(raw)
            if not thoughts:
                raise ValueError(f"No concepts parsed from response: {raw[:200]}")
            return thoughts
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                print(f"    Retry in {wait}s: {e}", flush=True)
                time.sleep(wait)
            else:
                print(f"    Section extraction failed: {e}", flush=True)
    return []


def _parse_delimiter_response(raw: str) -> list[dict]:
    thoughts = []
    blocks = raw.split("<<<END>>>")
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        title_match = re.search(r"TITLE:\s*(.+)", block)
        content_match = re.search(r"CONTENT:\s*\n([\s\S]+)", block)
        if title_match and content_match:
            thoughts.append({
                "title": title_match.group(1).strip(),
                "content": content_match.group(1).strip(),
            })
    return thoughts


def append_dry_run_output(output_path: Path, title: str, thoughts: list[dict]) -> None:
    lines = [
        f"## {title}",
        "",
        f"{len(thoughts)} concepts extracted.",
        "",
    ]
    for i, thought in enumerate(thoughts, start=1):
        lines.extend([
            f"### {i}. {thought['title']}",
            "",
            thought["content"],
            "",
        ])
    with output_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n\n")


# ── Concepts file parser ───────────────────────────────────────────────────────

def parse_concepts_file(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    thoughts = []
    blocks = re.split(r"^###\s+\d+\.\s+", text, flags=re.MULTILINE)
    for block in blocks[1:]:
        lines = block.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        content = "\n".join(lines[1:]).strip()
        if title and content:
            thoughts.append({"title": title, "content": content})
    return thoughts


# ── Pass 3: Synthesis ─────────────────────────────────────────────────────────

def generate_synthesis(
    thoughts: list[dict],
    title: str,
    api_key: str,
    model: str,
) -> list[dict]:
    concepts_text = "\n\n".join(
        f"Concept {i}: {t['title']}\n{t['content']}"
        for i, t in enumerate(thoughts, start=1)
    )
    prompt = SYNTHESIS_PROMPT.format(title=title, n=len(thoughts), concepts=concepts_text)

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 8000,
                },
                timeout=180,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"] or ""
            if not raw.strip():
                raise ValueError("Empty synthesis response")
            themes = _parse_synthesis_response(raw)
            if not themes:
                raise ValueError(f"No themes parsed: {raw[:200]}")
            return themes
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                print(f"  Synthesis retry in {wait}s: {e}", flush=True)
                time.sleep(wait)
            else:
                print(f"  Synthesis failed: {e}", flush=True)
    return []


def _parse_synthesis_response(raw: str) -> list[dict]:
    themes = []
    for block in raw.split("<<<END>>>"):
        block = block.strip()
        if not block:
            continue
        theme_match = re.search(r"THEME:\s*(.+)", block)
        synthesis_match = re.search(r"SYNTHESIS:\s*\n([\s\S]+)", block)
        if theme_match and synthesis_match:
            themes.append({
                "theme": theme_match.group(1).strip(),
                "synthesis": synthesis_match.group(1).strip(),
            })
    return themes


def write_teaching_extract(
    path: Path,
    title: str,
    synthesis_themes: list[dict],
    thoughts: list[dict],
) -> None:
    date_str = datetime.now().strftime("%Y-%m-%d")
    lines = [
        f"# {title} — Teaching Extract",
        "",
        f"*{len(thoughts)} concepts · {len(synthesis_themes)} themes · Generated {date_str}*",
        "",
        "---",
        "",
    ]

    if synthesis_themes:
        lines += ["## Themes", ""]
        for theme in synthesis_themes:
            lines += [
                f"### {theme['theme']}",
                "",
                theme["synthesis"],
                "",
                "---",
                "",
            ]

    lines += ["## All Concepts", ""]
    for i, thought in enumerate(thoughts, start=1):
        lines += [
            f"### {i}. {thought['title']}",
            "",
            thought["content"],
            "",
            "---",
            "",
        ]

    path.write_text("\n".join(lines), encoding="utf-8")


# ── Embeddings + Supabase ─────────────────────────────────────────────────────

def generate_embedding(text: str, api_key: str) -> list[float] | None:
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": EMBEDDING_MODEL, "input": text[:8000]},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["data"][0]["embedding"]
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                if getattr(getattr(e, "response", None), "status_code", None) == 429:
                    print(f"  Rate limited — retrying in {wait}s", flush=True)
                time.sleep(wait)
            else:
                print(f"  Embedding failed: {e}", flush=True)
    return None


def insert_thought(
    content: str,
    embedding: list[float] | None,
    metadata: dict,
    supabase_url: str,
    supabase_key: str,
) -> str:
    headers = {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(MAX_RETRIES):
        try:
            upsert_resp = requests.post(
                f"{supabase_url}/rest/v1/rpc/upsert_thought",
                headers=headers,
                json={
                    "p_content": content,
                    "p_payload": {"metadata": metadata},
                },
                timeout=15,
            )
            upsert_resp.raise_for_status()
            thought_id = upsert_resp.json().get("id")

            if embedding and thought_id:
                emb_resp = requests.patch(
                    f"{supabase_url}/rest/v1/thoughts?id=eq.{thought_id}",
                    headers={**headers, "Prefer": "return=minimal"},
                    json={"embedding": embedding},
                    timeout=15,
                )
                emb_resp.raise_for_status()

            return "inserted"
        except requests.RequestException as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if attempt < MAX_RETRIES - 1 and status in (429, 500, 502, 503, 504):
                time.sleep(RETRY_BACKOFF * (2 ** attempt))
                continue
            print(f"  Insert failed: {e}", flush=True)
            return "failed"
    return "failed"


def delete_synthesis_thoughts(training: str, supabase_url: str, supabase_key: str) -> None:
    headers = {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
        "Prefer": "return=minimal",
    }
    try:
        requests.delete(
            f"{supabase_url}/rest/v1/thoughts",
            headers=headers,
            params={"metadata": f'cs.{{"training":"{training}","is_synthesis":true}}'},
            timeout=15,
        )
    except Exception as e:
        print(f"  Warning: could not clear old synthesis thoughts: {e}", flush=True)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def process_file(
    md_path: Path,
    title: str,
    api_key: str,
    supabase_url: str,
    supabase_key: str,
    extraction_model: str,
    heading_model: str,
    dry_run: bool,
    structure_only: bool,
    synthesis_only: bool,
    concepts_file: Path | None,
    preview_limit: int | None,
    preview_full: bool,
    dry_run_output: Path | None,
    extra_meta: dict | None = None,
    no_opening_cut: bool = False,
) -> int:
    content = md_path.read_text(encoding="utf-8").strip()
    content = rewrap_if_needed(content)
    word_count = len(content.split())
    print(f"  {word_count:,} words", flush=True)

    if no_opening_cut:
        teaching_start_line = 1
    else:
        teaching_start_line = detect_teaching_start_line(content, api_key, heading_model)
        if teaching_start_line > 1:
            print(f"  Opening housekeeping ignored through line {teaching_start_line - 1}", flush=True)

    # ── Pass 1: Structure ──────────────────────────────────────────────────────
    if re.search(r"^##\s+", content, re.MULTILINE):
        print("  Headings already present — skipping heading detection", flush=True)
        structured_content = content
        extraction_content = "\n".join(
            structured_content.splitlines()[teaching_start_line - 1:]
        ).strip()
    else:
        print("  Detecting topic headings...", flush=True)
        headings = detect_headings(content, api_key, heading_model, start_line=teaching_start_line)
        print(f"  Found {len(headings)} topic sections", flush=True)
        for line_num, text in headings:
            print(f"    Line {line_num}: {text}", flush=True)

        structured_content = insert_headings(content, headings)
        extraction_content = build_extraction_content(
            content, teaching_start_line=teaching_start_line, headings=headings,
        )
        md_path.write_text(structured_content, encoding="utf-8")
        print(f"  Headings inserted → {md_path.name}", flush=True)

    if structure_only:
        return 0

    # ── Pass 2: Extract ────────────────────────────────────────────────────────
    if concepts_file:
        print(f"  Loading concepts from {concepts_file}", flush=True)
        all_thoughts = parse_concepts_file(concepts_file)
        print(f"  Total: {len(all_thoughts)} concepts loaded", flush=True)
        if not all_thoughts:
            print(f"  Error: no concepts found in {concepts_file}", flush=True)
            return 0
    else:
        chunks = chunk_by_headings(extraction_content, fallback_title=title)
        print(f"  Extracting from {len(chunks)} sections...", flush=True)
        all_thoughts = []
        for section_title, section_content in chunks:
            section_words = len(section_content.split())
            print(f"  → [{section_title}] ({section_words:,} words)", flush=True)
            thoughts = extract_from_section(
                section_content=section_content,
                section_title=section_title,
                source=title,
                api_key=api_key,
                model=extraction_model,
            )
            print(f"    {len(thoughts)} concepts", flush=True)
            all_thoughts.extend(thoughts)
        print(f"  Total: {len(all_thoughts)} concepts extracted", flush=True)

    # ── Pass 3: Synthesis ──────────────────────────────────────────────────────
    print("  Generating themed synthesis...", flush=True)
    synthesis_themes = generate_synthesis(all_thoughts, title, api_key, extraction_model)
    print(f"  {len(synthesis_themes)} themes generated", flush=True)

    extract_title = teaching_extract_title(title)
    teaching_extract_path = md_path.parent / f"{extract_title} - Teaching Extract.md"
    write_teaching_extract(teaching_extract_path, title, synthesis_themes, all_thoughts)
    print(f"  Teaching Extract → {teaching_extract_path.name}", flush=True)

    # ── Dry-run preview ────────────────────────────────────────────────────────
    if dry_run:
        if dry_run_output:
            append_dry_run_output(dry_run_output, title, all_thoughts)
            print(f"  Raw output → {dry_run_output}", flush=True)
        preview_thoughts = all_thoughts if preview_limit is None else all_thoughts[:preview_limit]
        for t in preview_thoughts:
            if preview_full:
                print(f"\n    [{t['title']}]\n{t['content']}\n", flush=True)
            else:
                preview = t["content"][:120].replace("\n", " ")
                print(f"    [{t['title']}] {preview}...", flush=True)
        if preview_limit is not None and len(all_thoughts) > preview_limit:
            print(f"    ... and {len(all_thoughts) - preview_limit} more", flush=True)
        return len(all_thoughts)

    # ── Embed + insert concepts ────────────────────────────────────────────────
    src_slug = source_slug(md_path)
    src_label = source_label(md_path)
    inserted = 0
    _extra = extra_meta or {}

    if not synthesis_only:
        for i, thought in enumerate(all_thoughts):
            full_content = f"[{src_label}: {title} | {thought['title']}] {thought['content']}"
            embedding = generate_embedding(full_content, api_key)
            if embedding:
                time.sleep(0.15)

            result = insert_thought(
                content=full_content,
                embedding=embedding,
                metadata=merge_meta({
                    "source": src_slug,
                    "source_type": "training_transcript",
                    "type": "reference",
                    "topics": [src_slug],
                    "training": title,
                    "source_file": md_path.name,
                    "concept": thought["title"],
                    "concept_index": i + 1,
                    "date": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d"),
                }, _extra),
                supabase_url=supabase_url,
                supabase_key=supabase_key,
            )
            if result in ("inserted", "duplicate"):
                inserted += 1
            else:
                print(f"  Failed to insert: {thought['title']}", flush=True)

            if (i + 1) % 5 == 0:
                print(f"  Progress: {i + 1}/{len(all_thoughts)}", flush=True)

    # ── Embed + insert synthesis thoughts ─────────────────────────────────────
    if synthesis_themes:
        delete_synthesis_thoughts(title, supabase_url, supabase_key)
        for theme in synthesis_themes:
            full_content = f"[{src_label}: {title} | Theme: {theme['theme']}] {theme['synthesis']}"
            embedding = generate_embedding(full_content, api_key)
            if embedding:
                time.sleep(0.15)
            insert_thought(
                content=full_content,
                embedding=embedding,
                metadata=merge_meta({
                    "source": src_slug,
                    "source_type": "training_synthesis",
                    "type": "reference",
                    "topics": [src_slug],
                    "training": title,
                    "synthesis_theme": theme["theme"],
                    "is_synthesis": True,
                }, _extra),
                supabase_url=supabase_url,
                supabase_key=supabase_key,
            )
        print(f"  {len(synthesis_themes)} synthesis thoughts upserted", flush=True)

    return inserted if not synthesis_only else len(all_thoughts)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    sys.stdout.reconfigure(line_buffering=True)
    load_env()

    parser = argparse.ArgumentParser(
        description="Extract teaching concepts from a transcript and capture to Open Brain.",
        usage="ingest <transcript.md> [options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
modes:
  (default)           Full pipeline: structure → extract → embed → insert into Supabase
  --teaching-extract  Structure + extract + write Teaching Extract file, but do NOT insert into Supabase.
                      Note: this still rewrites the transcript file with headings.
  --structure-only    Pass 1 only — detect topic headings and rewrite the transcript file. No extraction.
  --synthesis-only    Pass 3 only — re-generate themed synthesis from concepts already in Supabase.
                      Use after concepts are already inserted (e.g. to refresh synthesis).

examples:
  ingest "Session 01 - Transcript.md"
  ingest transcript.md --teaching-extract
  ingest transcript.md --teaching-extract --preview-full --preview-all
  ingest transcript.md --structure-only
  ingest transcript.md --synthesis-only
  ingest transcript.md --concepts-file reviewed.md
  ingest transcript.md --model anthropic/claude-sonnet-4-6
  ingest transcript.md --meta teacher="Colin Theriot" --meta topics="marketing,copywriting"
  ingest transcript.md --no-opening-cut

metadata notes:
  --meta values override the auto-derived source/slug defaults.
  topics and people are merged (not replaced) with the auto-derived values.
  Comma-separated values become lists: --meta topics="a,b,c" → ["a","b","c"]

env vars (or .env file in script directory):
  INGEST_OPENROUTER_API_KEY   required
  INGEST_SUPABASE_URL         required for live runs
  INGEST_SUPABASE_SERVICE_ROLE_KEY  required for live runs
  INGEST_MODEL                default extraction model
  INGEST_HEADING_MODEL        default heading-detection model
""",
    )
    parser.add_argument("filename", help="Transcript markdown file to ingest")
    parser.add_argument("--teaching-extract", action="store_true",
        help="Structure + extract + write Teaching Extract file, but skip Supabase insertion")
    parser.add_argument("--structure-only", action="store_true",
        help="Pass 1 only: detect headings and rewrite the transcript file. Stops before extraction.")
    parser.add_argument("--synthesis-only", action="store_true",
        help="Pass 3 only: re-generate themed synthesis. Skips concept insertion (assumes already in DB).")
    parser.add_argument("--model",
        help="OpenRouter extraction model (overrides INGEST_MODEL env var)")
    parser.add_argument("--heading-model",
        help="OpenRouter model for heading detection (overrides INGEST_HEADING_MODEL env var)")
    parser.add_argument("--preview-all", action="store_true",
        help="With --teaching-extract: print every concept preview (default: first 5)")
    parser.add_argument("--preview-limit", type=int, default=5,
        help="With --teaching-extract: number of concept previews (default: 5; 0 for none)")
    parser.add_argument("--preview-full", action="store_true",
        help="With --teaching-extract: print full concept text instead of 120-char preview")
    parser.add_argument("--extract-output",
        help="With --teaching-extract: also write raw extracted concepts to this markdown file")
    parser.add_argument("--concepts-file",
        help="Skip extraction (Pass 2) and load concepts from this file instead")
    parser.add_argument("--no-opening-cut", action="store_true",
        help="Skip opening housekeeping detection and process the full transcript from line 1")
    parser.add_argument("--meta", metavar="KEY=VALUE", action="append", default=[],
        help="Extra metadata to attach (repeatable); comma-separated values become lists")
    args = parser.parse_args()

    api_key = os.environ.get("INGEST_OPENROUTER_API_KEY", "")
    supabase_url = os.environ.get("INGEST_SUPABASE_URL", "")
    supabase_key = os.environ.get("INGEST_SUPABASE_SERVICE_ROLE_KEY", "")
    extraction_model = args.model or os.environ.get("INGEST_MODEL", DEFAULT_EXTRACTION_MODEL)
    heading_model = (
        args.heading_model
        or os.environ.get("INGEST_HEADING_MODEL")
        or DEFAULT_HEADING_MODEL
    )
    preview_limit = None if args.preview_all else max(args.preview_limit, 0)
    dry_run_output = Path(args.extract_output).expanduser() if args.extract_output else None
    concepts_file = Path(args.concepts_file).expanduser() if args.concepts_file else None
    extra_meta = parse_meta_args(args.meta)

    if not api_key:
        print("Error: INGEST_OPENROUTER_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    if not args.teaching_extract and not args.structure_only:
        missing = [k for k, v in [
            ("INGEST_SUPABASE_URL", supabase_url),
            ("INGEST_SUPABASE_SERVICE_ROLE_KEY", supabase_key),
        ] if not v]
        if missing:
            print(f"Error: missing env vars: {', '.join(missing)}", file=sys.stderr)
            sys.exit(1)

    md_path = Path(args.filename).expanduser()
    if not md_path.is_absolute():
        md_path = Path.cwd() / md_path
    if not md_path.suffix:
        md_path = md_path.with_suffix(".md")
    if not md_path.exists():
        print(f"Error: file not found: {md_path}", file=sys.stderr)
        sys.exit(1)

    title = md_path.stem

    mode = (
        "STRUCTURE ONLY" if args.structure_only
        else "SYNTHESIS ONLY" if args.synthesis_only
        else "TEACHING EXTRACT" if args.teaching_extract
        else "LIVE"
    )
    print(f"Mode:             {mode}")
    print(f"File:             {md_path}")
    print(f"Extraction model: {extraction_model}")
    print(f"Heading model:    {heading_model}")
    if dry_run_output:
        dry_run_output.parent.mkdir(parents=True, exist_ok=True)
        dry_run_output.write_text("# Ingest Extract Output\n\n", encoding="utf-8")
        print(f"Extract output:   {dry_run_output}")
    if concepts_file:
        if not concepts_file.exists():
            print(f"Error: concepts file not found: {concepts_file}", file=sys.stderr)
            sys.exit(1)
        print(f"Concepts file:    {concepts_file}")
    if extra_meta:
        print(f"Extra metadata:   {extra_meta}")
    print()

    print(title, flush=True)
    n = process_file(
        md_path=md_path,
        title=title,
        api_key=api_key,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
        extraction_model=extraction_model,
        heading_model=heading_model,
        dry_run=args.teaching_extract,
        structure_only=args.structure_only,
        synthesis_only=args.synthesis_only,
        concepts_file=concepts_file,
        preview_limit=preview_limit,
        preview_full=args.preview_full,
        dry_run_output=dry_run_output if args.teaching_extract else None,
        extra_meta=extra_meta,
        no_opening_cut=args.no_opening_cut,
    )

    if not args.structure_only:
        print(f"\nDone. {n} concepts.")
    else:
        print("\nDone. Structured file saved.")


if __name__ == "__main__":
    main()
