# open-brain-ingest

Extract teaching concepts from training transcripts and capture them into [Open Brain](https://github.com/karatechopping/open-brain) (a personal knowledge base backed by Supabase + vector embeddings).

Reads a transcript markdown file, runs it through a three-pass LLM pipeline, and upserts structured concepts plus themed synthesis summaries into Supabase. Also writes a standalone **Teaching Extract** markdown file alongside the transcript.

---

## How it works

**Pass 1 — Structure**
Detects where substantive teaching begins (skipping opening housekeeping), then asks an LLM to identify topic headings. Inserts headings into the transcript file and saves it.

**Pass 2 — Extract**
Splits the structured transcript by heading. Sends each section to an LLM to extract every distinct concept, framework, technique, story, and example. Each concept is a standalone 150–300 word description in the instructor's own logic and language.

**Pass 3 — Synthesise**
All extracted concepts are sent to an LLM together. It groups them into 8–12 themed summaries (250–350 words each) written as quick-reference notes. Both individual concepts and synthesis themes are embedded and upserted into Supabase.

---

## Setup

### 1. Install uv

```fish
brew install uv
```

### 2. Set credentials

Copy `.env.example` to `.env` and fill in your values, or set as Fish universal variables:

```fish
set -Ux INGEST_OPENROUTER_API_KEY sk-or-...
set -Ux INGEST_SUPABASE_URL https://yourproject.supabase.co
set -Ux INGEST_SUPABASE_SERVICE_ROLE_KEY eyJ...
```

The script uses [OpenRouter](https://openrouter.ai) for both LLM calls and embeddings, and writes to a Supabase `thoughts` table via the `upsert_thought` RPC.

---

## Usage

Run from the folder containing the transcript, or pass an absolute path:

```fish
uv run --with requests ingest.py transcript.md
```

Or install globally with `uv tool install` and call as `ingest`.

---

## Modes

| Mode | What it does |
|------|-------------|
| *(default)* | Full pipeline: structure → extract → embed → insert into Supabase |
| `--teaching-extract` | Structure + extract + write Teaching Extract file, but **skip Supabase insertion**. Note: still rewrites the transcript file with headings. |
| `--structure-only` | Pass 1 only — detect headings and rewrite the transcript file. Stops before extraction. |
| `--synthesis-only` | Pass 3 only — re-generate themed synthesis from concepts already in Supabase. |

---

## All options

```
ingest transcript.md [options]

Modes:
  --teaching-extract    Structure + extract + write Teaching Extract, skip Supabase
  --structure-only      Pass 1 only: detect headings and rewrite transcript file
  --synthesis-only      Pass 3 only: regenerate synthesis (concepts already in DB)

Models:
  --model MODEL         OpenRouter extraction model (default: anthropic/claude-haiku-4.5)
  --heading-model MODEL OpenRouter model for heading detection (default: anthropic/claude-haiku-4.5)

Preview (with --teaching-extract):
  --preview-all         Print every concept preview (default: first 5)
  --preview-limit N     Number of concept previews (default: 5; 0 for none)
  --preview-full        Print full concept text instead of 120-char preview
  --extract-output FILE Write raw extracted concepts to this markdown file

Pipeline control:
  --no-opening-cut      Skip housekeeping detection, process full transcript from line 1
  --concepts-file FILE  Skip extraction (Pass 2), load concepts from this file instead

Metadata:
  --meta KEY=VALUE      Extra metadata to attach (repeatable)
                        Comma-separated values become lists: --meta topics="a,b,c"
```

---

## Common workflows

### Preview before inserting

```fish
ingest transcript.md --teaching-extract --preview-full --preview-all
```

### Save extracted concepts for review

```fish
ingest transcript.md --teaching-extract --extract-output review/concepts.md
```

### Insert reviewed concepts without re-extracting

```fish
ingest transcript.md --concepts-file review/concepts.md
```

### Structure only (add headings, stop)

```fish
ingest transcript.md --structure-only
```

### Refresh synthesis after manual concept edits

```fish
ingest transcript.md --synthesis-only
```

### Use a stronger model for better extraction

```fish
ingest transcript.md --model anthropic/claude-sonnet-4-6
```

### Skip opening cut detection (useful for lecture-style content)

```fish
ingest transcript.md --no-opening-cut
```

### Attach custom metadata

```fish
ingest transcript.md --meta teacher="Jane Smith" --meta topics="sales,negotiation"
```

---

## Speech transcript support

If the transcript is a wall of text (e.g. a YouTube auto-caption export), the script automatically detects this and splits it into ~150-word chunks before processing. Transcripts with timestamps (e.g. `199:24 - text...`) are handled as-is since each line is already short.

---

## Output

- **Transcript file** — rewritten in place with topic headings inserted (Pass 1)
- **Teaching Extract** — `<title> - Teaching Extract.md` written alongside the transcript; contains themed summaries at the top and all individual concepts below
- **Supabase** — individual concept thoughts + synthesis theme thoughts upserted with embeddings

---

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `INGEST_OPENROUTER_API_KEY` | Always | OpenRouter key for LLM calls and embeddings |
| `INGEST_SUPABASE_URL` | Live runs | Your Supabase project URL |
| `INGEST_SUPABASE_SERVICE_ROLE_KEY` | Live runs | Service role key (not anon key) |
| `INGEST_MODEL` | Optional | Default extraction model override |
| `INGEST_HEADING_MODEL` | Optional | Default heading detection model override |
