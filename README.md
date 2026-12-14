# BES Tag Placer

Automated annotation placement prototype for engineering drawings (BES AI Challenge).  
Reads any `*_snapshot.zip` (`snapshot.json` + `settings/challenge.json`) and generates a validated `result.json` with **0 hard geometric defects**.

## Approach

- **Geometric Core (`src/bes_placer/`):** Uses C-level `Shapely 2.x STRtree` over drawing paths, filled polygons with holes (`Polygon(shell, holes)`), and existing tags, paired with a vectorized static free-slot bank. Parallel runs are grouped locally (splitting across barriers) into crossing-free **Inline / Staircase** columns with horizontal landings and anchor-segment sliding; remaining elements use constrained-first placement plus rescue & bump-and-relocate.
- **Optional AI Strategist (`ai_strategist.py`):** Runs by default when `LLM_API_KEY` is set (OpenAI-compatible client, tested with **Qwen `qwen/qwen3.8-27b`** on Groq; also works locally via Ollama). Only the top-K worst clusters are sent as **anonymized** local summaries (shifted to `(0, 0)`, opaque aliases `T1..Tk`, quadrant free-slot counts — no real IDs or sheet geometry). The LLM selects a high-level layout strategy rather than raw coordinates, and every change passes through a **Validator Gate** with automatic rollback/fallback on API errors, invalid JSON, or missing keys.
- **Independent Validator (`validator.py`):** Checks all 15 hard constraints (sheet/viewport bounds, anchor & side-midpoint attachment, zero overlaps/crossings/collinear leaders) plus readability metrics.

## Quick Start

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -q
```

Run (uses LLM if `LLM_API_KEY` is set in `.env`, otherwise automatically falls back to pure Python):
```bash
cp .env.example .env   # optional: configure LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (never commit .env)
uv run bes-placer path/to/03_snapshot.zip -o outputs/03_result.json --report outputs/03_report.json
```

Force local-only execution (never calls external APIs):
```bash
uv run bes-placer path/to/02_snapshot.zip --mode deterministic -o outputs/02_result.json
```

## Submitted Results (0 Hard Defects Across All Runs)

Generated from unmodified input archives and settings:

- **`03_snapshot.zip` (required):** `outputs/03_hybrid_result.json` — **256/259 (98.84%)**, 0 hard defects, mean/p95/max leader `11.5 / 29.1 / 54.0 mm`, `15.8s` *(local-only version: `outputs/03_result.json`, `9.7s`, mean `16.2 mm`)*.
- **`02_snapshot.zip` (required):** `outputs/02_result.json` — **481/546 (88.10%)**, 0 hard defects, mean/p95/max leader `19.3 / 61.7 / 120.4 mm`, `76.7s`.
- **`01_snapshot.zip` (optional):** `outputs/01_result.json` — **497/497 (100.0%)**, 0 hard defects, mean leader `8.5 mm`, `13.7s`.
- **`05_snapshot.zip` (optional):** `outputs/05_result.json` — **271/276 (98.19%)**, 0 hard defects, mean leader `12.9 mm`, `8.7s`.

## AI Metrics, Limitations & Production Notes

- **Live LLM Run (`qwen/qwen3.8-27b` via Groq):** On `03_snapshot.zip`, 8/8 decisions passed the Validator Gate (`0` failures), reducing mean leader length by 29% and max leader length by 65% (`6,764` tokens, `~$0.0033`, `6.9s`). On `02_snapshot.zip`, the gate rejected and rolled back 5 proposals that would have reduced coverage.
- **Omitted Targets (`3` on `03`, `65` on `02`):** Concentrated in dense conduit rooms where 0–2 bend leaders are enclosed by neighboring placed tags. Future improvement: fine-grid (`≤1 mm`) multi-bend A\* / visibility-graph leader routing and global re-packing.
- **Production Trade-Offs:** Run the geometric solver as a stateless worker, host the AI strategist privately inside the VPC (e.g., vLLM / Bedrock) to keep drawings strictly private, and send any remaining unplaced elements to a human review queue.
