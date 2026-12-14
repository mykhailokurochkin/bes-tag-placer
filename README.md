# BES Tag Placer

Automated annotation placement prototype for engineering drawings (BES AI Challenge).  
Takes a `*_snapshot.zip` (`snapshot.json` + `settings/challenge.json`) and outputs a validated `result.json` with **0 hard geometric defects**.

## Approach

A **hybrid architecture** pairing an exact geometric engine with an optional LLM strategist:

1. **Geometric Core (`deterministic`, default — 100% local):**
   - **Spatial Index (`spatial.py`):** C-level `Shapely 2.x STRtree` over paths, filled polygons with holes (`Polygon(shell, holes)`), and existing tags, plus a vectorized static free-slot bank for fast pocket lookup.
   - **Parallel Bundle Grouping (`grouping.py`):** Detects nearby parallel runs (splitting across solid barriers and capping group size to avoid transitive chaining) and places crossing-free **Inline / Staircase** columns with horizontal landings and anchor-segment sliding.
   - **Single Placement & Rescue (`solver.py`):** Places remaining elements constrained-first along `anchorRegion.segments`, followed by wide-radius free-slot rescue and 1-tag bump-and-relocate.
2. **AI Strategist (`hybrid`, optional — OpenAI-compatible / Qwen):**
   - Selects only the top-K worst exception clusters (high geometry crossings, long leaders, or omitted targets) and sends a **strictly anonymized** local summary (shifted to `(0, 0)`, opaque aliases `T1..Tk`, quadrant free-slot counts — zero real IDs or sheet geometry).
   - The LLM chooses a high-level action (`staircase_*`, `inline_*`, `split_two_sides`, `independent_reflow`, or `keep`) instead of raw coordinates.
   - **Validator Gate & Fallback (`ai_strategist.py`):** Every suggestion is executed geometrically and accepted **only** if it keeps 0 hard defects and strictly improves coverage or cost; otherwise it rolls back automatically. Missing keys, API errors, or malformed JSON safely fall back to the deterministic layout.
3. **Independent Validator (`validator.py`):** Verifies all 15 hard constraints (viewport/sheet bounds for bodies & leaders, anchor & midpoint validity, zero overlaps/crossings/collinear leaders) plus readability metrics.

## Quick Start

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -q
```

**Deterministic mode (100% local, no API key needed):**
```bash
uv run bes-placer path/to/03_snapshot.zip -o outputs/03_result.json --report outputs/03_report.json
uv run bes-placer path/to/02_snapshot.zip -o outputs/02_result.json --report outputs/02_report.json
```

**Hybrid AI mode (Qwen via Groq / DashScope / OpenRouter / Ollama):**
```bash
cp .env.example .env   # set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (never commit .env)
uv run bes-placer path/to/03_snapshot.zip --mode hybrid -o outputs/03_hybrid_result.json --report outputs/03_hybrid_report.json
```

## Results & Output Mapping

All runs used unmodified input archives and settings, and passed all 15 hard geometric checks (**0 hard defects**):

| Input Snapshot | Scope | Mode | Placed / Eligible | Coverage | Hard Defects | Mean / p95 / Max Leader (mm) | Runtime | Output File |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `03_snapshot.zip` | **Required** | `deterministic` | 256 / 259 | 98.84% | **0** | 16.2 / 47.1 / 155.6 | 9.7s | `outputs/03_result.json` |
| `03_snapshot.zip` | **Required** | **`hybrid` (Qwen 3.8 27B)** | **256 / 259** | **98.84%** | **0** | **11.5 / 29.1 / 54.0** | **15.8s** | **`outputs/03_hybrid_result.json`** |
| `02_snapshot.zip` | **Required** | **`deterministic`** | **481 / 546** | **88.10%** | **0** | **19.3 / 61.7 / 120.4** | **76.7s** | **`outputs/02_result.json`** |
| `01_snapshot.zip` | Optional | `deterministic` | **497 / 497** | **100.00%** | **0** | 8.5 / 26.3 / 42.8 | 13.7s | `outputs/01_result.json` |
| `05_snapshot.zip` | Optional | `deterministic` | **271 / 276** | **98.19%** | **0** | 12.9 / 33.6 / 161.0 | 8.7s | `outputs/05_result.json` |

## AI Usage, Privacy & Cost

- **Provider / Model:** OpenAI-compatible SDK tested live with **Qwen (`qwen/qwen3.8-27b`)** on Groq (`https://api.groq.com/openai/v1`). Works identically with local Ollama (`qwen2.5:14b`) for zero external traffic.
- **Measured Hybrid Impact (`03_snapshot.zip`):** 8/8 exception-cluster decisions passed the Validator Gate (`0` failures), cutting mean leader length by **29%** (`16.2 → 11.5 mm`), p95 by **38%** (`47.1 → 29.1 mm`), and max leader length by **65%** (`155.6 → 54.0 mm`), using **6,764 tokens (~\$0.0033, 6.9s)**. On `02_snapshot.zip`, the Validator Gate caught and rolled back 5 proposals that would have reduced coverage.
- **Data Sent Externally:** Zero in `deterministic` mode. In `hybrid` mode, only anonymized local cluster summaries (origin-shifted to `(0, 0)`, no `snapshotId`, `element.id`, `categoryId`, or full-sheet geometry).
- **Resilience:** Strict Pydantic parsing (with `<think>` stripping and side-alias normalization), per-cluster error isolation, and automatic rollback/fallback.

## Limitations & Production Trade-Offs

- **Omitted Targets (`3` on `03`, `65` on `02`):** Located in ultra-dense conduit rooms where 0–2 bend leaders are boxed in by surrounding placed tags. Next step: fine-grid (`≤1 mm`) visibility-graph / A\* multi-bend leader routing and global local-search re-packing.
- **Soft Geometry Crossings:** Leader crossings over unrelated model geometry are penalized rather than hard-blocked to preserve coverage in dense conduit banks.
- **Production Scaling:** Run the deterministic spatial core as a stateless worker (sub-second per sheet in Rust/C++/GEOS), host the AI strategist privately inside the VPC (e.g., self-hosted Qwen/VLM via vLLM or Bedrock) for strict drawing confidentiality, and route any remaining unplaced elements to a human review queue.

## Layout

```text
src/bes_placer/
├── models.py          # Input/output Pydantic contracts
├── loader.py          # Archive reader & Shapely geometry (with fill holes)
├── validator.py       # Independent 15-check hard validator & soft scorer
├── spatial.py         # C-level STRtree & vectorized free-slot bank
├── grouping.py        # Parallel bundle detector & crossing-free Inline/Staircase
├── solver.py          # Multi-stage deterministic solver & rescue pass
├── ai_strategist.py   # Anonymized Qwen strategist, Validator Gate & fallback
└── cli.py             # CLI entry point (bes-placer)
tests/                 # Contract, geometry, anonymization & fallback tests
outputs/               # Generated result.json files & validation reports
```
