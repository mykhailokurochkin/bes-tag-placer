# BES Tag Placer — Hybrid Geometric + AI Annotation Placement Engine

An automated annotation placement prototype for engineering drawings (BES AI Challenge).  
Given a `*_snapshot.zip` (`snapshot.json` + `settings/challenge.json`), it produces a schema-compliant `result.json` with **0 hard geometric defects** verified by an independent validator.

---

## Architecture Overview

```text
snapshot.zip
   │
   ▼
[1. Loader & Contract Models]    Pydantic v2 contract validation, fills with holes (Polygon(shell, holes))
   │
   ▼
[2. Multi-Stage Geometric Core]  Shapely 2.x C-level STRtree + vectorized static free-slot bank
   ├─ Stage 1: Parallel Bundle Detection & Crossing-Free Inline / Staircase Columns (P03, P07, P09, P12, P14, P15, P24, P27, P28)
   ├─ Stage 2: Constrained-First Single-Element Placement with Anchor-Segment Optimization (P09, P10, P26)
   └─ Stage 3: Wide-Radius Free-Slot Rescue + Bump-and-Relocate Pass
   │
   ▼  (optional: --mode hybrid)
[3. AI Strategist Layer (Qwen)]  OpenAI-compatible LLM/VLM strategist on anonymized Exception Clusters
   ├─ Data Minimization: local relative (0,0) coords, opaque aliases (T1..Tk), quadrant slot counts only
   ├─ Structured JSON Tool Choice: staircase_* / inline_* / split_two_sides / independent_reflow / keep
   └─ Strict Validator Gate & Rollback: accept ONLY if 0 hard defects AND coverage/cost improves; safe fallback on API error
   │
   ▼
[4. Independent Validator]       Checks all 15 hard constraints + readability metrics
   │
   ▼
result.json + metrics report
```

### Why Hybrid (Geometric Engine + AI Strategist) instead of Pure LLM?
1. **Precision & Scale:** Real MEP sheets contain 250–5,700+ targets and 6,000–72,000+ polygons. Direct coordinate generation by an LLM hallucinates overlaps and cannot guarantee millimeter-exact collision avoidance.
2. **Confidentiality & Cost:** The default `--mode deterministic` runs **100% locally** with zero external data transfer. In `--mode hybrid`, only anonymized local summaries of the top-K high-severity clusters (shifted to `(0, 0)`, with all real IDs/category names stripped) are sent to an OpenAI-compatible provider (e.g., **Qwen** via DashScope, OpenRouter, or local Ollama).
3. **Reliability:** Every AI decision is executed through geometric tools and gated by the validator — invalid JSON, API timeouts, or suboptimal LLM choices automatically roll back to the verified deterministic layout.

---

## Quick Start & Reproducible Run Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Install
```bash
uv sync --extra dev
```

### Run (Deterministic — 100% local, no API key required)
```bash
uv run bes-placer ../bes-ai-challenge-c/data/snapshots/03_snapshot.zip \
  --mode deterministic \
  -o outputs/03_result.json \
  --report outputs/03_report.json

uv run bes-placer ../bes-ai-challenge-c/data/snapshots/02_snapshot.zip \
  --mode deterministic \
  -o outputs/02_result.json \
  --report outputs/02_report.json
```

### Run (Hybrid AI Mode with Qwen / OpenAI-compatible provider)
1. Copy `.env.example` to `.env` and configure your provider (never commit `.env`):
   ```env
   # Example: Qwen via Alibaba DashScope (International)
   LLM_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
   LLM_MODEL=qwen-plus
   LLM_API_KEY=your-api-key-here

   # Or 100% local via Ollama:
   # LLM_BASE_URL=http://localhost:11434/v1
   # LLM_MODEL=qwen2.5:14b
   # LLM_API_KEY=ollama
   ```
2. Run with `--mode hybrid`:
   ```bash
   uv run bes-placer ../bes-ai-challenge-c/data/snapshots/02_snapshot.zip \
     --mode hybrid \
     --max-ai-clusters 8 \
     -o outputs/02_hybrid_result.json \
     --report outputs/02_hybrid_report.json
   ```
   If `LLM_API_KEY` is unset or the API fails/returns invalid JSON, the CLI logs `fallback_reason` and cleanly outputs the verified deterministic result.

### Run Automated Tests
```bash
uv run pytest -q
```

---

## Benchmark Results (Verified by Independent Validator)

All submitted results were generated with unmodified original snapshot archives and challenge settings, and verified to have **0 hard geometric defects** across all 15 checks (sheet/viewport bounds for body & leader, anchor validity, side-midpoint attachment, body-vs-model/fills-with-holes, body-vs-body, body-vs-existing, leader-vs-own/other-body, leader-vs-leader crossings/collinear overlaps, leader-vs-existing).

| Input Snapshot | Scope | Mode | Placed / Eligible | Coverage | Hard Defects | Bundles Placed (Grouped Els) | Mean / p95 Leader (mm) | Horiz. Landing | Runtime | Output Mapping |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `03_snapshot.zip` | **Required** | `baseline` (v1) | 259 / 259 | 100.00% | **0** | 0 (0) | 11.06 / 30.15 | 77.83% | 106.7s | `outputs/03_baseline_result.json` |
| `03_snapshot.zip` | **Required** | `deterministic` (v2) | 256 / 259 | 98.84% | **0** | 41 (153) | 16.24 / 47.07 | 91.10% | **9.7s** | `outputs/03_result.json` |
| `03_snapshot.zip` | **Required** | **`hybrid` (Qwen 3.8 27B)** | **256 / 259** | **98.84%** | **0** | **41 (153)** | **13.30 / 31.65** | **86.81%** | **15.0s** | **`outputs/03_hybrid_result.json`** |
| `02_snapshot.zip` | **Required** | `baseline` (v1) | 467 / 546 | 85.53% | **0** | 0 (0) | 15.98 / 60.00 | 70.49% | 93.8s | `outputs/02_baseline_result.json` |
| `02_snapshot.zip` | **Required** | **`deterministic` (v2)** | **481 / 546** | **88.10%** | **0** | **45 (156)** | **19.29 / 61.72** | **83.41%** | **76.7s** | **`outputs/02_result.json`** |
| `02_snapshot.zip` | **Required** | `hybrid` (Qwen 3.8 27B) | 481 / 546 | 88.10% | **0** | 45 (156) | 19.29 / 61.72 | 83.41% | 85.1s | `outputs/02_hybrid_result.json` |
| `01_snapshot.zip` | Optional | `deterministic` (v2) | **497 / 497** | **100.00%** | **0** | 25 (66) | **8.50 / 26.29** | 81.24% | **13.7s** | `outputs/01_result.json` |
| `05_snapshot.zip` | Optional | `deterministic` (v2) | **271 / 276** | **98.19%** | **0** | 32 (88) | **12.86 / 33.59** | 84.44% | **8.7s** | `outputs/05_result.json` |

### Key Takeaways from Benchmarks
- **11x speedup on `03_snapshot.zip`** (106.7s → 9.7s) via C-level Shapely 2.x `STRtree(..., predicate="intersects")` and vectorized free-slot bank scanning.
- **Measured Hybrid AI lift on `03_snapshot.zip` (`qwen/qwen3.8-27b` via Groq):**
  - 5 of 8 LLM strategy decisions passed the Validator Gate, cutting **mean leader length by 18%** (`16.24 → 13.30 mm`), **p95 leader length by 33%** (`47.07 → 31.65 mm`), and soft geometry crossings (`172 → 164`) at **0 hard defects**, using **4,481 tokens (~\$0.0021, 5.27s)**.
- **Validator Gate safety verified live on `02_snapshot.zip`:**
  - When the LLM proposed `independent_reflow` on 5 ultra-dense bundles that would have dropped coverage from `6/6` to `3–5/6`, the Validator Gate automatically rejected and rolled back every regression (`4,469 tokens`, `~\$0.0021`, `7.94s`), preserving **88.10% coverage** and **0 hard defects**.
- **Zero-tuning generalization:** On unseen optional drawings `01_snapshot.zip` (**100.0% coverage**, 497/497) and `05_snapshot.zip` (**98.19% coverage**, 271/276), the solver achieved **0 hard defects** in 8.7–13.7 seconds.

---

## AI Usage, Data Handling & Failure Resilience

- **Provider / Model:** OpenAI-compatible client configured for **Qwen** (`qwen-plus` via DashScope, `qwen/qwen-2.5-72b-instruct` via OpenRouter, or local `qwen2.5:14b` via Ollama).
- **What data is sent externally (only in `--mode hybrid`):**
  - Strictly anonymized local cluster summaries: relative segment coordinates shifted to `(0, 0)`, opaque aliases (`T1..Tk`), tag dimensions, current cluster metrics, and quadrant free-space slot counts.
  - **Never sent:** `snapshotId`, real `element.id`, `categoryId`, `viewportId`, sheet coordinates, or full drawing geometry.
  - In `--mode deterministic` (used to generate the submitted `outputs/*_result.json` files), **zero data is sent externally**.
- **Error & Invalid Response Handling:**
  - Strict Pydantic `StrategistDecision` parsing + markdown fence stripping.
  - API timeouts, HTTP errors, missing keys, or malformed JSON are caught per-cluster; the solver rolls back and continues deterministically without failing the run.
- **Token Usage & Cost Tracking:**
  - Each hybrid run logs `calls_made`, `calls_accepted`, `calls_rejected_by_gate`, `calls_failed`, `prompt_tokens`, `completion_tokens`, `total_tokens`, and `estimated_cost_usd` in the JSON report (~225–400 tokens per exception cluster; ~\$0.001–\$0.003 per sheet for 8 clusters on `qwen-plus`, \$0.00 on local Ollama).

---

## Limitations, Missing Targets & Future Improvements

1. **Omitted Targets in Ultra-Dense Junctions (`3` on `03`, `65` on `02`):**
   - Diagnostic inspection on `02_snapshot.zip` showed all omitted targets lie in one dense electrical zone (`X=59..254, Y=545..796`) where straight, 1-bend (`po`), and 2-bend (`opo`) leaders become enclosed by previously placed tags and leaders.
   - **Next improvement:** Add an **A\* / visibility-graph multi-bend orthogonal router** (using up to 6–10 bends out of the 32-point limit) to snake leaders cleanly through narrow corridors between placed tags, plus **simulated annealing / ILP global re-packing** for dense rooms.
2. **Leader-vs-Unrelated-Geometry Soft Crossings:**
   - Currently `leaders_touching_other_geometry` is penalized in the cost function (`18.0 * model_hits`) rather than hard-blocked, to preserve coverage in dense conduit banks. Adding corridor-aware routing and multi-tier staircase offsets would further reduce these soft crossings.
3. **Production Trade-Offs:**
   - For production Revit/BIM deployment at scale (thousands of sheets), run the deterministic C++/Rust/GEOS spatial core as a stateless worker (sub-second per sheet), route only flagged exception zones to a **self-hosted VLM/LLM** (e.g., private Qwen-VL on Bedrock/vLLM) so confidential blueprints never leave the VPC, and surface any remaining unplaced elements in a human-in-the-loop review queue.

---

## Project Layout

```text
bes-tag-placer/
├── pyproject.toml              # uv / Python 3.12 project & dependencies
├── .env.example                # Qwen / OpenAI-compatible LLM config template
├── README.md                   # Architecture, instructions, benchmarks & trade-offs
├── src/bes_placer/
│   ├── models.py               # Pydantic input/output contracts
│   ├── loader.py               # ZIP/dir loader & Shapely geometry (with fill holes)
│   ├── validator.py            # Independent 15-check hard validator + soft scorer
│   ├── spatial.py              # C-level STRtree + vectorized static free-slot bank
│   ├── grouping.py             # Parallel bundle detector & crossing-free Inline/Staircase
│   ├── solver.py               # Baseline v1 & multi-stage Deterministic v2 solver
│   ├── ai_strategist.py        # Anonymized Qwen strategist + Validator Gate + fallback
│   └── cli.py                  # CLI entry point (bes-placer)
├── tests/
│   ├── test_validator.py       # Contract, holes, bounds & real-snapshot tests
│   └── test_ai_strategist.py   # Anonymization, fallback, invalid JSON & gate tests
└── outputs/                    # Generated result.json & benchmark reports
```
