# TASTE Pack 5 — Exemplar-Driven Taste Engine for AI Agents (Contrastive Pairs, SQLite + Fastembed, CLI + MCP)

> **Pack 5 of the public TASTE cohort:** the "show, don't tell" variant — instead of only injecting *never do X*, this engine injects what lost versus what won, with the reason, and distils its own best examples from hone history.

[![DGFcorporations / taste-5-public](https://img.shields.io/badge/GitHub-DGFcorporations%2Ftaste--5--public-blue?logo=github&logoColor=white)](https://github.com/DGFcorporations/taste-5-public)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-informational?logo=python&logoColor=white)
![version 0.1.0](https://img.shields.io/badge/version-0.1.0-lightgrey)
![contract v1](https://img.shields.io/badge/contract-v1-green)
![pack 5 of 6](https://img.shields.io/badge/TASTE%20cohort-pack%205%2F6-yellowgreen)

**Repository:** [`github.com/DGFcorporations/taste-5-public`](https://github.com/DGFcorporations/taste-5-public) · **Package:** `taste-5` · **Branch:** `main`

---

## **1. What this pack is**

| Field | Value (derived from the shipped code) |
|---|---|
| Pack number | **5** — a permutation of the TASTE research cohort published as engine mechanics only |
| Category | Agent-taste **engine**: learns an owner's preferences from contrastive evidence and compiles them into task packets |
| Thesis under test | *"Do examples beat rules?"* — inject rejected-vs-chosen pairs **with the why** instead of only directives (`VARIANT.md`) |
| Knowledge format | SQLite (WAL) rows + packed f32 embedding BLOBs, plus two extra tables: `hone_events`, `contrast_pairs` |
| Interface (HTTP) | FastAPI app over a Unix socket (granian or uvicorn) — **16 routes** (`taste/api.py`) |
| Interface (operator) | `taste` console script (`taste.cli:main`) — **9 subcommands**: `ingest`, `standards`, `confirm`, `packet`, `feedback`, `pairs`, `distill`, `queue`, `serve` |
| Interface (agent) | **MCP server over stdio** with 4 tools: `taste_packet`, `taste_score`, `taste_feedback`, `taste_recall` |
| Embeddings | **C2 — Qwen3-Embedding-0.6B** via fastembed (ONNX, local), 1024-dim; deterministic hashing fallback with `TASTE_EMBED=hash` |
| Scoring | **D4 hybrid** — deterministic rules first; an LLM judge reranks only candidates within `BORDERLINE_DELTA = 0.15`; judge is opt-in via `TASTE_JUDGE_MODEL` |
| Hone loop | **F4 escalating best-of-N** — N=1, escalate to 3 on a miss; hard `HONE_LIMIT = 15` calls per task |
| Memory | **H3 episode→pattern distillation** — `taste distill` turns winning/failing hone episodes into *provisional* exemplar and anti layers |
| Injection | **I3 contrastive pairs** — packets carry `{rejected, chosen, why}` evidence, exemplar-kind standards, then ordinary why-layers |
| Retrieval bias | exemplar-kind standards get a **×1.3** cosine boost (`taste/core.py`) |
| State machine | `provisional → active → superseded\|retired`; only owner confirmation activates; retired rows are never deleted |
| Dependencies | `fastapi>=0.110`, `pydantic>=2.6`, `fastembed>=0.7`, `mcp>=2.0`, `httpx>=0.27`; extras `serve` (granian) and `dev` (pytest, ruff) |
| Maturity | `0.1.0`, contract `v1` — 20 engine modules, 7 test modules, 0 published docs files |
| Owner corpus | **Never published.** `data/` is gitignored; the database shipped locally is not in the repo |

Axis codes: `A1 · B1 · C2 · D4 · E1 · F4 · G1 · H3 · I3 · J1` (see `VARIANT.md` and the `taste/__init__.py` docstring).

### What is deliberately never in this repo

> **What's never here:** the owner's corpus (standards, decision records, rationale, persona-derived layers). Those live in the private repo and are the system's learned knowledge — publishing them would publish the person.
>
> Each trial cycle: corpus pruned → keepers stay private → mechanics worth sharing land here via the publish decision.

`.gitignore` enforces it: `data/`, `*.db`, `*.db-wal`, `*.db-shm`, `.env`, `.env.*`, `.venv/`, `*.sock`, `_agent-scratch/`, `agents/`.

### Generation-model policy

`taste/driver.py` carries an explicit owner directive: **local generation models are excluded** (Ollama, vLLM, llama.cpp, any on-box LLM) — drivers are flash-tier API models only. Local *embedding* (Qwen3) is the C2 axis and unrelated to generation. `taste/llm.py` reads keys from the process env or read-only from `~/Dev/.env` (`TASTE_ENV_FILE`) for the named providers only, and logs nothing containing a key value.

---

## **2. Component inventory**

All 32 tracked files, with purposes taken from each file's own contents.

| Item | Repo-relative path | Purpose (from the file itself) |
|---|---|---|
| `README.md` | `README.md` | This front page — pack classification, inventory, and usage. |
| `AGENTS.md` | `AGENTS.md` | File-placement law: never write outside the root, never publish private corpus — "mechanics only". |
| `VARIANT.md` | `VARIANT.md` | The 10-axis permutation table and "the question it answers" for pack 5. |
| `pyproject.toml` | `pyproject.toml` | Package `taste-5` `0.1.0`, deps, `serve`/`dev` extras, and the `taste = "taste.cli:main"` script entry. |
| `.gitignore` | `.gitignore` | Keeps corpus, databases, sockets, secrets and virtualenvs out of Git. |
| Package docstring | `taste/__init__.py` | States the full permutation and `__version__ = "0.1.0"`. |
| API surface | `taste/api.py` | The contract surface — "every endpoint maps 1:1 to CONTRACT.md §3 (plus POST /distill, an allowed extension)"; conformance entry point. |
| Operator CLI | `taste/cli.py` | Argparse front for `ingest`/`standards`/`confirm`/`packet`/`feedback`/`pairs`/`distill`/`queue`/`serve`. |
| Restatement protocol | `taste/comprehend.py` | Turns a candidate layer into "what this means next time"; exemplar layers restate as "show this pattern". |
| Standards engine | `taste/core.py` | "Everything that mutates taste state goes through here" — the state machine plus the ×1.3 exemplar retrieval bias. |
| Episode distiller | `taste/distill.py` | H3 pass over `hone_events`: wins ≥ 0.7 → exemplar, fails < 0.4 → anti; deterministic, idempotent, always provisional. |
| Model driver | `taste/driver.py` | The owner's inference spec (`TEMPERATURE = 0.35`, `TOP_P = 0.85`, `MAX_TOKENS = 1024`) and the factory shape `driver(draft, rules) → gen(n)`. |
| Embedder | `taste/embed.py` | C2: Qwen3-Embedding-0.6B via fastembed, `DIM = 1024`, with a hashing fallback for offline CI. |
| Feedback capture | `taste/feedback.py` | "A decision record never exists without rationale" — writes a provisional why-layer **and** a contrast pair per decision. |
| Escalating hone | `taste/hone.py` | F4: N=1 first, escalate to 3 on a miss; writes exactly one `hone_events` row per call; `HONE_LIMIT = 15`. |
| Cold-start ingest | `taste/ingest.py` | Docs → candidate layers + restatements; deterministic extraction; "nothing activates here, ever". |
| Packet compiler | `taste/inject.py` | I3: builds the packet from contrast pairs, exemplar standards, then why-layers — "the packet IS the product". |
| Adaptive interview | `taste/interview.py` | E1: up to 3 gap questions, "never re-ask what the corpus knows". |
| Judge client | `taste/llm.py` | "One small, honest chat-JSON client" for the D4 judge; provider chosen by `TASTE_JUDGE_MODEL`. |
| MCP server | `taste/mcp_server.py` | "The fleet interface" — 4 stdio tools mapping 1:1 to HTTP routes, including contrast-pair capture on feedback. |
| Intent mirror | `taste/mirror.py` | Echoes intent before execution: attended = gate required, unattended = infer, mark `inferred=true`, queue for review. |
| Wire models | `taste/models.py` | Contract v1 shapes plus this variant's extensions: `ContrastPair`, `HoneEvent`, `DistillResult`, exemplar `kind`. |
| Rules + judge scorer | `taste/score.py` | D4: rules gate → judge on borderline, "shown the packet's own contrast pairs as evidence"; `BORDERLINE_DELTA = 0.15`. |
| Segmentation | `taste/segments.py` | J1 fixed `SEGMENT_MAP` per task type (`write_thread`, `write_doc`, `security_review`, `daily_digest`, `decision_brief`, `default`). |
| Storage | `taste/store.py` | G1: SQLite WAL, embeddings as packed f32 BLOBs, `hone_events` + `contrast_pairs`; default `data/taste5.db`, `TASTE5_DB` override. |
| Test package marker | `tests/__init__.py` | Empty file making `tests/` importable. |
| Test fixtures | `tests/conftest.py` | Fresh throwaway db per test with `TASTE_EMBED=hash` and no judge — "deterministic, offline-fast". |
| Conformance delegation | `tests/test_conformance.py` | Delegates to the external bench suite; exists so `pytest tests/` "stays green standalone". |
| Engine smoke | `tests/test_engine.py` | "The loop end to end, in-process, offline" on the hashing embedder. |
| Hone budget | `tests/test_hone_budget.py` | "Contract bound: hone stops after 15 calls for one task" → 429 `e429`. |
| Import approval | `tests/test_import_approval.py` | "Imported active declarations do not apply until local confirmation." |
| Variant checks | `tests/test_variant.py` | The blueprint's own acceptance criteria — one hone event per call, escalating N, pairs in packets iff present, distiller stays provisional, judge only on borderline. |

---

## **3. How to use it**

<details>
<summary><strong>a) Clone the whole pack</strong></summary>

```bash
git clone https://github.com/DGFcorporations/taste-5-public.git
cd taste-5-public
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

</details>

<details>
<summary><strong>b) Clone with the GitHub CLI</strong></summary>

```bash
gh repo clone DGFcorporations/taste-5-public
```

</details>

<details>
<summary><strong>c) Download a ZIP (no Git needed)</strong></summary>

1. Open [`github.com/DGFcorporations/taste-5-public`](https://github.com/DGFcorporations/taste-5-public).
2. Press the green **Code** button.
3. Choose **Download ZIP**, then unzip.

</details>

<details>
<summary><strong>d) Sparse-checkout only the engine modules</strong></summary>

Pull just `taste/` (20 files) without the tests:

```bash
git clone --filter=blob:none --no-checkout https://github.com/DGFcorporations/taste-5-public.git
cd taste-5-public
git sparse-checkout init --cone
git sparse-checkout set taste
git checkout main
```

Add the test lane with `git sparse-checkout add tests`. Both `taste` and `tests` are real top-level directories.

</details>

<details>
<summary><strong>e) Grab a single file raw</strong></summary>

```bash
curl -o distill.py \
  https://raw.githubusercontent.com/DGFcorporations/taste-5-public/main/taste/distill.py

curl -o VARIANT.md \
  https://raw.githubusercontent.com/DGFcorporations/taste-5-public/main/VARIANT.md
```

URL shape: `https://raw.githubusercontent.com/DGFcorporations/taste-5-public/main/<repo-relative-path>`.

</details>

<details>
<summary><strong>f) Drive the engine from the CLI</strong></summary>

```bash
taste ingest persona.md            # docs → provisional candidate layers
taste standards                    # list the corpus with state and polarity
taste confirm <std_id>             # the ONLY way a layer becomes active
taste packet --type=write_doc      # compile the packet for a task
taste feedback --pick=A --why="…"  # log a decision (+ its contrast pair)
taste pairs                        # inspect rejected-vs-chosen evidence
taste distill                      # H3: hone episodes → provisional layers
taste queue                        # pending inferred items
```

```bash
taste serve --sock ./taste5.sock
#  granian --interface asgi --uds ./taste5.sock taste.api:app
#  # or: uvicorn --uds ./taste5.sock taste.api:app
```

`taste serve` **prints** the bind command rather than running it — copy the line for whichever ASGI host you installed (`pip install -e ".[serve]"` brings in granian).

</details>

<details>
<summary><strong>g) Run the HTTP routes directly</strong></summary>

Routes shipped by `taste/api.py`: `/meta`, `/check`, `/standards`, `/standards/import`, `/standards/{sid}/confirm`, `/standards/{sid}/supersede`, `/packet`, `/score`, `/hone`, `/ingest`, `/interview`, `/mirror`, `/feedback`, `/review-queue`, `/review-queue/{iid}/resolve`, `/distill`.

Store location: `TASTE5_DB`, default `./data/taste5.db` (created locally; `data/` is gitignored and absent from GitHub).

</details>

<details>
<summary><strong>h) Register it as an MCP server in an agent config</strong></summary>

```bash
python -m taste.mcp_server         # env TASTE5_DB selects the store
```

Destination is a generic placeholder for whichever agent config directory your tool uses, not a product-specific path:

```text
<your-agent-config-dir>/mcp-servers.json
```

```json
{
  "mcpServers": {
    "taste-5": {
      "command": "python",
      "args": ["-m", "taste.mcp_server"],
      "env": { "TASTE5_DB": "<path-to-your-private-db>" }
    }
  }
}
```

Tools: `taste_packet` ("the bundle that travels with the work order"), `taste_score`, `taste_feedback` ("rationale REQUIRED. Pass rejected and chosen text to capture a contrast pair."), `taste_recall`. Importing the module does not open the database.

</details>

<details>
<summary><strong>i) Run the test lane (offline by default)</strong></summary>

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
```

`tests/conftest.py` forces the hashing embedder and clears `TASTE_JUDGE_MODEL`, so the suite is deterministic, offline and spends no tokens. The authoritative contract run lives in the external bench tree — `tests/test_conformance.py` documents the `TASTE_APP=taste.api:create_app` invocation.

</details>

---

## **4. Video walkthrough**

> **Placeholder — no recording is published yet.** Replace the URL below before sharing this page.

**Video:** https://youtu.be/REPLACE_WITH_VIDEO_ID

**What to film (8–10 min):** one full teaching loop — `taste ingest` a short persona file, `taste confirm` one layer, then submit `taste feedback` with both a rejected and a chosen text; follow with `taste pairs` to show the captured `{rejected, chosen, why}` row and `taste packet --type=write_doc` to show that pair arriving inside the compiled packet; finish with `taste distill` printing its episode→provisional-layer counts.

---

## **5. FAQ**

<details>
<summary><strong>Why contrastive pairs instead of plain rules?</strong></summary>

That is the axis pack 5 exists to test. `VARIANT.md` frames it as the owner's hypothesis that "show, don't tell" might beat "rule, don't violate". In practice `taste/feedback.py` writes a pair whenever the rejected and chosen sides resolve to real text, `taste/inject.py` puts those pairs **first** in the packet as "the teaching signal", and `taste/core.py` boosts exemplar-kind standards by ×1.3 at retrieval time. If directives outperform exemplars, the divergence is measured and the variant dies — that's the cohort's method.
</details>

<details>
<summary><strong>Can it run with no API key and no model download?</strong></summary>

Yes, degraded but honest. `taste/embed.py` falls back to a deterministic hashing embedder when Qwen3 cannot load (offline CI, cold box) — same interface, "retrieval just degrades to lexical-ish similarity", and `TASTE_EMBED=hash` forces it. The D4 judge is opt-in: with `TASTE_JUDGE_MODEL` unset or failing, "rules stand, logged" (`taste/score.py`). The whole test suite runs on those two fallbacks.
</details>

<details>
<summary><strong>Will anything the engine infers ever apply itself?</strong></summary>

No — activation is owner-gated by design. `taste/ingest.py` says "nothing activates here, ever", `taste/distill.py` says "everything lands provisional", `taste/core.py` states "agents propose; only owner confirmation activates", and unattended inferences go to `taste/mirror.py`'s review queue instead of the packet. The state machine also refuses deletion: retired means "stopped applying", the record stays forever.
</details>

---

## **6. Collection and provenance**

The TASTE cohort publishes one repo per variant, mechanics only, under the same org:

| Pack | Thesis under test | Public repo |
|---|---|---|
| 1–3 | earlier permutations and the cohort control | `taste-1-public`, `taste-2-public`, `taste-3-public` |
| 4 | zero embeddings — flat files, full-corpus injection | `taste-4-public` |
| **5** | **exemplar-driven injection + episode→pattern memory** | **`taste-5-public` (this repo)** |
| 6 | self-editing bounded working set, per-turn injection | `taste-6-public` |

---

<div align="left">

**Org:** [github.com/DGFcorporations](https://github.com/DGFcorporations) · **Repo:** [DGFcorporations/taste-5-public](https://github.com/DGFcorporations/taste-5-public)

**License:** none published — this repository contains no `LICENSE` file, so no terms are granted here; all rights reserved by the owner.

</div>
