# ✦ BlogForge AI — Multi-Agent Content Generation System

> An end-to-end AI pipeline that researches, plans, writes, and illustrates technical blog posts — fully automated using LangGraph, Groq, web search (Tavily or DuckDuckGo), open-source image APIs, and a Streamlit UI.

**Live demo:** [https://multi-agent-ai-content-generation-system.onrender.com/](https://multi-agent-ai-content-generation-system.onrender.com/)

---

## Overview

BlogForge AI takes a single topic as input and produces a fully-formatted, research-backed Markdown blog post — complete with optional AI-generated cover and architecture-style illustrations — in about 1–2 minutes.

The system is built on a **multi-agent LangGraph pipeline** where specialised agents handle routing, web research, content planning, parallel section writing, groundedness critique, and image generation — each with clearly scoped responsibilities.

**Sample output** lives in [`generated_blogs/`](generated_blogs/) (Markdown + `images/`). That folder is meant to be committed to GitHub as a portfolio. Runtime secrets (`.env`) and per-machine history (`memory_store.json`) stay local via `.gitignore`.

---

## Highlights (portfolio / resume)

| What you can point to | Detail |
|---|---|
| **Multi-agent orchestration** | LangGraph `StateGraph` + `Send()` parallel section workers |
| **Human-in-the-loop** | Plan approval gate in Streamlit before any writer runs |
| **Quality loop** | Critic agent scores groundedness vs evidence; one automatic rewrite below threshold |
| **Memory** | JSON long-term store recalls related past blogs when planning new topics |
| **Illustrations** | Hugging Face FLUX / SDXL + Pollinations fallback; architecture-oriented prompts for ML/system topics |
| **Full-stack delivery** | Streamlit UI, Markdown + ZIP export, posts saved under `generated_blogs/` |
| **Testability** | `tests/test_offline_pipeline.py` mocks all external APIs — CI-friendly, zero cost |
| **Deployment** | `render.yaml` + `.streamlit/config.toml` for Render / headless hosting |

**Suggested one-liner for a resume:** *Built BlogForge AI — a LangGraph multi-agent pipeline (research → plan → parallel writers → critic self-correction → images) with HITL approval, groundedness scoring, and a Streamlit app deployed on Render.*

### Example posts in this repo

| Topic | File |
|---|---|
| RAG explainer | [`generated_blogs/Retrieval-Augmented Generation (RAG)_ A Hybrid Explainer for Modern AI Systems.md`](generated_blogs/Retrieval-Augmented%20Generation%20(RAG)_%20A%20Hybrid%20Explainer%20for%20Modern%20AI%20Systems.md) |
| Encoder-only transformers | [`generated_blogs/Understanding Encoder‑Only Architectures in Transformers.md`](generated_blogs/Understanding%20Encoder%E2%80%91Only%20Architectures%20in%20Transformers.md) |
| Self-attention | [`generated_blogs/Demystifying Self-Attention in Transformer Models.md`](generated_blogs/Demystifying%20Self-Attention%20in%20Transformer%20Models.md) |

---

## Deploy on Render

Public instance: [multi-agent-ai-content-generation-system.onrender.com](https://multi-agent-ai-content-generation-system.onrender.com/)

1. Push this repo to GitHub and connect it in [Render](https://render.com).
2. Use **Blueprint** (`render.yaml`) or create a **Web Service** manually:
   - **Build:** `pip install -r requirements.txt`
   - **Start:** `streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true`
3. Set environment variables: **`GROQ_API_KEY`** (required), `TAVILY_API_KEY` (optional), **`HF_TOKEN`** (recommended for images).
4. Optional: `CRITIC_REVISION_THRESHOLD` (default `70`) to tune when the critic triggers a rewrite.

The UI sidebar collapse bug on deploy is mitigated via minimal toolbar mode and CSS that keeps the sidebar expand control visible (see `.streamlit/config.toml` and `streamlit_app.py`).

---

## Architecture

```mermaid
flowchart TD
    A([🗂️ Topic Input]) --> B

    subgraph MAIN["🔁 LangGraph Main Graph"]
        B["🔀 Router Agent\nclosed_book / hybrid / open_book"]

        B -->|needs_research = false| D
        B -->|needs_research = true| C

        subgraph RESEARCH["🌐 Research Phase"]
            C["🔎 Research Agent\nTavily or DuckDuckGo\nLLM deduplication"]
        end

        C -->|EvidencePack| D

        D["🧠 Orchestrator Agent\nStructured Plan\n4–6 sections"]

        D -->|"Send() fan-out"| E

        subgraph WORKERS["⚡ Parallel Workers"]
            E1["✍️ Worker 1"]
            E2["✍️ Worker 2"]
            E3["✍️ Worker N"]
        end

        E --> E1 & E2 & E3

        E1 & E2 & E3 -->|sections| F

        subgraph REDUCER["📦 Reducer Subgraph"]
            F["🔗 Merge Content"]
            F --> CRI["🪞 Critic Agent\nGroundedness score\nOptional rewrite"]
            CRI --> G["🖼️ Decide Images\n≤2 placements\narchitecture mode for ML topics"]
            G --> H["🎨 Generate & Place\nHF FLUX / Pollinations\nPillow hero overlay"]
        end
    end

    H --> I([📄 generated_blogs/\n*.md + images/])
    I --> J["🖥️ Streamlit UI"]
```

### Agent roles

| Agent | Responsibility |
|---|---|
| **Router** | Decides whether web research is needed (`closed_book` / `hybrid` / `open_book`) and generates search queries |
| **Research** | Runs Tavily or DuckDuckGo web searches, deduplicates and validates evidence items |
| **Orchestrator** | Produces a structured `Plan` (4–6 sections) with goals, bullets, word targets, and flags |
| **Worker (×N)** | Writes one section each in parallel, grounded by evidence and plan constraints |
| **Critic** | Scores groundedness against evidence, flags unsupported claims, triggers one bounded rewrite |
| **Image planner** | Picks up to two images; for explainers, prefers isometric architecture visuals tied to section content |
| **Reducer** | Merge → critic → images → save under `generated_blogs/` |

---

## Features

- **Intelligent routing** — `closed_book`, `hybrid`, or `open_book` based on topic volatility
- **Web research** — Tavily when configured; otherwise free **DuckDuckGo** (`ddgs`) with LLM deduplication
- **Long-term memory** — runs logged to `memory_store.json` (gitignored); Orchestrator recalls related past blogs when planning
- **Human-in-the-loop** — pause after planning to edit sections in Streamlit, or skip with auto-generate mode
- **Self-critique** — Critic scores citation-heavy sections; one rewrite when groundedness &lt; `CRITIC_REVISION_THRESHOLD` (default 70)
- **Parallel writing** — LangGraph `Send()` fans out section tasks concurrently
- **Architecture-aware images** — for ML/system explainers: hero system overview + optional inline zoom on a mid-section (encoder stacks, RAG pipeline, attention lattice, etc.). Unlabeled schematic style (no readable text in pixels)
- **Image backends** — Hugging Face FLUX.1-schnell / SDXL (`HF_TOKEN`) with Pollinations fallback (`blogforge/image_providers.py`). Hero gets optional title overlay via Pillow
- **Safe embeds** — images below `MIN_EMBED_IMAGE_BYTES` or failed API calls are **not** written into Markdown (no dead links)
- **Math in posts** — LaTeX delimiter normalization for Streamlit preview and saved Markdown (`blogforge/markdown_math.py`)
- **Pydantic schemas** — `Plan`, `Task`, `EvidencePack`, `ImageSpec`, `ClaimCheck`; Groq JSON responses parsed with `json_object` mode and defensive fallbacks
- **Graceful degradation** — research, critic, and image failures are logged without killing the whole run
- **Streamlit UI** — preview, plan editor, evidence, evaluation, memory, images, debug
- **Export** — download `.md` or ZIP (Markdown + `images/` folder)
- **Offline tests** — full graph exercised with mocked LLM/search/image (`tests/test_offline_pipeline.py`)

---

## UI tabs

| Tab | Contents |
|---|---|
| **Preview** | Rendered blog with inline images, math, and download buttons |
| **Content Plan** | Editable plan table / HITL approval screen |
| **Research** | Evidence sources (title, domain, URL) |
| **Evaluation** | Per-section groundedness, quality score, flagged claims |
| **Memory** | Past runs and recall context for the current topic |
| **Images** | Gallery of images written to `generated_blogs/images/` |
| **Debug** | JSON dump of pipeline state |

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) (StateGraph + subgraph + `Send()`) |
| LLM | [Groq](https://groq.com/) — default `openai/gpt-oss-120b` / `openai/gpt-oss-20b` (`GROQ_STRONG_MODEL` / `GROQ_FAST_MODEL`) |
| Web search | [Tavily](https://tavily.com/) or DuckDuckGo (`ddgs`) |
| Images | HF Inference API (FLUX / SDXL) + [Pollinations](https://pollinations.ai/) |
| Image processing | Pillow (hero overlay) |
| Memory | `blogforge/memory.py` → `memory_store.json` |
| Validation | Pydantic v2 |
| UI | Streamlit |
| Config | python-dotenv |

---

## Project structure

```
Multi-Agent-AI-Content-Generation-System/
├── blogforge/
│   ├── __init__.py           # Public API
│   ├── pipeline.py           # LangGraph pipeline (router → … → images)
│   ├── paths.py              # BLOG_OUTPUT_DIR → generated_blogs/
│   ├── image_providers.py    # HF + Pollinations (+ optional OpenAI)
│   ├── markdown_math.py      # LaTeX delimiter normalization
│   └── memory.py             # Long-term JSON memory
├── streamlit_app.py          # Main UI (HITL plan approval)
├── streamlit_blog.py         # Shim: imports streamlit_app (legacy entrypoint name)
├── tests/
│   └── test_offline_pipeline.py
├── generated_blogs/          # Saved *.md + images/ — portfolio (commit to GitHub)
├── memory_store.json         # Runtime only — gitignored
├── .env                      # Secrets — gitignored
├── requirements.txt
├── render.yaml
├── .streamlit/config.toml
└── README.md
```

---

## Getting started

### 1. Clone

```bash
git clone https://github.com/Pakhi27/Multi-Agent-AI-Content-Generation-System.git
cd Multi-Agent-AI-Content-Generation-System
```

> **Windows:** run `git` from inside this folder, not the parent `multi agent content generation` directory (that parent is not the git root).

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Environment variables

Create `.env` in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=          # optional — empty → DuckDuckGo
HF_TOKEN=hf_xxxxxxxx      # recommended for images
IMAGE_PROVIDER=auto
IMAGE_FALLBACK_PROVIDER=pollinations
# GROQ_STRONG_MODEL=openai/gpt-oss-120b
# GROQ_FAST_MODEL=openai/gpt-oss-20b
# BLOG_OUTPUT_DIR=generated_blogs
# CRITIC_REVISION_THRESHOLD=70
```

| Variable | Required? | Notes |
|---|---|---|
| `GROQ_API_KEY` | **Yes** | [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | No | [app.tavily.com](https://app.tavily.com) or use DuckDuckGo |
| `HF_TOKEN` | Recommended | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `IMAGE_PROVIDER` | No | `auto` = HF if token set, else Pollinations |
| `BLOG_OUTPUT_DIR` | No | Default `generated_blogs` |
| `MIN_EMBED_IMAGE_BYTES` | No | Default `12000` |

First Hugging Face image call may warm up ~10–20s (503 retries). Paid optional: `IMAGE_PROVIDER=openai` + `OPENAI_API_KEY` (not in `requirements.txt`).

### 4. Run the app

```bash
streamlit run streamlit_app.py
```

### 5. CLI (optional)

```bash
python -m blogforge.pipeline
```

Default topic: `"Self Attention in Transformer Architecture"` (prints Markdown to stdout; also saves under `generated_blogs/` when the full writing graph runs).

---

## How it works (step by step)

1. **Router** — research mode + optional search queries.
2. **Research** (optional) — Tavily or DuckDuckGo → `EvidencePack`.
3. **Memory recall** — Orchestrator reads related past blogs from `memory_store.json`.
4. **Orchestrator** — `Plan` with 4–6 sections and a required conclusion.
5. **HITL** (optional) — edit plan in Streamlit, then approve.
6. **Workers** — parallel section writing.
7. **Critic** — groundedness scoring + one rewrite pass if needed.
8. **Image planner** — up to two specs; architecture visuals for technical explainers.
9. **Image generation** — HF or Pollinations; hero title overlay; embed only valid files.
10. **Save** — `generated_blogs/<title>.md` and `generated_blogs/images/`; memory updated; UI refreshed.

---

## Testing

```bash
python tests/test_offline_pipeline.py
```

Mocks Groq, search, and image APIs. Writes test output to `generated_blogs.test/` (gitignored).

---

## Configuration

| Goal | Where |
|---|---|
| Default CLI topic | `blogforge/pipeline.py` → `run("…")` in `if __name__ == "__main__"` |
| Section count | `Plan.tasks` `min_length` / `max_length` in `pipeline.py` |
| Groq models | `GROQ_STRONG_MODEL`, `GROQ_FAST_MODEL` env vars |
| Image size (HF) | `HF_IMAGE_WIDTH`, `HF_IMAGE_HEIGHT` |
| Output folder | `BLOG_OUTPUT_DIR` env var or `blogforge/paths.py` |
| Image backends | `blogforge/image_providers.py` |

---

## Known limitations

- Diffusion models produce **abstract** schematics, not precise labeled architecture diagrams
- Free image APIs (Pollinations / HF quotas) vary in availability; failed images are skipped, not faked
- Groq rate limits can affect parallel workers (`max_retries` configured; models are env-overridable)
- Memory recall uses lightweight text similarity — fine for demos; use a vector store at scale
- Cover fonts prefer Segoe UI / Calibri / Arial on Windows

---

## License

MIT License — feel free to use, modify, and distribute.

---

## Acknowledgements

- [LangChain / LangGraph](https://github.com/langchain-ai/langgraph)
- [Groq](https://groq.com/)
- [Tavily](https://tavily.com/)
- [Hugging Face](https://huggingface.co/) (FLUX / SDXL inference)
- [Pollinations.ai](https://pollinations.ai/)