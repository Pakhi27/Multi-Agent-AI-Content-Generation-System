"""
LangGraph multi-agent blog pipeline for BlogForge AI.

Agents: router → research → orchestrator → parallel workers → critic → images.
Exposes compiled graphs ``app``, ``plan_app``, and ``writing_app`` plus CLI helpers.
"""

from __future__ import annotations

import operator
import os
import re
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults

from . import memory as memory_store
from .markdown_math import normalize_math_delimiters
from .paths import BLOG_OUTPUT_DIR, blog_images_dir, blog_markdown_path

load_dotenv()  # Load environment variables from .env file

# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=4,
        description="3–4 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (150–350).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task] = Field(..., min_length=4, max_length=6)


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = Field(default=None, max_length=200)
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"] = "closed_book"
    queries: List[str] = Field(default_factory=list)

    @field_validator("needs_research", mode="before")
    @classmethod
    def coerce_bool(cls, v):
        if isinstance(v, str):
            return v.strip().lower() not in ("false", "0", "no", "")
        return v


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


# -----------------------------
# 2) State
# -----------------------------
class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

    # memory (long-term recall across runs)
    memory_context: List[dict]

    # reflection / self-critique
    critic_report: List[dict]
    quality_score: float
    revision_count: int



# -----------------------------
# 2b) Worker subgraph state
# Note: Send() passes a dict that becomes the node's state.
# We define a separate typed dict for the worker payload.
# -----------------------------
class WorkerState(TypedDict):
    task: dict
    topic: str
    mode: str
    plan: dict
    evidence: List[dict]


load_dotenv()

# Groq's model catalog changes over time (e.g. llama-3.3-70b-versatile has been
# retired on some accounts). Pick models dynamically so the pipeline keeps
# working: prefer env overrides, then fall back to currently-available Groq
# models rather than hardcoding a single model name that may 404.
GROQ_STRONG_MODEL = os.environ.get("GROQ_STRONG_MODEL", "openai/gpt-oss-120b")
GROQ_FAST_MODEL = os.environ.get("GROQ_FAST_MODEL", "openai/gpt-oss-20b")

# Critic: sections below this groundedness score get one bounded rewrite pass.
CRITIC_REVISION_THRESHOLD = int(os.environ.get("CRITIC_REVISION_THRESHOLD", "70"))

# Only embed images in Markdown when the remote API returns real artwork (not local fallbacks).
MIN_EMBED_IMAGE_BYTES = int(os.environ.get("MIN_EMBED_IMAGE_BYTES", "12000"))

llm_strong = ChatGroq(
    model=GROQ_STRONG_MODEL,
    temperature=0.2,
    max_retries=5
)

llm_fast = ChatGroq(
    model=GROQ_FAST_MODEL,
    temperature=0.0,
    max_retries=5
)

llm_worker = ChatGroq(
    model=GROQ_STRONG_MODEL,
    temperature=0.3,
    max_retries=5
)

# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true, include 3-5 specific search queries.

You MUST always respond with a JSON object containing ALL THREE of these keys:
{
  "needs_research": true or false,
  "mode": "closed_book" or "hybrid" or "open_book",
  "queries": []
}
Never omit any key. Use JSON true/false (not strings).
"""


def _strip_markdown_json_fences(raw_text: str) -> str:
    raw_text = (raw_text or "").strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```[a-z]*\n?", "", raw_text)
        raw_text = re.sub(r"\n?```$", "", raw_text.strip())
    return raw_text.strip()


def _groq_json_text(llm: ChatGroq, messages: List, *, label: str) -> str:
    """
    Groq may return 400 json_validate_failed when LangChain uses strict JSON-schema
    structured output. Prefer plain json_object, then retry without response_format.
    """
    try:
        raw_response = llm.bind(response_format={"type": "json_object"}).invoke(messages)
        return _strip_markdown_json_fences(str(getattr(raw_response, "content", raw_response)))
    except Exception as e:
        err = str(e).lower()
        if "json_validate" not in err and "invalid_request_error" not in err and "400" not in err:
            raise
        print(f"{label}: json_object failed ({e}); retrying without response_format.")

    extra = (
        "\n\nYou MUST respond with a single valid JSON object only. "
        "No markdown fences, no commentary."
    )
    msgs = list(messages)
    if msgs and isinstance(msgs[0], SystemMessage):
        msgs = [SystemMessage(content=msgs[0].content + extra)] + msgs[1:]
    else:
        msgs = [SystemMessage(content=extra)] + msgs
    raw_response = llm.invoke(msgs)
    return _strip_markdown_json_fences(str(getattr(raw_response, "content", raw_response)))


def _parse_router_decision(raw_text: str) -> RouterDecision:
    import json as _json

    data = _json.loads(_strip_markdown_json_fences(raw_text))
    if not isinstance(data, dict):
        raise ValueError("Router response must be a JSON object")
    return RouterDecision(**data)


def router_node(state: State) -> dict:
    topic = state["topic"]
    msgs = [
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=f"Topic: {topic}"),
    ]
    try:
        raw_text = _groq_json_text(llm_strong, msgs, label="Router")
        decision = _parse_router_decision(raw_text)
    except Exception as e:
        print(f"Router failed ({e}); defaulting to closed_book (no web research).")
        decision = RouterDecision(needs_research=False, mode="closed_book", queries=[])
    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


# -----------------------------
# 4) Research
# -----------------------------
def _clean_snippet(text: str, max_len: int = 200) -> str:
    if not text:
        return ""
    # Strip markdown headings, links, code fences
    text = re.sub(r"#{1,6}\s+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]

def _tavily_search(query: str, max_results: int = 3) -> List[dict]:
    tool = TavilySearchResults(max_results=max_results)
    response = tool.invoke({"query": query})
    results = response if isinstance(response, list) else response.get("results", [])

    normalized: List[dict] = []
    for r in results or []:
        if isinstance(r, dict):
            normalized.append({
                "title": (r.get("title") or "")[:80],
                "url": r.get("url") or "",
                 "snippet": _clean_snippet(r.get("content") or r.get("snippet") or ""),
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            })
    return normalized


def _duckduckgo_search(query: str, max_results: int = 3) -> List[dict]:
    """Free, no-API-key web search fallback used when TAVILY_API_KEY is not set."""
    from ddgs import DDGS

    normalized: List[dict] = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            url = r.get("href") or r.get("url") or ""
            if not url:
                continue
            normalized.append({
                "title": (r.get("title") or "")[:80],
                "url": url,
                "snippet": _clean_snippet(r.get("body") or ""),
                "published_at": None,
                "source": urllib.parse.urlparse(url).netloc or None,
            })
    return normalized


def _web_search(query: str, max_results: int = 3) -> List[dict]:
    """Dispatches to Tavily if configured, otherwise falls back to DuckDuckGo (free, no key)."""
    if os.environ.get("TAVILY_API_KEY"):
        return _tavily_search(query, max_results=max_results)
    try:
        return _duckduckgo_search(query, max_results=max_results)
    except Exception as e:
        print(f"DuckDuckGo search failed (non-blocking): {e}")
        return []


RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Strongly prefer official documentation, research papers, framework docs, and reputable engineering blogs.
- Avoid low-authority recap sites unless nothing better exists.
- Prefer primary sources (official docs, arXiv, standards bodies, vendor engineering blogs)
  over Wikipedia or generic SEO articles when both appear in the raw results.
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.

You MUST respond with a single JSON OBJECT (not a bare array) of the exact shape:
{"evidence": [{"title": "...", "url": "...", "published_at": null, "snippet": "...", "source": "..."}, ...]}
Always wrap the list in a top-level "evidence" key. Never respond with a raw JSON array.
"""


def _coerce_evidence_pack(raw) -> "EvidencePack":
    """Some Groq models ignore the 'wrap in an object' instruction under json_mode
    and return a bare JSON array. Accept either shape defensively instead of
    letting a strict parser blow up the whole research step."""
    import json as _json

    if isinstance(raw, str):
        raw = _json.loads(raw)
    if isinstance(raw, list):
        raw = {"evidence": raw}
    if isinstance(raw, dict) and "evidence" not in raw:
        # Some models return {"items": [...]} or similar — try to find a list value.
        list_values = [v for v in raw.values() if isinstance(v, list)]
        raw = {"evidence": list_values[0] if list_values else []}
    return EvidencePack(**raw)


def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:3]   # max 3 queries
    raw_results: List[dict] = []
    for q in queries:
        raw_results.extend(_web_search(q, max_results=3))

    if not raw_results:
        return {"evidence": []}

    # Hard cap at 10 results total before sending to LLM
    raw_results = raw_results[:10]
    
    formatted_results = "\n\n".join(
    [
        f"Title: {r['title']}\nURL: {r['url']}\nPublished: {r.get('published_at')}\nSnippet: {r.get('snippet')}"
        for r in raw_results
    ]
)
    raw_text = _groq_json_text(
        llm_fast,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"Raw search results:\n\n{formatted_results}"),
        ],
        label="Research",
    )

    try:
        pack = _coerce_evidence_pack(raw_text)
    except Exception as e:
        print(f"Evidence parsing failed (non-blocking, continuing with no evidence): {e}")
        return {"evidence": []}

    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e

    return {"evidence": list(dedup.values())}

# -----------------------------
# 5) Orchestrator
# -----------------------------

ORCH_SYSTEM = """You are a technical blog planner.

YOU MUST return a single JSON object that EXACTLY matches this structure (no extra keys, no renaming):

{
  "blog_title": "<string>",
  "audience": "<string>",
  "tone": "<string>",
  "blog_kind": "explainer",
  "constraints": [],
  "tasks": [
    {
      "id": 1,
      "title": "<section title>",
      "goal": "<one sentence>",
      "bullets": ["<point>", "<point>", "<point>"],
      "target_words": 200,
      "tags": [],
      "requires_research": false,
      "requires_citations": false,
      "requires_code": false
    }
  ]
}

RULES:
- tasks array must have EXACTLY 4-6 items.
- id must be sequential integers starting at 1.
- Each task must have 3-4 bullets (plain strings).
- target_words must be between 150 and 350.
- At least 1 task must have requires_code=true.
- The LAST task MUST be a short conclusion / takeaways section that ties the
  post back to the opening thesis (e.g. title like "Conclusion" or
  "Key takeaways"). Set requires_code=false and requires_citations=false on it.
- NEVER use keys like "section1", "section2". Use the exact schema above.
- closed_book: evergreen content only.
- hybrid: use evidence for examples; requires_citations=true on those tasks.
- open_book: blog_kind="news_roundup".
- If "Previously generated blogs" are listed, do NOT reuse the same blog_title or
  section structure as any of them — pick a distinct angle so the new post adds
  value instead of duplicating earlier content. Keep tone consistent with past
  posts only if it clearly fits this topic too.
- If the topic mentions production, deployment, scale, or real-world systems:
  include ONE middle section on operational reality (eval/monitoring, failure modes
  when retrieval is wrong, latency/cost tradeoffs, or safe rollout). Set
  requires_citations=true on any section that will cite benchmarks or papers.
- Vary section titles — do not repeat the same H2 theme twice (e.g. one "intro",
  one "architecture", one "why it matters", one "implementation", one "production
  pitfalls", one conclusion).
- Respond ONLY with the raw JSON object. No markdown fences, no preamble.
"""


def _production_planning_hint(topic: str) -> str:
    t = topic.lower()
    if any(
        phrase in t
        for phrase in (
            "production",
            "in prod",
            "deploy",
            "deployment",
            "at scale",
            "real-world",
            "real world",
        )
    ):
        return (
            "\n\nPlanner note: PRODUCTION-FOCUSED TOPIC — the outline must go beyond "
            "definitions. Include eval/monitoring or failure modes, and mark citation-heavy "
            "sections with requires_citations=true."
        )
    return ""


def _ensure_conclusion_task(tasks: List[dict]) -> List[dict]:
    """Guarantee the plan ends with a short conclusion / takeaways section."""
    if not tasks:
        return tasks
    last_title = (tasks[-1].get("title") or "").lower()
    if any(k in last_title for k in ("conclusion", "takeaway", "summary", "wrap")):
        tasks[-1]["requires_code"] = False
        tasks[-1]["requires_citations"] = False
        return tasks

    conclusion = {
        "id": (tasks[-1].get("id") or len(tasks)) + 1 if len(tasks) < 6 else tasks[-1]["id"],
        "title": "Conclusion and key takeaways",
        "goal": "Tie the post back to the opening thesis with concrete takeaways.",
        "bullets": [
            "Recap the core problem the post set out to solve",
            "Summarize the practical recommendations",
            "Leave the reader with one clear next step",
        ],
        "target_words": 160,
        "tags": ["conclusion"],
        "requires_research": False,
        "requires_citations": False,
        "requires_code": False,
    }
    if len(tasks) >= 6:
        tasks[-1] = conclusion
    else:
        tasks.append(conclusion)
    return tasks


def _repair_plan_json(raw: dict, topic: str) -> dict:
    """Convert section1/section2/... LLM output into valid Plan schema."""
    if "tasks" in raw and "blog_title" in raw:
        tasks = list(raw.get("tasks") or [])
        if tasks and not any(t.get("requires_code") for t in tasks):
            code_target = tasks[-2] if len(tasks) >= 2 else tasks[-1]
            code_target["requires_code"] = True
        raw = {**raw, "tasks": _ensure_conclusion_task(tasks)}
        return raw

    tasks = []
    for i, (key, val) in enumerate(raw.items(), start=1):
        if not isinstance(val, dict):
            continue
        bullets = val.get("bullets", [])
        if bullets and isinstance(bullets[0], dict):
            bullets = [b.get("text", str(b)) for b in bullets]
        tasks.append({
            "id": i,
            "title": val.get("title", key.replace("section", "Section ")),
            "goal": val.get("goal", ""),
            "bullets": (bullets[:4] if bullets else ["Point 1", "Point 2", "Point 3"]),
            "target_words": val.get("target_words", 200),
            "tags": val.get("tags", []),
            "requires_research": val.get("requires_research", False),
            "requires_citations": val.get("requires_citations", False),
            "requires_code": val.get("requires_code", False),
        })

    tasks = tasks[:6]
    if tasks and not any(t["requires_code"] for t in tasks):
        # Prefer putting code on a non-conclusion section when possible.
        code_target = tasks[-2] if len(tasks) >= 2 else tasks[-1]
        code_target["requires_code"] = True

    tasks = _ensure_conclusion_task(tasks)

    return {
        "blog_title": raw.get("blog_title", topic),
        "audience": raw.get("audience", "software engineers"),
        "tone": raw.get("tone", "technical and clear"),
        "blog_kind": raw.get("blog_kind", "explainer"),
        "constraints": raw.get("constraints", []),
        "tasks": tasks,
    }


def orchestrator_node(state: State) -> dict:
    import json as _json

    evidence = state.get("evidence") or []
    mode = state.get("mode") or "closed_book"
    topic = state["topic"]

    # --- Long-term memory: recall topically-related past runs ---
    memories = memory_store.get_relevant_memories(topic, k=3)
    if memories:
        memory_text = "\n".join(
            f'- "{m.get("blog_title", "Untitled")}" '
            f'(tone: {m.get("tone", "unknown")}, kind: {m.get("blog_kind", "unknown")}, '
            f'quality_score: {m.get("quality_score", "n/a")})'
            for m in memories
        )
    else:
        memory_text = "(none found)"

    orch_messages = [
        SystemMessage(content=ORCH_SYSTEM),
        HumanMessage(
            content=(
                f"Topic: {topic}\n"
                f"Mode: {mode}"
                f"{_production_planning_hint(topic)}\n\n"
                f"Previously generated blogs on related topics:\n{memory_text}\n\n"
                f"Evidence (ONLY use for fresh claims; may be empty):\n"
                f"{[e.model_dump() for e in evidence][:16]}"
            )
        ),
    ]
    try:
        raw_text = _groq_json_text(llm_strong, orch_messages, label="Orchestrator")
    except Exception as e:
        print(f"Orchestrator json_object failed ({e}); retrying plain invoke.")
        raw_response = llm_strong.invoke(orch_messages)
        raw_text = _strip_markdown_json_fences(str(getattr(raw_response, "content", raw_response)))

    try:
        raw_dict = _json.loads(raw_text)
    except _json.JSONDecodeError as e:
        raise ValueError(f"Orchestrator returned invalid JSON: {e}\n\nRaw:\n{raw_text[:500]}")

    repaired = _repair_plan_json(raw_dict, topic)
    plan = Plan(**repaired)
    return {"plan": plan, "memory_context": memories}


# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence") or []],
            },
        )
        for task in state["plan"].tasks
    ]


# -----------------------------
# 7) Worker
# Use WorkerState signature so keys are accessed correctly.
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link using a relevant word or domain name as the text. Do NOT use the word "Source". Example: ([link](URL)) or ([domain.com](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.
- Code must be copy-pasteable and logically correct. Prefer the happy-path
  pattern (e.g. on a cache miss always fetch live data, then store it). Never
  invent inverted / placeholder-empty logic that a reader would be wrong to
  copy into production.
- For production-oriented topics: use realistic structure (real embedder/LLM call
  as clearly labeled stubs), handle empty retrieval (fall back or refuse), and
  NEVER use random vectors or fake data without a loud comment that it is
  demo-only.

Mathematics (ML / attention / architecture posts):
- Use GitHub/Streamlit-compatible delimiters only: `$...$` inline, `$$...$$` on its own lines for display math.
- Do NOT use `\\[` `\\]` or `\\(` `\\)` — they will not render in the UI.
- Write real LaTeX inside delimiters, e.g. `$\\text{Attention}(Q,K,V)=\\mathrm{softmax}\\!\\left(\\frac{QK^{\\top}}{\\sqrt{d_k}}\\right)V$`.
- Do NOT fake formulas with Unicode only (e.g. `ℝ^{N×d}` as plain text); use `$\\mathbb{R}^{N \\times d_{\\text{model}}}$` instead.

Facts and citations:
- Do NOT invent statistics, paper arXiv IDs, version numbers, or benchmark scores.
  Only cite URLs that appear in the Evidence list, and only attribute claims that
  those snippets support.
- Do not paste the same external link in multiple sections unless the section
  goal requires it.
- Do not re-introduce the whole topic from scratch if this section builds on
  earlier ones — add new detail only.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
- Every paragraph must add a new technical idea.
- Avoid repeating definitions already covered in earlier sections.
- Prefer concrete examples over abstract wording.
- Use short code comments only when they improve understanding.
- Do not write generic transition sentences like "In today's world" or "This is very important."
- Write as if explaining to a developer who may implement this after reading.
- When introducing a formula, explain what it means operationally.
- When describing a failure mode, mention how to detect or debug it.
"""



def worker_node(state: WorkerState) -> dict:
    task = Task(**state["task"])
    plan = Plan(**state["plan"])
    evidence = [EvidenceItem(**e) for e in state.get("evidence") or []]
    topic = state["topic"]
    mode = state.get("mode") or "closed_book"

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
            for e in evidence[:20]
        )

    section_md = llm_worker.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}


# -----------------------------
# 8) Reducer
# -----------------------------
class ImageSpec(BaseModel):
    filename: str = Field(default="hero_cover.png", description="Save under images/, e.g. qkv_flow.png")
    alt: str = Field(default="")
    caption: str = Field(default="")
    prompt: str = Field(..., description="Prompt to send to the image model.")
    target_heading: str = Field(
        default="",
        description="The EXACT heading text (without the ##) under which to place the image.",
    )
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    images: List[ImageSpec] = Field(default_factory=list)

# ============================================================
# 8) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
# ============================================================
#  FAST ReducerWithImages (SDXL-TURBO OPTIMIZED)
# ============================================================

# -------------------------------
# 1. Merge Content
# -------------------------------
def merge_content(state: State) -> dict:
    plan = state["plan"]

    # NOTE: state["sections"] uses an Annotated[..., operator.add] reducer and can
    # contain duplicate (task_id, section_md) entries when the parallel worker
    # fan-in merges across the reducer subgraph boundary. Deduplicating by task_id
    # (dict() keeps the last write per key) guards against sections being
    # rendered twice in the final blog regardless of how many times each
    # worker's partial update gets folded into the channel.
    sections_by_id = dict(state["sections"])
    ordered_sections = [md for _, md in sorted(sections_by_id.items())]
    body = "\n\n".join(ordered_sections).strip()
    
    # Strip LLM markdown wrapping if present
    if body.startswith("```markdown"):
        body = body[11:]
    if body.endswith("```"):
        body = body[:-3]
        
    merged_md = f"# {plan.blog_title}\n\n{body}\n"

    return {"merged_md": merged_md}


# -------------------------------
# 1b. Critic / Self-Reflection Loop
#     Grades each section's groundedness against the evidence pool and
#     triggers a single bounded rewrite pass for sections that fail.
# -------------------------------
class ClaimCheck(BaseModel):
    groundedness_score: int = Field(..., ge=0, le=100)
    unsupported_claims: List[str] = Field(default_factory=list)
    needs_revision: bool


CRITIC_SYSTEM = f"""You are a meticulous technical fact-checking editor.

Given ONE blog section and the pool of Evidence URLs available to the writer,
score how well-grounded the section's outside-world / factual claims are.

Scoring:
- 100 = every outside-world claim is either absent, purely conceptual/evergreen,
  or clearly backed by one of the Evidence URLs.
- Lower scores = specific outside-world claims (events, companies, versions,
  pricing, rankings, dates, paper IDs, percentage improvements) that are NOT
  backed by any Evidence URL/snippet, or missing citations where required.
- Flag invented or mismatched arXiv links and unsourced benchmark numbers harshly.
- List up to 3 concrete unsupported claims verbatim (short phrases) if any.
- needs_revision = true only if groundedness_score < {CRITIC_REVISION_THRESHOLD}.

Respond strictly as JSON matching this schema:
{{"groundedness_score": <0-100 int>, "unsupported_claims": [<string>, ...], "needs_revision": <bool>}}
"""

MAX_REVISION_PASSES = 1


def critic_node(state: State) -> dict:
    plan = state["plan"]
    evidence = state.get("evidence") or []
    mode = state.get("mode") or "closed_book"
    revision_count = state.get("revision_count", 0)

    tasks_by_id = {t.id: t for t in plan.tasks}
    sections_by_id = dict(state["sections"])

    evidence_text = "\n".join(f"- {e.url}" for e in evidence[:20]) or "(no evidence provided)"
    judge = llm_fast.with_structured_output(ClaimCheck, method="json_mode")

    checks: List[dict] = []
    revised_sections: List[tuple] = []

    for task_id, section_md in sorted(sections_by_id.items()):
        task = tasks_by_id.get(task_id)
        title_l = (task.title or "").lower() if task else ""
        is_conclusion = any(k in title_l for k in ("conclusion", "takeaway", "summary", "wrap"))
        needs_check = bool(task) and not is_conclusion and (
            task.requires_citations
            or mode == "open_book"
            or (mode == "hybrid" and task.requires_research)
        )

        if not needs_check:
            checks.append({
                "section_id": task_id,
                "title": task.title if task else f"Section {task_id}",
                "groundedness_score": 100,
                "unsupported_claims": [],
                "needs_revision": False,
                "revised": False,
            })
            revised_sections.append((task_id, section_md))
            continue

        try:
            check = judge.invoke([
                SystemMessage(content=CRITIC_SYSTEM),
                HumanMessage(content=(
                    f"Evidence URLs available:\n{evidence_text}\n\n"
                    f"Section:\n{section_md}"
                )),
            ])
        except Exception:
            # If the judge call fails, don't block the pipeline — assume OK.
            check = ClaimCheck(groundedness_score=100, unsupported_claims=[], needs_revision=False)

        was_revised = False
        final_md = section_md

        needs_rev = (
            check.needs_revision
            or check.groundedness_score < CRITIC_REVISION_THRESHOLD
        )
        if needs_rev and revision_count < MAX_REVISION_PASSES:
            feedback = (
                f"Your previous draft scored {check.groundedness_score}/100 on groundedness. "
                f"Unsupported claims flagged by the editor: {check.unsupported_claims}. "
                f"Rewrite the section so every outside-world claim is either removed, softened "
                f"into general/evergreen knowledge, or backed by one of the Evidence URLs above."
            )
            try:
                final_md = llm_worker.invoke([
                    SystemMessage(content=WORKER_SYSTEM),
                    HumanMessage(content=(
                        f"Original section:\n{section_md}\n\n"
                        f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n\n"
                        f"Editor feedback — fix this:\n{feedback}"
                    )),
                ]).content.strip()
                was_revised = True
            except Exception:
                final_md = section_md

        checks.append({
            "section_id": task_id,
            "title": task.title if task else f"Section {task_id}",
            "groundedness_score": check.groundedness_score,
            "unsupported_claims": check.unsupported_claims,
            "needs_revision": check.needs_revision,
            "revised": was_revised,
        })
        revised_sections.append((task_id, final_md))

    avg_score = round(sum(c["groundedness_score"] for c in checks) / len(checks), 1) if checks else 100.0

    body = "\n\n".join(md for _, md in sorted(revised_sections, key=lambda x: x[0])).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"

    return {
        "merged_md": merged_md,
        "critic_report": checks,
        "quality_score": avg_score,
        "revision_count": revision_count + 1,
    }


# -------------------------------
# 2. Decide Images (LIMITED TO 2)
# -------------------------------

DECIDE_IMAGES_SYSTEM = """You are an art director for a premium technical blog.

You will receive: blog TOPIC, TITLE, section OUTLINE, KEY TERMS, DRAFT EXCERPT, and VISUAL_MODE.

Create at most 2 image specs:
1) HERO — system-level view (thesis + first sections).
2) INLINE (strongly recommended when VISUAL_MODE=architecture) — zooms into the MID-SECTION named in the user message.

WHEN VISUAL_MODE=architecture (most ML / systems explainers):
- Depict ABSTRACT SYSTEM ARCHITECTURE, not fantasy scenes or human characters.
- Use isometric or 3D cutaway: stacked glass modules, glowing blocks, luminous pipes/cables between stages.
- Show spatial layout of components (retriever → index → generator; encoder layers; attention matrix lattice).
- Unlabeled schematic look: NO readable text, digits, axis labels, UI screenshots, or brand logos.
- Directional light along implied data flow is OK; avoid cartoon arrows with words on them.
- Include at least TWO KEY TERMS or section concepts in each prompt (e.g. "vector index", "multi-head", "FFN block").

WHEN VISUAL_MODE=editorial (news roundups / non-technical):
- Cinematic editorial metaphor is fine; still no readable text or logos.

PROMPT RULES (each prompt field):
- 2–3 sentences: objects, materials, layout, lighting only.
- NO human faces, hooded figures, caves, robots, cars, or stock "AI brain" clichés unless the article is about them.

Captions (caption field): plain-English name of the architecture or mechanism (e.g. "RAG pipeline: retrieve then generate").

Return strictly GlobalImagePlan (max 2 images).
"""

# Appended when architecture visuals are appropriate.
IMAGE_ARCHITECTURE_SUFFIX = (
    ", isometric 3D system architecture illustration, modular glowing blocks and glass layers, "
    "luminous data pipes between stages, cutaway depth, dark charcoal background, teal and amber accents, "
    "abstract unlabeled technical schematic, highly detailed, no text, no letters, no labels, no logos, no watermark"
)

# Fallback for non-architecture posts.
IMAGE_STYLE_SUFFIX = (
    ", editorial tech cover art, cinematic lighting, soft volumetric fog, "
    "muted teal and amber accents on deep charcoal, clean negative space in the lower third, "
    "high detail, photorealistic digital art, no text, no letters, no logos, no watermark, no UI"
)

_ARCH_SIGNALS = (
    "architecture",
    "transformer",
    "encoder",
    "decoder",
    "attention",
    "multi-head",
    "multi head",
    "qkv",
    "rag",
    "retrieval",
    "vector",
    "embedding",
    "pipeline",
    "component",
    "stack",
    "layer",
    "mechanism",
    "bert",
    "roberta",
    "gpt",
    "llm",
    "langchain",
    "faiss",
    "index",
    "orchestrat",
    "agent",
    "deploy",
    "production",
    "system design",
    "how it works",
    "explainer",
)

_FANTASY_VISUAL_BAN = (
    "hooded",
    "wizard",
    "cave",
    "medieval",
    "fantasy",
    "character standing",
    "lone figure",
    "lantern",
    "warrior",
    "castle",
)


def _blog_wants_architecture_visual(plan: Plan, topic: str, excerpt: str = "") -> bool:
    if plan.blog_kind == "news_roundup":
        return False
    blob = f"{topic} {plan.blog_title} {excerpt}".lower()
    if plan.blog_kind in ("explainer", "tutorial", "system_design", "comparison"):
        if any(s in blob for s in _ARCH_SIGNALS):
            return True
        return plan.blog_kind in ("tutorial", "system_design")
    return any(s in blob for s in _ARCH_SIGNALS)


def _draft_excerpt_for_images(md: str, max_chars: int = 3200) -> str:
    text = re.sub(r"```[\s\S]*?```", "", md or "")
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def _plan_outline(plan: Plan) -> str:
    lines = []
    for task in plan.tasks:
        lines.append(f"- [{task.id}] {task.title}: {task.goal}")
    return "\n".join(lines)


def _content_keywords(plan: Plan, topic: str, excerpt: str) -> List[str]:
    """Terms to force into image prompts so art matches the article."""
    terms: List[str] = []
    blob = f"{topic} {plan.blog_title} {excerpt}"
    for task in plan.tasks:
        for part in re.split(r"[^\w\-]+", task.title):
            if len(part) > 3 and part.lower() not in ("and", "the", "with", "for", "from"):
                terms.append(part)
    # H2 headings from draft
    for h in re.findall(r"^##\s+(.+)$", excerpt, re.MULTILINE):
        for w in re.split(r"[^\w\-]+", h):
            if len(w) > 4:
                terms.append(w)
    # Technical tokens: camelCase, acronyms, hyphenated
    for m in re.findall(r"\b[A-Z]{2,}(?:-[A-Z]+)*\b|\b[a-z]+(?:-[a-z]+)+\b", blob):
        if m not in terms:
            terms.append(m)
    # Dedupe preserve order
    seen = set()
    unique: List[str] = []
    for t in terms:
        key = t.lower()
        if key not in seen and len(unique) < 14:
            seen.add(key)
            unique.append(t)
    return unique


def _mid_section_task(plan: Plan):
    tasks = list(plan.tasks or [])
    if not tasks:
        return None
    # Prefer a non-conclusion middle section
    mid_idx = max(0, len(tasks) // 2)
    for i in range(mid_idx, len(tasks)):
        title_l = (tasks[i].title or "").lower()
        if not any(k in title_l for k in ("conclusion", "takeaway", "summary", "wrap")):
            return tasks[i]
    return tasks[mid_idx]


def _ground_prompt_in_content(prompt: str, keywords: List[str], *, architecture_mode: bool) -> str:
    if not prompt or not keywords:
        return prompt
    lower = prompt.lower()
    hits = sum(1 for k in keywords[:10] if k.lower() in lower)
    if hits >= 2:
        return prompt
    anchor = ", ".join(keywords[:4])
    if architecture_mode:
        return f"Isometric architecture diagram for {anchor}: {prompt}"
    return f"Editorial metaphor for {anchor}: {prompt}"


def _architecture_prompt_for_role(
    role: str,
    *,
    plan: Plan,
    topic: str,
    keywords: List[str],
    section_title: str = "",
    section_goal: str = "",
) -> str:
    anchor = _topic_image_anchor(plan.blog_title, topic)
    kw = ", ".join(keywords[:6]) if keywords else topic
    base = (
        "Isometric 3D cutaway system architecture, modular glass blocks and glowing layers "
        "linked by luminous pipes, dark charcoal studio, teal and amber light, unlabeled schematic"
    )
    if role == "hero":
        thesis = plan.tasks[0].title if plan.tasks else plan.blog_title
        specific = anchor or f"modules representing {kw}"
        return (
            f"{base}. High-level hero overview for '{plan.blog_title}': {specific}. "
            f"Emphasize '{thesis}' as the central stacked structure with depth recession."
        )
    section = section_title or (plan.tasks[len(plan.tasks) // 2].title if plan.tasks else "core mechanism")
    specific = anchor or kw
    goal_bit = f" Focus: {section_goal}." if section_goal else ""
    return (
        f"{base}. Inline zoom for section '{section}': {specific}.{goal_bit} "
        "Show internal submodules and directional glow along the data path."
    )


def _default_hero_from_content(
    plan: Plan,
    topic: str,
    keywords: List[str],
    *,
    excerpt: str = "",
) -> ImageSpec:
    first = plan.tasks[0].title if plan.tasks else plan.blog_title
    if _blog_wants_architecture_visual(plan, topic, excerpt):
        visual = _architecture_prompt_for_role(
            "hero", plan=plan, topic=topic, keywords=keywords
        )
        caption = f"Architecture overview: {first}"
    else:
        kw = ", ".join(keywords[:5]) if keywords else topic
        visual = (
            f"Cinematic cover art illustrating '{first}' — visual elements suggesting {kw}, "
            "abstract glowing nodes and depth, dark charcoal, teal and amber light, no text"
        )
        caption = f"Visual metaphor: {first}"
    return ImageSpec(
        filename="hero_cover.png",
        alt=plan.blog_title,
        caption=caption,
        prompt=visual,
        target_heading="",
    )


def _default_inline_architecture_spec(
    plan: Plan,
    topic: str,
    keywords: List[str],
    *,
    section_title: str,
    section_goal: str,
) -> ImageSpec:
    slug = re.sub(r"[^\w]+", "_", section_title.lower()).strip("_")[:32] or "inline"
    return ImageSpec(
        filename=f"arch_{slug}.png",
        alt=section_title,
        caption=f"Architecture: {section_title}",
        prompt=_architecture_prompt_for_role(
            "inline",
            plan=plan,
            topic=topic,
            keywords=keywords,
            section_title=section_title,
            section_goal=section_goal,
        ),
        target_heading=section_title,
    )


def _topic_blob(blog_title: str, topic: str) -> str:
    blob = f"{blog_title} {topic}"
    for ch in ("\u2011", "\u2010", "\u2013", "\u2014"):
        blob = blob.replace(ch, "-")
    return blob.lower()


def _topic_image_anchor(blog_title: str, topic: str) -> str:
    blob = _topic_blob(blog_title, topic)
    if any(k in blob for k in ("encoder-only", "encoder only", "encoder stack")) or (
        "encoder" in blob and "only" in blob
    ):
        return (
            "tall vertical stack of identical encoder blocks with bidirectional attention glow "
            "across a token row, pooling head on top, no decoder tower, no human figures"
        )
    if any(k in blob for k in ("decoder-only", "decoder only", "autoregressive", "gpt-style")):
        return (
            "single causal decoder tower with masked self-attention, left-to-right luminous trail, "
            "no encoder column"
        )
    if any(k in blob for k in ("encoder-decoder", "encoder decoder", "seq2seq", "t5", "translation")):
        return (
            "two glass towers encoder and decoder joined by cross-attention bridge, "
            "context flowing through the bridge"
        )
    if any(k in blob for k in ("multi-head", "multi head", "multihead")):
        return (
            "parallel attention head columns merging into one output block, "
            "each head a distinct colored glow, QKV split visualized as three inlet pipes"
        )
    if any(
        k in blob
        for k in (
            "self-attention",
            "self attention",
            "attention mechanism",
            "qkv",
        )
    ):
        return (
            "square attention lattice connecting token nodes, glowing query-key-value streams, "
            "softmax glow as a heat layer, no robots or faces"
        )
    if any(k in blob for k in ("transformer", "bert", "roberta")):
        return (
            "repeating transformer layer slabs with self-attention sheet and FFN block, "
            "residual skip glow between layers"
        )
    if any(k in blob for k in ("rag", "retrieval-augmented", "retrieval augmented")):
        return (
            "left cluster of document shards feeding an embedding/index vault, vector search beam "
            "into a central LLM generator core on the right, three-stage pipeline layout"
        )
    if any(k in blob for k in ("retrieval", "vector", "embedding", "faiss", "ann index")):
        return (
            "vector index lattice with nearest-neighbor beams pulling chunks toward a query node, "
            "embedding space as a glowing grid"
        )
    if any(k in blob for k in ("agent", "agentic", "multi-agent", "langgraph")):
        return (
            "orchestrator hub with parallel worker nodes, routing edges, critic loop feedback pipe, "
            "no humanoid robots"
        )
    if any(k in blob for k in ("production", "deploy", "monitoring", "observability", "sla")):
        return (
            "production pipeline stages: ingest, retrieve, generate, eval metrics dashboards as "
            "abstract gauge panels without readable numbers"
        )
    return ""


def _enrich_image_prompt(
    prompt: str,
    blog_title: str = "",
    topic: str = "",
    keywords: List[str] | None = None,
    *,
    architecture_mode: bool = False,
    image_role: str = "hero",
    plan: Plan | None = None,
    section_title: str = "",
    section_goal: str = "",
) -> str:
    cleaned = (prompt or "").strip().rstrip(".")
    keywords = keywords or []
    architecture_mode = architecture_mode or (
        _blog_wants_architecture_visual(plan, topic) if plan else False
    )
    cleaned = _ground_prompt_in_content(cleaned, keywords, architecture_mode=architecture_mode)
    lower = cleaned.lower()

    # Readable labels / UI break diffusion; architecture *layout* is encouraged.
    label_ban = ("labeled diagram", "with labels", "text saying", "watermark", "screenshot", "ui mockup")
    if any(b in lower for b in label_ban):
        for b in label_ban:
            cleaned = re.sub(re.escape(b), "", cleaned, flags=re.IGNORECASE).strip()

    anchor = _topic_image_anchor(blog_title, topic)
    if architecture_mode and any(f in lower for f in _FANTASY_VISUAL_BAN):
        cleaned = ""

    if architecture_mode and (len(cleaned) < 24 or not any(
        k in lower for k in ("isometric", "architecture", "stack", "module", "layer", "pipeline", "block", "schematic")
    )):
        if plan:
            cleaned = _architecture_prompt_for_role(
                image_role,
                plan=plan,
                topic=topic,
                keywords=keywords,
                section_title=section_title,
                section_goal=section_goal,
            )
        elif anchor:
            cleaned = f"Isometric architecture view: {anchor}, emphasizing {', '.join(keywords[:4])}"
        else:
            cleaned = (
                "Isometric 3D modular system architecture with glowing stages and data pipes, "
                f"representing {', '.join(keywords[:4]) or topic}"
            )

    lower = cleaned.lower()
    if len(cleaned) < 20:
        if keywords:
            anchor = f"{anchor} emphasizing {', '.join(keywords[:4])}" if anchor else (
                f"modules for {', '.join(keywords[:4])}"
            )
        cleaned = anchor or cleaned

    if anchor and anchor.lower()[:36] not in lower:
        cleaned = f"{cleaned}. {anchor}"

    suffix = IMAGE_ARCHITECTURE_SUFFIX if architecture_mode else IMAGE_STYLE_SUFFIX
    if "no text" not in lower:
        cleaned = cleaned + suffix
    return cleaned


def _parse_global_image_plan(raw_text: str) -> GlobalImagePlan:
    """Parse LLM JSON into GlobalImagePlan (tolerates bare arrays / minor schema drift)."""
    import json as _json

    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text.strip())
    data = _json.loads(text)
    if isinstance(data, list):
        data = {"images": data}
    items = data.get("images", []) if isinstance(data, dict) else []
    specs: List[ImageSpec] = []
    for item in items[:2]:
        if not isinstance(item, dict):
            continue
        item = {**item}
        item.setdefault("filename", "hero_cover.png")
        item.setdefault("alt", "")
        item.setdefault("caption", "")
        item.setdefault("target_heading", "")
        item.setdefault("size", "1024x1024")
        item.setdefault("quality", "medium")
        if not item.get("prompt"):
            continue
        specs.append(ImageSpec(**item))
    return GlobalImagePlan(images=specs)


def _invoke_global_image_plan(messages: List) -> GlobalImagePlan:
    """
    Groq + LangChain may fail on default function-calling for GlobalImagePlan
    (functions.GlobalImagePlan vs GlobalImagePlan). Prefer json_mode + manual parse.
    """
    json_hint = (
        "\n\nRespond with a single JSON object ONLY, shape:\n"
        '{"images": [{"filename": "hero_cover.png", "alt": "...", "caption": "...", '
        '"prompt": "...", "target_heading": "", "size": "1024x1024", "quality": "medium"}]}\n'
        "Use at most 2 items in images."
    )
    msgs = list(messages)
    if msgs and isinstance(msgs[0], SystemMessage):
        msgs = [SystemMessage(content=msgs[0].content + json_hint)] + msgs[1:]
    else:
        msgs = [SystemMessage(content=DECIDE_IMAGES_SYSTEM + json_hint)] + msgs

    try:
        raw_text = _groq_json_text(llm_fast, msgs, label="GlobalImagePlan")
        return _parse_global_image_plan(raw_text)
    except Exception as e:
        print(f"GlobalImagePlan JSON failed ({e}); using deterministic hero fallback.")
        return GlobalImagePlan(images=[])


def decide_images(state: State) -> dict:
    plan = state["plan"]
    topic = state.get("topic") or ""
    merged = state.get("merged_md") or ""
    excerpt = _draft_excerpt_for_images(merged)
    keywords = _content_keywords(plan, topic, excerpt)
    mid_task = _mid_section_task(plan)
    mid_heading = mid_task.title if mid_task else ""
    mid_goal = mid_task.goal if mid_task else ""
    architecture_mode = _blog_wants_architecture_visual(plan, topic, excerpt)
    visual_mode = "architecture" if architecture_mode else "editorial"

    image_plan = _invoke_global_image_plan([
        SystemMessage(content=DECIDE_IMAGES_SYSTEM),
        HumanMessage(content=(
            f"TOPIC: {topic}\n"
            f"TITLE: {plan.blog_title}\n"
            f"AUDIENCE: {plan.audience}\n"
            f"TONE: {plan.tone}\n"
            f"VISUAL_MODE: {visual_mode}\n"
            f"BLOG_KIND: {plan.blog_kind}\n\n"
            f"SECTION OUTLINE:\n{_plan_outline(plan)}\n\n"
            f"KEY TERMS (use at least two per image prompt): {', '.join(keywords) or topic}\n\n"
            f"MID-SECTION for image #2: \"{mid_heading}\" — {mid_goal}\n"
            f"Set image #2 target_heading exactly to: {mid_heading!r}\n"
            + (
                "Image #2 MUST be an isometric architecture zoom for that mid-section.\n\n"
                if architecture_mode
                else "\n"
            )
            + f"DRAFT EXCERPT — derive visuals from THIS text:\n{excerpt}"
        )),
    ])

    images = list(image_plan.images or [])

    if not images:
        images = [_default_hero_from_content(plan, topic, keywords, excerpt=excerpt)]
    elif architecture_mode and len(images) == 1 and mid_heading:
        images.append(
            _default_inline_architecture_spec(
                plan, topic, keywords, section_title=mid_heading, section_goal=mid_goal
            )
        )

    enriched: List[ImageSpec] = []
    for i, img in enumerate(images[:2]):
        data = img.model_dump() if hasattr(img, "model_dump") else dict(img)
        role = "hero" if i == 0 else "inline"
        data["prompt"] = _enrich_image_prompt(
            data.get("prompt", ""),
            plan.blog_title,
            topic,
            keywords=keywords,
            architecture_mode=architecture_mode,
            image_role=role,
            plan=plan,
            section_title=mid_heading if i == 1 else "",
            section_goal=mid_goal if i == 1 else "",
        )
        if i == 0 and not data.get("filename"):
            data["filename"] = "hero_cover.png"
        if i == 1:
            if mid_heading:
                data["target_heading"] = mid_heading
            if not (data.get("caption") or "").strip() and mid_heading:
                prefix = "Architecture" if architecture_mode else "Visual metaphor"
                data["caption"] = f"{prefix}: {mid_heading}"
        enriched.append(ImageSpec(**data))

    return {
        "md_with_placeholders": state["merged_md"],
        "image_specs": [img.model_dump() for img in enriched],
    }


# -------------------------------
#  Image pipeline (Pollinations + polished cover overlay)
# -------------------------------

from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from io import BytesIO
import textwrap


from blogforge.image_providers import generate_image as _fetch_blog_image


def _editorial_placeholder_cover(
    seed_text: str,
    title: str = "",
    *,
    include_title: bool = True,
) -> Image.Image:
    """Polished local cover when Pollinations is down — not a raw color oval."""
    w, h = 1280, 720
    hval = sum(ord(c) for c in (seed_text or title)) % 360
    base = Image.new("RGBA", (w, h), (13, 15, 18, 255))
    draw = ImageDraw.Draw(base)
    # Teal–charcoal vertical gradient
    for y in range(h):
        t = y / h
        r = int(12 + 18 * t)
        g = int(22 + 45 * t + (hval % 20))
        b = int(32 + 55 * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b, 255))
    # Soft “glass panel” accents
    for i, alpha in enumerate((42, 28, 18)):
        ox = int(w * (0.15 + 0.12 * i))
        oy = int(h * (0.18 + 0.08 * i))
        draw.rounded_rectangle(
            (ox, oy, ox + w // 3, oy + h // 2),
            radius=28,
            fill=(120, 180, 200, alpha),
        )
    draw.ellipse((w // 3, h // 5, 2 * w // 3, 4 * h // 5), fill=(232, 201, 122, 22))
    # Amber accent line
    draw.line([(int(w * 0.08), h - 120), (int(w * 0.35), h - 120)], fill=(232, 201, 122, 200), width=3)

    if include_title and title:
        font_title = _load_font(max(32, w // 26))
        margin = int(w * 0.08)
        max_text_width = w - 2 * margin
        display = " ".join(title.split()[:12])
        lines = _wrap_text(display, font_title, draw, max_text_width)[:3]
        y = h - margin - len(lines) * 44
        for line in lines:
            draw.text((margin + 2, y + 2), line, font=font_title, fill=(0, 0, 0, 160))
            draw.text((margin, y), line, font=font_title, fill=(245, 247, 250, 255))
            y += 44
    return base


def generate_flux_image(
    prompt: str,
    *,
    allow_placeholder: bool = False,
) -> tuple[Image.Image, bool]:
    """Backward-compatible wrapper around :func:`blogforge.image_providers.generate_image`."""
    try:
        return _fetch_blog_image(prompt), False
    except Exception:
        if allow_placeholder:
            from blogforge.image_providers import shorten_prompt_for_pollinations

            slug = shorten_prompt_for_pollinations(prompt)
            return _editorial_placeholder_cover(slug, include_title=False), True
        raise


def _load_font(size: int) -> ImageFont.ImageFont:
    # Prefer fonts that look editorial on Windows; fall back gracefully.
    candidates = [
        "segoeui.ttf",
        "SegoeUI.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _wrap_text(text: str, font: ImageFont.ImageFont, draw: ImageDraw.ImageDraw, max_width: int) -> List[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines[:4]  # never more than 4 lines on a cover


def add_cover_overlay(image: Image.Image, title: str, subtitle: str = "") -> Image.Image:
    """Soft magazine-style cover: gradient veil + wrapped title (not a hard black bar)."""
    image = image.convert("RGBA")
    # Slight contrast/color polish before overlay.
    image = ImageEnhance.Contrast(image).enhance(1.08)
    image = ImageEnhance.Color(image).enhance(1.12)

    W, H = image.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Soft bottom-to-mid gradient (no hard rectangle edge).
    gradient_top = int(H * 0.45)
    for y in range(gradient_top, H):
        t = (y - gradient_top) / max(1, (H - gradient_top))
        alpha = int(30 + 190 * (t ** 1.4))
        draw.line([(0, y), (W, y)], fill=(8, 10, 14, alpha))

    font_title = _load_font(max(36, W // 22))
    font_sub = _load_font(max(20, W // 42))

    margin = int(W * 0.05)
    max_text_width = W - 2 * margin
    # Prefer a readable short title — keep up to ~10 words.
    display_title = " ".join((title or "").split()[:10]) or "BlogForge"
    title_lines = _wrap_text(display_title, font_title, draw, max_text_width)

    # Measure block height so we can bottom-align nicely.
    line_gap = 8
    title_block_h = 0
    for line in title_lines:
        bbox = draw.textbbox((0, 0), line, font=font_title)
        title_block_h += (bbox[3] - bbox[1]) + line_gap
    sub_h = 0
    if subtitle:
        sub_lines = _wrap_text(subtitle, font_sub, draw, max_text_width)
        for line in sub_lines:
            bbox = draw.textbbox((0, 0), line, font=font_sub)
            sub_h += (bbox[3] - bbox[1]) + 4
    else:
        sub_lines = []

    y = H - margin - sub_h - title_block_h - 12
    for line in title_lines:
        # Soft shadow for readability on bright regions.
        draw.text((margin + 2, y + 2), line, font=font_title, fill=(0, 0, 0, 140))
        draw.text((margin, y), line, font=font_title, fill=(245, 247, 250, 255))
        bbox = draw.textbbox((0, 0), line, font=font_title)
        y += (bbox[3] - bbox[1]) + line_gap

    if sub_lines:
        y += 6
        for line in sub_lines[:2]:
            draw.text((margin + 1, y + 1), line, font=font_sub, fill=(0, 0, 0, 120))
            draw.text((margin, y), line, font=font_sub, fill=(200, 210, 220, 230))
            bbox = draw.textbbox((0, 0), line, font=font_sub)
            y += (bbox[3] - bbox[1]) + 4

    combined = Image.alpha_composite(image, overlay)
    # Tiny sharpen after composite for a crisper cover look.
    return combined.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.2, percent=80, threshold=2))


def add_text_overlay(image: Image.Image, title: str, subtitle: str = ""):
    """Backward-compatible alias used by older call sites / tests."""
    return add_cover_overlay(image, title, subtitle)


def _sd_generate_image(
    prompt: str,
    output_path: Path,
    title: str = "",
    subtitle: str = "",
    with_overlay: bool = True,
) -> bool:
    """Return True only when a real remote image was saved and is large enough to embed."""
    try:
        img, is_placeholder = generate_flux_image(prompt, allow_placeholder=False)
    except Exception as e:
        print(f"Image generation failed for {output_path.name}: {e}")
        return False

    if is_placeholder:
        print(f"Skipping {output_path.name}: no usable image from API.")
        return False

    try:
        if with_overlay and title:
            img = add_cover_overlay(img, title, subtitle="")
        else:
            img = ImageEnhance.Contrast(img.convert("RGB")).enhance(1.05)
        if img.mode == "RGBA":
            img = img.convert("RGB")
        img.save(output_path, quality=92, format="PNG")
        size = output_path.stat().st_size if output_path.exists() else 0
        if size < MIN_EMBED_IMAGE_BYTES:
            print(
                f"Skipping {output_path.name}: file too small ({size} bytes) — likely not real artwork."
            )
            output_path.unlink(missing_ok=True)
            return False
        return True
    except Exception as e:
        print(f"Image save failed for {output_path.name}: {e}")
        output_path.unlink(missing_ok=True)
        return False


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    name = name.replace("–", "-").replace("—", "-").strip().strip(".")
    return name or "output"
    
# -------------------------------
# 4. Generate + Place Images
# -------------------------------

def generate_and_place_images(state: State) -> dict:

    plan = state["plan"]

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []

    # Skip images if none
    if not image_specs:
        # IMPORTANT: use sanitize_filename() here, not the raw title. Titles
        # routinely contain characters like ':' that are illegal in Windows
        # filenames. Writing them raw doesn't raise an error on Windows/NTFS —
        # it silently truncates at the illegal character and creates a
        # different, empty file, silently losing the blog content on disk.
        md = normalize_math_delimiters(md)
        BLOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = blog_markdown_path(sanitize_filename(plan.blog_title))
        out_path.write_text(md, encoding="utf-8")
        try:
            memory_store.save_memory({
                "topic": state.get("topic", plan.blog_title),
                "blog_title": plan.blog_title,
                "audience": plan.audience,
                "tone": plan.tone,
                "blog_kind": plan.blog_kind,
                "quality_score": state.get("quality_score", 100.0),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as e:
            print(f"Memory write failed (non-blocking): {e}")
        return {"final": md}

    BLOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images_dir = blog_images_dir()
    images_dir.mkdir(parents=True, exist_ok=True)

    surviving_specs: List[dict] = []
    for i, spec in enumerate(image_specs):
        filename = spec["filename"]
        out_path = images_dir / filename
        heading = spec.get("target_heading", "")

        try:
            # Hero (first) image gets the magazine-style title overlay.
            # Secondary images stay clean — overlay often makes them look cluttered.
            ok = _sd_generate_image(
                spec["prompt"], out_path,
                title=plan.blog_title if i == 0 else "",
                subtitle=spec.get("caption", "") if i == 0 else "",
                with_overlay=(i == 0),
            )
            # CRITICAL: only embed an <img> tag when the file actually exists on
            # disk. Pollinations (and similar free endpoints) can return 402 /
            # empty responses — previously we still wrote dead links into the
            # Markdown, which broke the exported .md even though the UI handled
            # the missing file gracefully.
            if not ok:
                print(f"Skipping image embed for {filename} (generation failed)")
                continue

            img_md = f"""
<p align="center">
  <img src="images/{filename}" width="600"/>
</p>
<p align="center"><em>{spec['caption']}</em></p>
"""

            # Place after the target heading
            if heading and f"## {heading}" in md:
                md = md.replace(f"## {heading}", f"## {heading}\n\n{img_md}\n\n")
            else:
                # Fallback: put it at the very top under the H1
                md = re.sub(r"(# .*?\n)", rf"\1\n{img_md}\n\n", md, count=1)

            surviving_specs.append(spec)

        except Exception as e:
            # graceful fallback (no blocking)
            print(f"Image generation failed: {e}")

    # Keep image_specs in sync with what was actually written so the UI Images
    # tab doesn't show phantom entries for failed generations.
    image_specs = surviving_specs

    md = normalize_math_delimiters(md)
    blog_markdown_path(sanitize_filename(plan.blog_title)).write_text(md, encoding="utf-8")

    # --- Long-term memory: remember this run for future topically-related runs ---
    try:
        memory_store.save_memory({
            "topic": state.get("topic", plan.blog_title),
            "blog_title": plan.blog_title,
            "audience": plan.audience,
            "tone": plan.tone,
            "blog_kind": plan.blog_kind,
            "quality_score": state.get("quality_score", 100.0),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as e:
        print(f"Memory write failed (non-blocking): {e}")

    return {"final": md, "image_specs": image_specs}
    
# build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("critic", critic_node)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "critic")
reducer_graph.add_edge("critic", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

reducer_subgraph

# -----------------------------
# 9) Build graphs
#
# Three compiled graphs are exposed:
#   - app         : full single-shot pipeline (router -> ... -> reducer).
#                   Used for the CLI runner and for "auto" mode in the UI.
#   - plan_app    : router -> (research) -> orchestrator only. Stops once a
#                   Plan exists, so a human can review/edit it before any
#                   writing happens (human-in-the-loop approval gate).
#   - writing_app : worker fanout -> reducer (critic + images). Resumes from
#                   an (optionally edited) approved Plan produced by plan_app.
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout)
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()

# --- Phase 1: plan only (human-in-the-loop approval gate stops here) ---
planning_graph = StateGraph(State)
planning_graph.add_node("router", router_node)
planning_graph.add_node("research", research_node)
planning_graph.add_node("orchestrator", orchestrator_node)
planning_graph.add_edge(START, "router")
planning_graph.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
planning_graph.add_edge("research", "orchestrator")
planning_graph.add_edge("orchestrator", END)
plan_app = planning_graph.compile()

# --- Phase 2: write from an approved (possibly human-edited) plan ---
writing_graph = StateGraph(State)
writing_graph.add_node("worker", worker_node)
writing_graph.add_node("reducer", reducer_subgraph)
writing_graph.add_conditional_edges(START, fanout)
writing_graph.add_edge("worker", "reducer")
writing_graph.add_edge("reducer", END)
writing_app = writing_graph.compile()


# -----------------------------
# 10) Runners
# FIX: Always pass ALL required State keys to *_app.invoke().
# Missing keys cause KeyError inside nodes.
# -----------------------------
def default_initial_state(topic: str) -> dict:
    return {
        "topic": topic,
        "mode": "",           # will be set by router_node
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
        "memory_context": [],
        "critic_report": [],
        "quality_score": 0.0,
        "revision_count": 0,
    }


def run(topic: str) -> dict:
    """Single-shot full pipeline — no human approval pause. Used by the CLI / tests."""
    return app.invoke(default_initial_state(topic))


def run_plan(topic: str) -> dict:
    """Phase 1 only: produces a Plan for human review before any writing happens."""
    return plan_app.invoke(default_initial_state(topic))


def run_writing(state: dict) -> dict:
    """Phase 2: continues from a state dict whose 'plan' has been approved/edited."""
    return writing_app.invoke(state)


# FIX: Last cell — use run() helper which initialises all required state keys.
if __name__ == "__main__":
    pipeline_result = run("Self Attention in Transformer Architecture")
    print(pipeline_result["final"])
    print("\n--- Quality / groundedness score:", pipeline_result.get("quality_score"))
    print("--- Memory records stored so far:", memory_store.memory_count())
