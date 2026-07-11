"""
research_planner.py
-------------------
Turn a free-form research prompt into a structured list of search queries
ready to feed to the arxiv / semantic-scholar downloaders.

Loop shape (generate → critique → refine):
    1. GENERATE  — propose an initial JSON query list from the user prompt.
    2. CRITIQUE  — ask the same LLM to score the list and flag gaps,
                   redundancy, or overly broad queries. The critique text
                   is appended to a scratchpad ("memory") so each round
                   sees the full revision history.
    3. REFINE    — produce a new JSON list that addresses the critique.
    Repeat up to `max_iterations` times, or stop early when the critique
    judges the list "good".

Output shape (each item):
    {
        "query":         "transformer architectures for time series",
        "rationale":     "Core technique; needed to ground later sub-topics.",
        "engine_hints":  ["arxiv", "semanticscholar"]
    }

The agent writes the final list to disk as JSON and returns the parsed list.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from ..llm_entrypoints import LLMBackend, Message, get_llm


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """You are a research-planning assistant. Your job is to turn a \
user's high-level research prompt into a concise, non-overlapping list of \
search-engine queries that, taken together, would surface the most relevant \
academic papers.

Hard rules:
- Output ONLY valid JSON (a single JSON array), no commentary, no markdown fences.
- Each item MUST have keys: "query" (string), "rationale" (string, <= 25 words),
  "engine_hints" (array of strings; subset of: {engines_csv}).
- Prefer 4-8 queries total unless the user asks otherwise. Each query should
  cover a distinct angle (core technique, application, evaluation, related work).
- Queries should be 3-4 keywords. No full sentences. No quotation marks around
  the whole query."""


def _system_prompt(engines: list[str]) -> str:
    """Render SYSTEM_PROMPT_TEMPLATE with the actual engine list for this run.

    Keeping the engine names out of a constant means swapping the engine list
    in main.py (e.g. dropping `arxiv` for `arxiv_browser`) automatically
    flows into what the LLM is told are valid `engine_hints` values.
    """
    csv = ", ".join(f'"{e}"' for e in engines)
    return SYSTEM_PROMPT_TEMPLATE.format(engines_csv=csv)

GENERATE_USER_TEMPLATE = """Research prompt:
\"\"\"{prompt}\"\"\"

Target query count: {target_count}
Available search engines: {engines}

Produce the initial JSON array of queries now."""

CRITIQUE_SYSTEM_PROMPT = """You are reviewing a draft list of academic search \
queries. Identify concrete problems: redundancy, missing angles, queries that \
are too broad/narrow, wrong engine hints, or anything that would waste API \
calls. Be specific and brief.

End your reply with a single line that is exactly either:
    VERDICT: GOOD
    VERDICT: NEEDS_REVISION"""

CRITIQUE_USER_TEMPLATE = """Original research prompt:
\"\"\"{prompt}\"\"\"

Current draft (iteration {iteration}):
{draft_json}

Critique it."""

REFINE_USER_TEMPLATE = """Original research prompt:
\"\"\"{prompt}\"\"\"

Previous draft:
{draft_json}

Critique of previous draft:
{critique}

Produce a revised JSON array that addresses the critique. Same schema as before. \
JSON only."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PlannerMemory:
    """Scratchpad recording every draft + critique across iterations."""

    user_prompt: str
    drafts:    list[list[dict]] = field(default_factory=list)
    critiques: list[str]        = field(default_factory=list)

    def latest_draft(self) -> list[dict]:
        return self.drafts[-1]

    def add_draft(self, draft: list[dict]) -> None:
        self.drafts.append(draft)

    def add_critique(self, critique: str) -> None:
        self.critiques.append(critique)


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json_array(text: str) -> list[dict]:
    """Pull a JSON array out of an LLM reply, tolerant of stray prose / fences.

    Tries, in order:
      1. Strip ```json ... ``` fences if present.
      2. json.loads the trimmed string.
      3. Fall back to the first '[' ... matching ']' slice.

    Raises ValueError if no parseable array is found.
    """
    candidate = text.strip()

    fence_match = _FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback: locate the first balanced [...] substring.
        start = candidate.find("[")
        end   = candidate.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"No JSON array found in LLM reply:\n{text[:500]}")
        parsed = json.loads(candidate[start : end + 1])

    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON array, got {type(parsed).__name__}")

    return parsed


def _resolve_engine_hint(hint: str, allowed: list[str]) -> str | None:
    """Map a raw LLM hint string to an actual engine in *allowed*, or None.

    Exact match wins. Otherwise an arxiv-family alias falls back to any
    allowed engine whose name also starts with "arxiv" — so a stray
    `"arxiv"` from the LLM still routes when only `"arxiv_browser"` is
    available, instead of being silently dropped (which is what made the
    browser engine get skipped on every query).
    """
    if hint in allowed:
        return hint
    if hint.startswith("arxiv"):
        for cand in allowed:
            if cand.startswith("arxiv"):
                return cand
    return None


def _validate_query_items(items: list[dict], allowed_engines: list[str]) -> list[dict]:
    """Drop items missing required fields; normalise engine_hints.

    Hints are de-aliased against *allowed_engines* (see _resolve_engine_hint)
    and de-duplicated while preserving the order the LLM produced. If no
    hint survives, we fall back to *all* allowed engines so the query is
    still tried somewhere — never silently dropped.
    """
    cleaned: list[dict] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            continue

        raw_hints = item.get("engine_hints") or []
        if isinstance(raw_hints, str):
            raw_hints = [raw_hints]

        resolved: list[str] = []
        for h in raw_hints:
            if not isinstance(h, str):
                continue
            r = _resolve_engine_hint(h, allowed_engines)
            if r and r not in resolved:
                resolved.append(r)

        if not resolved:
            resolved = list(allowed_engines)

        cleaned.append({
            "query":        query.strip(),
            "rationale":    str(item.get("rationale", "")).strip(),
            "engine_hints": resolved,
        })

    return cleaned


# ---------------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------------

def _generate(llm: LLMBackend, prompt: str, target_count: int, engines: list[str]) -> str:
    messages: list[Message] = [
        {"role": "system", "content": _system_prompt(engines)},
        {"role": "user",   "content": GENERATE_USER_TEMPLATE.format(
            prompt=prompt,
            target_count=target_count,
            engines=", ".join(engines),
        )},
    ]
    return llm.chat(messages, temperature=0.4)


def _critique(llm: LLMBackend, prompt: str, draft: list[dict], iteration: int) -> str:
    messages: list[Message] = [
        {"role": "system", "content": CRITIQUE_SYSTEM_PROMPT},
        {"role": "user",   "content": CRITIQUE_USER_TEMPLATE.format(
            prompt=prompt,
            iteration=iteration,
            draft_json=json.dumps(draft, indent=2, ensure_ascii=False),
        )},
    ]
    return llm.chat(messages, temperature=0.3)


def _refine(
    llm:      LLMBackend,
    prompt:   str,
    draft:    list[dict],
    critique: str,
    engines:  list[str],
) -> str:
    messages: list[Message] = [
        {"role": "system", "content": _system_prompt(engines)},
        {"role": "user",   "content": REFINE_USER_TEMPLATE.format(
            prompt=prompt,
            draft_json=json.dumps(draft, indent=2, ensure_ascii=False),
            critique=critique,
        )},
    ]
    return llm.chat(messages, temperature=0.4)


def _is_good_verdict(critique: str) -> bool:
    """True if critique ends with `VERDICT: GOOD` (case/whitespace tolerant)."""
    for line in reversed(critique.strip().splitlines()):
        line = line.strip().upper()
        if line.startswith("VERDICT:"):
            return "GOOD" in line
    return False


def plan_queries(
    user_prompt: str,
    llm_name: str = "lmstudio",
    *,
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    engines: list[str] | None = None,
    target_count: int = 6,
    max_iterations: int = 3,
    output_path: str = "./resources/research_plan.json",
    verbose: bool = True,
) -> list[dict]:
    """Run the planner loop and persist the resulting query list.

    Args:
        user_prompt:    The high-level research question driving the search.
        llm_name:       Backend name for `llm_entrypoints.get_llm`.
        llm_model:      Optional model id forwarded to the backend. None keeps
                        the backend's own default model.
        llm_base_url:   Optional server URL forwarded to the backend. None keeps
                        the backend's own default endpoint.
        engines:        Engines the planner may target. Defaults to both.
        target_count:   Suggested number of queries to aim for.
        max_iterations: Hard cap on refine loops. Loop exits early on GOOD verdict.
        output_path:    Where to write the final JSON list.
        verbose:        Print progress to stdout.

    Returns:
        The validated list of query dicts that was written to disk.
    """
    if engines is None:
        engines = ["arxiv", "semanticscholar"]

    # Only forward overrides that were actually supplied so the backend's own
    # defaults stay authoritative when the caller doesn't care.
    backend_kwargs: dict = {}
    if llm_model is not None:
        backend_kwargs["model"] = llm_model
    if llm_base_url is not None:
        backend_kwargs["base_url"] = llm_base_url

    llm    = get_llm(llm_name, **backend_kwargs)
    memory = PlannerMemory(user_prompt=user_prompt)

    # ── Iteration 0: initial generation ───────────────────────────────────
    if verbose:
        print(f"[planner] generating initial draft (target {target_count} queries)...")
    raw   = _generate(llm, user_prompt, target_count, engines)
    draft = _validate_query_items(_extract_json_array(raw), engines)
    memory.add_draft(draft)
    if verbose:
        print(f"[planner] iter 0: {len(draft)} queries")

    # ── Critique + refine loop ────────────────────────────────────────────
    for iteration in range(1, max_iterations + 1):
        critique = _critique(llm, user_prompt, memory.latest_draft(), iteration)
        memory.add_critique(critique)

        if _is_good_verdict(critique):
            if verbose:
                print(f"[planner] iter {iteration}: critique verdict GOOD — stopping")
            break

        if verbose:
            print(f"[planner] iter {iteration}: critique flagged issues — refining")
        raw   = _refine(llm, user_prompt, memory.latest_draft(), critique, engines)
        draft = _validate_query_items(_extract_json_array(raw), engines)
        memory.add_draft(draft)

    final = memory.latest_draft()

    # ── Persist ───────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"[planner] wrote {len(final)} queries to {output_path}")

    return final


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    queries = plan_queries(
        user_prompt="Multi-agent reinforcement learning for traffic signal control",
        llm_name="lmstudio",
        target_count=5,
        max_iterations=2,
    )
    print(json.dumps(queries, indent=2))
