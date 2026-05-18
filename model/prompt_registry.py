"""Centralized prompt lookup.

All dataset-specific prompt selection lives here so callers never see a
``v1`` / ``v2`` suffix or an ``if data_name == "..."`` branch. They just
call e.g. ``prompts.event_extract("locomo")`` and get the right string.

``longmemeval_s`` and ``longmemeval_m`` share the same prompts and are
folded to a single sub-directory internally.
"""

import os
from functools import lru_cache

_INSTR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "instructions")


def _ds_tag(data_name: str) -> str:
    if not data_name:
        raise ValueError("data_name is required")
    if data_name.startswith("longmemeval"):
        return "longmemeval"
    if data_name in ("locomo", "perltqa"):
        return data_name
    raise ValueError(f"unsupported data_name: {data_name!r}")


@lru_cache(maxsize=None)
def _load(*path_parts: str) -> str:
    with open(os.path.join(_INSTR_DIR, *path_parts), "r", encoding="utf-8") as f:
        return f.read()


def event_extract(data_name: str) -> str:
    """Doc-side EM event-element extraction prompt."""
    return _load(_ds_tag(data_name), "event_extract.md")


def query_event_extract(data_name: str) -> str:
    """Query-side EM event-element extraction prompt."""
    return _load(_ds_tag(data_name), "query_event_extract.md")


def pm_doc2query(data_name: str) -> str:
    """PM reverse-expansion prompt (hypothetical queries per memory)."""
    return _load(_ds_tag(data_name), "pm_doc2query.md")


def hyde_memory_gen(data_name: str) -> str:
    """HyDE prompt; longmemeval uses the user/assistant variant, the
    others use the user/user variant."""
    fname = (
        "user_assistant_memory_gen.md"
        if data_name.startswith("longmemeval")
        else "user_user_memory_gen.md"
    )
    return _load("common", fname)


def memory_answer_with_ref() -> str:
    """Generation Stage 1: answer + memory reference selection."""
    return _load("common", "memory_answer_with_ref.md")


def response_generation_dated() -> str:
    """Generation Stage 2: re-answer from selected memories."""
    return _load("common", "response_generation_dated.md")


def llm_judge() -> str:
    """GPT-5.2 LLM-as-judge prompt."""
    return _load("common", "llm_judge.md")


class _PromptsNamespace:
    """Convenience namespace: ``prompts.event_extract(ds)`` etc."""

    event_extract = staticmethod(event_extract)
    query_event_extract = staticmethod(query_event_extract)
    pm_doc2query = staticmethod(pm_doc2query)
    hyde_memory_gen = staticmethod(hyde_memory_gen)
    memory_answer_with_ref = staticmethod(memory_answer_with_ref)
    response_generation_dated = staticmethod(response_generation_dated)
    llm_judge = staticmethod(llm_judge)


prompts = _PromptsNamespace()
