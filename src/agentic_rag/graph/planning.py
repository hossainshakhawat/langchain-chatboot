"""Pure planning functions: no I/O, no provider package."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence

from agentic_rag.graph.parsing import clean_questions
from agentic_rag.graph.prompts import NOT_FOUND
from agentic_rag.graph.state import AgentTask
from agentic_rag.types import AgentResult, Citation, RetrievedChunk

MARKER = re.compile(r" ?\[(\d{1,3})\]")
_NOT_FOUND = re.compile(rf"^\W*{NOT_FOUND}\b", re.IGNORECASE)


def normalize_plan(
    sub_questions: Sequence[str], *, question: str, max_subquestions: int, round: int = 0
) -> list[AgentTask]:
    """Cap and dedupe; nothing usable falls back to one task holding the original question."""
    cleaned = clean_questions(sub_questions, max_subquestions) or [question.strip() or question]
    return [
        AgentTask(task_id=f"r{round}-{i}", round=round, index=i, sub_question=text) for i, text in enumerate(cleaned)
    ]


def _task_order(result: AgentResult) -> tuple[int, int]:
    tail = result.task_id.rsplit("-", 1)[-1]
    return result.round, int(tail) if tail.isdigit() else 0


def merge_context(results: Sequence[AgentResult], *, max_chunks: int, max_tokens: int) -> list[RetrievedChunk]:
    """Dedupe by chunk_id (best score), round-robin across sub-questions, then order by score and chunk_id."""
    ordered = sorted((r for r in results if r.status == "ok"), key=_task_order)
    best: dict[str, tuple[float, int]] = {}
    for position, result in enumerate(ordered):
        for chunk in result.chunks:
            if chunk.relevant is False:
                continue
            if chunk.chunk_id not in best or chunk.score > best[chunk.chunk_id][0]:
                best[chunk.chunk_id] = (chunk.score, position)
    queues: list[list[RetrievedChunk]] = []
    for position, result in enumerate(ordered):
        mine = {
            c.chunk_id: c
            for c in result.chunks
            if c.relevant is not False and best[c.chunk_id] == (c.score, position)
        }
        queues.append(sorted(mine.values(), key=lambda c: (-c.score, c.chunk_id)))
    selected: list[RetrievedChunk] = []
    tokens, rank = 0, 0
    while len(selected) < max_chunks and any(rank < len(q) for q in queues):
        for queue in queues:
            if rank >= len(queue) or len(selected) >= max_chunks:
                continue
            cost = max(1, len(queue[rank].text) // 4)
            if tokens + cost > max_tokens:
                continue  # skip this chunk; smaller ones further down may still fit (nothing fits -> empty -> abstain)
            selected.append(queue[rank])
            tokens += cost
        rank += 1
    return sorted(selected, key=lambda c: (-c.score, c.chunk_id))


def source_of(chunk: RetrievedChunk) -> str:
    return str(chunk.metadata.get("source_uri") or chunk.metadata.get("title") or chunk.doc_id)


def page_of(chunk: RetrievedChunk) -> int | None:
    page = chunk.metadata.get("page")
    return page if isinstance(page, int) and not isinstance(page, bool) else None


def snippet(text: str, limit: int = 300) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def render_sources(chunks: Sequence[RetrievedChunk]) -> str:
    """Numbered ``<source>`` fences. Chunk text is escaped, so it cannot close or forge a fence."""
    blocks = []
    for n, chunk in enumerate(chunks, start=1):
        page = page_of(chunk)
        attrs = f'n="{n}" source="{html.escape(source_of(chunk), quote=True)}"'
        if page is not None:
            attrs += f' page="{page}"'
        blocks.append(f"<source {attrs}>\n{html.escape(chunk.text, quote=False)}\n</source>")
    return "\n".join(blocks)


def strip_invalid_markers(text: str, *, valid: int) -> tuple[str, list[int]]:
    """Drop ``[n]`` markers that name a source that was not given; return the cleaned text and used numbers."""
    used: set[int] = set()

    def keep(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= valid:
            used.add(n)
            return match.group(0)
        return ""

    return MARKER.sub(keep, text), sorted(used)


def has_substance(text: str) -> bool:
    """False for an answer that is only citation markers and punctuation: it says nothing."""
    return any(ch.isalnum() for ch in MARKER.sub("", text))


def is_not_found(text: str) -> bool:
    """True when the model refused with the sentinel the prompt asks for (it must come first)."""
    return _NOT_FOUND.match(text.strip()) is not None


def citation_for(n: int, chunk: RetrievedChunk, snippet_chars: int = 300) -> Citation:
    return Citation(
        n=n,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        source=source_of(chunk),
        page=page_of(chunk),
        snippet=snippet(chunk.text, snippet_chars),
    )


def build_citations(chunks: Sequence[RetrievedChunk], used: Sequence[int]) -> list[Citation]:
    return [citation_for(n, chunks[n - 1]) for n in sorted(set(used)) if 1 <= n <= len(chunks)]


def extractive_answer(
    chunks: Sequence[RetrievedChunk], *, max_chunks: int, snippet_chars: int = 300
) -> tuple[str, list[Citation]]:
    """Numbered excerpts with source and page, no model call. ``citations[i]`` belongs to excerpt ``i + 1``."""
    lines: list[str] = []
    citations: list[Citation] = []
    for n, chunk in enumerate(chunks[:max_chunks], start=1):
        citation = citation_for(n, chunk, snippet_chars)
        where = f"{citation.source} (p. {citation.page})" if citation.page is not None else citation.source
        lines.append(f"[{n}] {where}: {citation.snippet}")
        citations.append(citation)
    return "\n".join(lines), citations
