"""Direct owner writes, with labels and atomic facts drafted by Memory."""

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID

from pydantic import Field
from sqlalchemy import select

from spine.agent_prompts import edited_prompt_hint, memory_wording
from spine.contracts import MemoryUnit
from spine.curation.provider import MemoryModelError
from spine.db.models import MemoryUnit as StoredMemory
from spine.embeddings import EmbeddingProviderError
from spine.extraction.facts import (
    REMEMBER_SPLIT_GUIDANCE,
    RememberDraft,
    RememberSplitCandidate,
    RememberSplitDraft,
    RepairFailed,
    checked_facts,
    fact_problems,
)
from spine.extraction.model import FactBudgetExceeded, FactInput, fact_job
from spine.memory.service import (
    CreateMemoryCommand,
    DuplicateMemoryError,
    LabelConflictError,
    MemoryNotFoundError,
    PatchMemoryCommand,
    RevisionConflictError,
    SearchMemoriesQuery,
    SimilarMemories,
    SplitMemoryChild,
    SplitMemoryCommand,
    contract_memory_from_row,
)
from spine.tokens import cl100k_token_count


class RememberInput(FactInput):
    text: str
    project_key: str | None = None
    origin_path: str | None = None
    origin_location: str | None = None
    force: bool = False
    remember_split_timeout_seconds: float = Field(default=180, gt=0, allow_inf_nan=False)


@dataclass
class RememberResult:
    ok: bool
    message: str
    memory_id: UUID | None = None
    label: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    limit_reached: str | None = None


async def remember(extractor, body):
    source = body.text.strip()
    if not source:
        return RememberResult(False, "Nothing to remember; add text after /remember.")
    async with fact_job(extractor, body, "remember") as run:
        try:
            result = await _draft_and_save(extractor, body, source, run)
        except FactBudgetExceeded as exc:
            result = RememberResult(False, str(exc), limit_reached=exc.limit)
        result.usage = dict(
            requests=run.requests, input_tokens=run.input_tokens, output_tokens=run.output_tokens
        )
        return result


async def _draft_and_save(extractor, body, source, run):
    limit = min(body.memory_max_tokens, extractor.settings.memory_max_tokens)
    label_max = min(body.label_max, extractor.settings.label_max)
    tokens = cl100k_token_count(source)
    if tokens <= limit:
        try:
            draft = await run.complete("remember.draft", f"Memory:\n{source}", RememberDraft)
        except RepairFailed:
            return RememberResult(
                False,
                "Could not remember: metadata generation failed."
                + edited_prompt_hint("remember.draft"),
            )
        label = draft.label.strip()
        if not label:
            return RememberResult(False, "Could not remember: the generated label was blank.")
        if "\n" in label or "\r" in label:
            return RememberResult(
                False, "Could not remember: the generated label was not one line."
            )
        if (
            not draft.multiple_facts
            and len(label) <= label_max
            and not fact_problems(source, limit)
        ):
            keywords = _normalize_keywords(draft.keywords)
            if keywords is None:
                slots = {"{keywords}": repr(draft.keywords), "{body}": source}
                prompt = re.sub(
                    r"\{(?:keywords|body)\}",
                    lambda match: slots[match[0]],
                    memory_wording("remember.keywords"),
                )
                retried = []
                try:
                    retried = (await run.complete("remember.draft", prompt, RememberDraft)).keywords
                except FactBudgetExceeded:
                    raise
                except (RepairFailed, MemoryModelError):
                    pass
                keywords = _normalize_keywords(retried) or _repaired_keywords(
                    [*retried, *draft.keywords], label, source
                )
            if keywords is None:
                return _missing_keywords()
            return await save_facts(
                extractor,
                body,
                source,
                [SplitMemoryChild(label=label, body=source, keywords=keywords)],
            )
        existing = await _exact_match(extractor.memory, body.principal_id, source)
        if existing:
            return await _reinforce(extractor, body, existing.memory_id, source)

    timeout = min(
        body.remember_split_timeout_seconds, extractor.settings.remember_split_timeout_seconds
    )
    prompt = (
        f"Label limit: {label_max} Unicode code points\nBody limit: {limit} cl100k_base tokens\n"
        f"Source length: {tokens} cl100k_base tokens\nMemory source:\n{source}"
    )
    try:
        async with asyncio.timeout(timeout):
            ceiling = run.requests + 2
            try:
                async with asyncio.timeout(timeout / 2):
                    split = await run.complete(
                        "remember.divide",
                        prompt,
                        RememberSplitDraft,
                        attempts=1,
                        request_ceiling=ceiling,
                    )
            except (TimeoutError, RepairFailed):
                if run.requests >= ceiling:
                    raise
                split = None
            if (split is None or not split.candidates) and run.requests < ceiling:
                retry = (
                    memory_wording("remember.retry")
                    .replace("{label_limit}", str(label_max))
                    .replace("{body_limit}", str(limit))
                    .replace("{body}", source)
                )
                split = await run.complete(
                    "remember.divide",
                    retry,
                    RememberSplitDraft,
                    attempts=1,
                    request_ceiling=ceiling,
                )
        if split is None or not split.candidates:
            raise RepairFailed

        async def repair(prompt):
            return (await run.complete("remember.divide", prompt, RememberSplitDraft)).candidates

        async with asyncio.timeout(timeout):
            checked = await checked_facts(
                split.candidates, limit, repair, memory_wording("remember.repair")
            )
    except TimeoutError:
        return RememberResult(
            False,
            "The memory draft took too long, so nothing was saved. Your text is "
            "still in the composer; try again.",
        )
    except RepairFailed:
        return RememberResult(
            False,
            REMEMBER_SPLIT_GUIDANCE + edited_prompt_hint("remember.divide", "remember.retry"),
        )
    children = _split_children(checked, label_max=label_max)
    if not children:
        return _missing_keywords()
    return await save_facts(extractor, body, source, children)


def _missing_keywords():
    return RememberResult(
        False, "Could not remember: add a few words to the fact so it can be found again."
    )


async def _exact_match(memory, principal, source):
    neighbors = await memory.search(SearchMemoriesQuery(principal_id=principal, query=source, k=5))
    return next((item for item in neighbors.results if item.body == source), None)


async def save_facts(extractor, body, source, children, *, thread_origin=None):
    origin = dict(
        principal_id=body.principal_id,
        machine_id=body.machine_id,
        project_key=body.project_key,
        origin_path=body.origin_path,
        origin_location=body.origin_location,
        thread_origin=thread_origin or (str(body.thread_id) if body.thread_id else None),
        origin_thread_id=body.thread_id,
        editor="user",
    )
    if len(children) == 1:
        child = children[0]
        limit = min(body.label_max, extractor.settings.label_max)
        source_label = child.body.splitlines()[0][:limit].strip()
        for label in dict.fromkeys((child.label, source_label)):
            try:
                outcome = await extractor.memory.create(
                    CreateMemoryCommand(
                        **origin,
                        label=label,
                        body=child.body,
                        keywords=child.keywords,
                        kind="fact",
                        force=body.force,
                    )
                )
            except DuplicateMemoryError as exc:
                return await _reinforce(extractor, body, exc.duplicate_of.memory_id)
            except LabelConflictError as exc:
                if label != source_label:
                    continue
                return RememberResult(
                    False,
                    f"Not saved: that label already belongs to {exc.label!r}. Open Memory "
                    "and edit the existing memory, or try /remember again with a more "
                    "specific fact.",
                )
            if isinstance(outcome, SimilarMemories):
                existing = outcome.similar[0]
                similarity = (
                    f"{existing.score:.3f}" if existing.score is not None else "unavailable"
                )
                return RememberResult(
                    False,
                    f"Not saved: this looks similar to {existing.label!r} (similarity "
                    f"{similarity}): {existing.body}\n\nOpen Memory and edit that memory, "
                    f"or save anyway by sending:\n`/remember --save-anyway {child.body}`",
                )
            created = outcome.memory
            return RememberResult(
                True,
                f"Remembered {created.label!r} ({created.memory_id}).",
                created.memory_id,
                created.label,
            )
    try:
        outcome = await extractor.memory.split(
            SplitMemoryCommand(**origin, source_body=source, children=tuple(children))
        )
    except (DuplicateMemoryError, LabelConflictError) as exc:
        known = []
        for child in children:
            existing = await _exact_match(extractor.memory, body.principal_id, child.body)
            if existing is None:
                detail = (
                    "One of these facts is already remembered."
                    if isinstance(exc, DuplicateMemoryError)
                    else f"The label {exc.label!r} is already in use."
                )
                return RememberResult(
                    False,
                    detail + " None of this note was saved. Review the existing memories and try "
                    "/remember again with the remaining facts.",
                )
            known.append(existing)
        for index, existing in enumerate(known):
            try:
                result = await _reinforce(extractor, body, existing.memory_id, existing.body)
            except EmbeddingProviderError:
                if index == 0:
                    raise
                return RememberResult(
                    False,
                    "Some facts were reinforced before the embedding provider stopped. "
                    "Check Memory before trying again.",
                )
            if not result.ok:
                return result
        return RememberResult(
            True, "Already known — reinforced " + ", ".join(repr(i.label) for i in known) + "."
        )
    if isinstance(outcome, SimilarMemories):
        item = outcome.similar[0]
        return RememberResult(
            False,
            "Not saved: a proposed split memory is similar to existing memory "
            f"{item.label!r} ({item.memory_id}), so none of the split was saved. "
            "Review or update the existing memory as needed, remove that "
            "already-covered claim from the source, then try /remember again "
            "with the remaining facts.",
        )
    labels = ", ".join(repr(item.label) for item in outcome.created)
    return RememberResult(
        True,
        f"Remembered {len(outcome.created)} linked memories: {labels}.",
        outcome.source.memory_id,
        outcome.source.label,
    )


async def _reinforce(extractor, body, memory_id, expected_body=None):
    units = StoredMemory.__table__
    async with extractor.sessions() as session:
        row = (
            (
                await session.execute(
                    select(*units.c).where(
                        units.c.id == memory_id,
                        units.c.principal_id == body.principal_id,
                        units.c.status == "active",
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
    if row is None or (expected_body is not None and row["body"] != expected_body):
        return RememberResult(
            False,
            "Not saved: the matching memory changed before it could be "
            "reinforced. Refresh Memory and try again.",
        )
    target = contract_memory_from_row(row)
    previous = _reinforcement_count(target)
    if previous is None:
        return RememberResult(
            False,
            "Not saved: the matching memory has invalid reinforcement history. "
            "Refresh Memory and try again.",
        )
    try:
        updated = await extractor.memory.patch(
            PatchMemoryCommand(
                memory_id=memory_id,
                body=target.body,
                expected_revision=target.revision,
                machine_id=body.machine_id,
                reason="remember/reinforce",
                editor="user",
            )
        )
    except (RevisionConflictError, MemoryNotFoundError):
        return RememberResult(
            False,
            "Not saved: the matching memory changed before it could be "
            "reinforced. Review its latest body in Memory, then try again.",
        )
    if updated.revision != target.revision + 1 or _reinforcement_count(updated) != previous + 1:
        return RememberResult(
            False, "Not saved: Memory did not confirm the reinforcement. Refresh and try again."
        )
    return RememberResult(
        True, f"Already known — reinforced {updated.label!r}.", memory_id, updated.label
    )


def _split_children(
    candidates: Sequence[RememberSplitCandidate], *, label_max: int
) -> list[SplitMemoryChild] | None:
    """v2.133: checked facts become one family; the Palace keeps the exact source beside it."""

    children: list[SplitMemoryChild] = []
    labels: set[str] = set()
    bodies: set[str] = set()
    for candidate in candidates:
        body = candidate.body.strip()
        if not body or body in bodies:
            continue  # an exact repeat adds nothing the family does not already hold
        label = (candidate.label.strip().splitlines() or [""])[0][:label_max].strip()
        if not label or label in labels:
            label = f"{label or body.splitlines()[0]}"[: label_max - 4].strip()
            label = f"{label} ({len(children) + 1})"
        keywords = _normalize_keywords(candidate.keywords) or _repaired_keywords(
            candidate.keywords, label, body
        )
        if keywords is None:
            return None
        labels.add(label)
        bodies.add(body)
        children.append(SplitMemoryChild(label=label, body=body, keywords=keywords))
    return children or None


def _normalize_keywords(values: Sequence[str]) -> list[str] | None:
    # WALL Palace writes / A-049: require the indexed terms promised by an atomic remember.
    keywords: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.strip().lower()
        if not normalized:
            return None
        if normalized not in seen:
            keywords.append(normalized)
            seen.add(normalized)
    return keywords if 2 <= len(keywords) <= 5 else None


def _repaired_keywords(generated: Sequence[str], *fallbacks: str) -> list[str] | None:
    # F165: the first five distinct generated terms; words of the fallbacks fill to two.
    keywords: list[str] = []
    for value in generated:
        term = value.strip().lower()
        if term and term not in keywords and len(keywords) < 5:
            keywords.append(term)
    for word in (word for text in fallbacks for word in re.findall(r"\w+", text.lower())):
        if len(keywords) >= 2:
            break
        if word not in keywords:
            keywords.append(word)
    return keywords if len(keywords) >= 2 else None


def _reinforcement_count(memory: MemoryUnit) -> int | None:
    value = memory.stats.get("reinforcements", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value
