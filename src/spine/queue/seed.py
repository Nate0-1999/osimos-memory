"""Split one Markdown source into review cards on the Extractor policy."""

import asyncio
import re
from hashlib import sha256
from pathlib import PurePath
from uuid import UUID

from pydantic import Field

from spine.agent_prompts import memory_wording
from spine.extraction.facts import (
    ExtractionVerdictDraft,
    SeedSplitDraft,
    checked_facts,
    checked_verdict,
    verdict_prompt,
)
from spine.extraction.model import FactInput, fact_job
from spine.memory.remember import _normalize_keywords
from spine.memory.service import SearchMemoriesQuery
from spine.queue.contracts import ExtractionCandidate, SeedRequest, SeedResponse


class SeedDocument(FactInput):
    batch_uid: UUID
    source_name: str = Field(min_length=1, max_length=255)
    markdown: str = Field(min_length=1)


class RetriedSeedResponse(SeedResponse):
    omitted_parameters: list[str]


async def seed_document(extractor, body):
    name = body.source_name
    if PurePath(name).name != name or not name.lower().endswith((".md", ".markdown")):
        raise ValueError("Choose a .md or .markdown file.")
    if not body.markdown.strip():
        raise ValueError("The Markdown document is blank.")
    source = body.markdown.encode()
    if len(source) > 24 * 1024:
        raise ValueError("The Markdown document exceeds 24 KiB.")
    if re.fullmatch(r"pasted-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?Z\.md", name):
        name = "pasted.md"
    digest = sha256(source).hexdigest()
    # A-033: concurrent uploads to the Palace share the pending batch. Waiting for
    # the splitter must leave database connections available to the model and queue.
    lock = extractor.seed_locks.setdefault((body.principal_id, name, digest), asyncio.Lock())
    async with lock:
        pending = await extractor.queue.list_pending(body.principal_id, birthplace="seed")
        matches = [
            card
            for card in pending.cards
            if card.source_name == name and card.source_sha256 == digest
        ]
        if matches:
            batch = next(
                (card.batch_uid for card in matches if card.batch_uid == body.batch_uid),
                matches[0].batch_uid,
            )
            return SeedResponse(
                batch_uid=batch,
                cards=[card for card in matches if card.batch_uid == batch],
                duplicate_count=0,
            )
        async with fact_job(extractor, body, "extraction") as run:
            draft = await run.complete(
                "seed.split", f"Source: {name}\n\n{body.markdown}", SeedSplitDraft
            )
            for item in draft.candidates:
                if not item.label.strip() or len(item.label.strip()) > min(
                    body.label_max, extractor.settings.label_max
                ):
                    raise ValueError("seed splitter produced an invalid label")
                if _normalize_keywords(item.keywords) is None:
                    raise ValueError("seed splitter produced invalid keywords")

            async def repair(prompt):
                return (await run.complete("seed.split", prompt, SeedSplitDraft)).candidates

            checked = await checked_facts(
                draft.candidates,
                min(body.memory_max_tokens, extractor.settings.memory_max_tokens),
                repair,
                memory_wording("remember.repair"),
            )
            candidates = []
            known = 0
            for item in checked:
                nearby = await extractor.memory.search(
                    SearchMemoriesQuery(principal_id=body.principal_id, query=item.body, k=5)
                )
                neighbors = [
                    dict(memory_id=str(hit.memory_id), label=hit.label, body=hit.body)
                    for hit in nearby.results
                    if hit.score is not None and hit.score >= 0.80
                ]
                run.requests = run.input_tokens = run.output_tokens = 0
                result = await run.complete(
                    "seed.verdict", verdict_prompt(item, neighbors), ExtractionVerdictDraft
                )
                verdict = checked_verdict(result, neighbors)
                if verdict.verdict == "already_known":
                    known += 1
                    continue
                candidates.append(
                    ExtractionCandidate(
                        label=item.label.strip(),
                        body=item.body.strip(),
                        kind=item.kind,
                        keywords=[word.strip().lower() for word in item.keywords],
                        **verdict.model_dump(),
                    )
                )
            result = SeedResponse(batch_uid=body.batch_uid, cards=[], duplicate_count=0)
            if candidates:
                result = await extractor.queue.ingest_seed(
                    SeedRequest(
                        principal_id=body.principal_id,
                        machine_id=body.machine_id,
                        editor="seed-splitter",
                        source_name=name,
                        source_sha256=digest,
                        markdown=body.markdown,
                        batch_uid=body.batch_uid,
                        candidates=candidates,
                    )
                )
            result = result.model_copy(update={"duplicate_count": result.duplicate_count + known})
            if run.omitted_parameters:
                return RetriedSeedResponse(
                    **result.model_dump(), omitted_parameters=sorted(run.omitted_parameters)
                )
            return result
