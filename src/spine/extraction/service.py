"""Turn one conversation span into ordinary review cards, once per durable tail."""

import asyncio
import hashlib
import json
import os
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from uuid import uuid4, uuid5
from weakref import WeakValueDictionary

from pydantic import ValidationError
from sqlalchemy import select, text

from spine.agent_prompts import edited_prompt_hint, memory_wording, read_prompts, use_prompt_words
from spine.curation.provider import MemoryModelError, NoModelEndpoint, _strip_fence
from spine.db.models import TranscriptRecord
from spine.extraction.contracts import ConversationExtraction, ConversationResult, SegmentMessage
from spine.extraction.facts import (
    COMPACTION_SUMMARY_PROMPT,
    ExtractionDraft,
    ExtractionVerdictDraft,
    RepairFailed,
    SeedSplitDraft,
    checked_facts,
    checked_verdict,
    verdict_prompt,
)
from spine.ids import mint_ulid
from spine.learner.compaction import compaction_snapshot
from spine.memory.service import SearchMemoriesQuery
from spine.queue.contracts import ExtractionCandidate, ExtractionRequest

_KEY = (
    "principal_id=:principal_id AND host=:host AND thread=:thread AND scope=:scope AND tail=:tail"
)
_LEASE = "clock_timestamp() + interval '2 minutes'"


class ConversationExtractor:
    def __init__(self, sessions, memory, queue, provider, settings):
        self.sessions, self.memory, self.queue = sessions, memory, queue
        self.provider, self.settings = provider, settings
        self.seed_locks = WeakValueDictionary()

    def idle_cutoff(self):
        hours = self.settings.extraction_idle_hours
        return datetime.now(UTC) - timedelta(hours=hours) if hours is not None else None

    async def stored(self, body):
        async with self.sessions() as session:
            lines = (
                await session.scalars(
                    select(TranscriptRecord.journal_line)
                    .where(
                        TranscriptRecord.principal_id == body.principal_id,
                        TranscriptRecord.thread_id == body.thread_id,
                    )
                    .order_by(TranscriptRecord.sequence)
                )
            ).all()
        messages = {}
        parents = {}
        captured = {}
        tail = extracted = project = location = None
        after = last_cut = None
        requested_tail = body.tail if body.host != "harness" and body.reason != "idle" else None
        for line in lines:
            row = json.loads(line)
            kind = row.get("record_type")
            if kind == "host_extraction_boundary" and body.host != "harness":
                last_cut = row["tail_message_id"]
                if last_cut == tail and row["reason"] == body.reason:
                    after = row["after"]
                continue
            if requested_tail and requested_tail == tail:
                # Keep the snapshot frozen but read later markers for this tail.
                # A completed extraction can append a receipt between two cuts.
                continue
            if kind == "message":
                message = row.get("message", {})
                if mid := message.get("message_id"):
                    parent = message.get("parentId")
                    # An old retried snapshot can repeat its own ID; keep its recorded parent.
                    parents[mid] = parents.get(mid, mid) if parent == mid else parent
                    captured[mid] = datetime.fromisoformat(row["captured_at"])
                    messages[mid] = SegmentMessage(
                        id=mid,
                        role=message["role"],
                        text=message.get("content") or "",
                        location=message.get("location"),
                        image=message.get("image"),
                        events=message.get("events"),
                    )
                    tail = row.get("tail_message_id") or mid
                    after = last_cut
            elif kind == "extraction":
                extracted = row.get("tail_message_id")
            elif kind in {"rewind", "unstarted_run"}:
                tail = row.get("tail_message_id")
            elif kind in {"thread_context", "thread_location"}:
                location = row.get("current_location") or location
                project = row.get("project_key", project)
        if body.tail is not None and body.tail != tail:
            raise ValueError("The stored conversation tail has changed.")
        branch = []
        cursor = tail
        visited = set()
        while cursor is not None and cursor != after:
            if cursor in visited or cursor not in messages:
                raise ValueError("The stored conversation has an invalid message chain.")
            visited.add(cursor)
            branch.append(messages[cursor])
            cursor = parents.get(cursor)
        return (
            body.model_copy(
                update=dict(
                    messages=branch[::-1],
                    tail=tail,
                    project_key=project,
                    location=location,
                )
            ),
            captured.get(tail),
            extracted,
        )

    async def run(self, body: ConversationExtraction):
        extracted = None
        stored = body.messages is None
        if stored:
            body, latest, extracted = await self.stored(body)
            if not body.tail:
                return self.empty(body)
            if body.reason == "idle":
                cutoff = self.idle_cutoff()
                if not cutoff or not latest or latest > cutoff:
                    return self.empty(body)
        tail = body.tail or (body.messages[-1].id if body.messages else None)
        body = body.model_copy(update={"tail": tail})
        if not stored and not body.messages:
            return self.empty(body)
        if (
            body.messages
            and self.provider is None
            and (extracted != tail or body.reason == "compaction")
        ):
            raise MemoryModelError("Memory extraction needs SPINE_OPENAI_API_KEY.")
        key = dict(
            principal_id=body.principal_id,
            host=body.host,
            thread=body.thread,
            tail=tail,
            scope="compaction" if body.reason == "compaction" else "thread",
            worker=uuid4(),
        )
        while True:
            async with self.sessions.begin() as session:
                claim = (
                    await session.execute(
                        text(f"""
                    INSERT INTO conversation_extraction
                      (principal_id,host,thread,scope,tail,worker,lease_until)
                    VALUES (:principal_id,:host,:thread,:scope,:tail,:worker,{_LEASE})
                    ON CONFLICT (principal_id,host,thread,scope,tail) DO UPDATE
                    SET worker=excluded.worker, lease_until=excluded.lease_until
                    WHERE conversation_extraction.result IS NULL AND
                    (conversation_extraction.worker IS NULL OR
                     conversation_extraction.lease_until < clock_timestamp())
                    RETURNING prepared
                """),
                        key,
                    )
                ).first()
                if claim is None:
                    cached = await session.scalar(
                        text(f"SELECT result FROM conversation_extraction WHERE {_KEY}"), key
                    )
            if claim is not None:
                break
            if cached is not None:
                return await self.reopened(body, ConversationResult.model_validate(cached))
            await asyncio.sleep(0.25)
        heartbeat = asyncio.create_task(self.renew(key))
        try:
            if extracted == tail and body.reason != "compaction":
                result = await self.reopened(body, self.empty(body))
            elif not body.messages:
                # Another capture owns the messages up to this same tail.
                result = self.empty(body)
            else:
                prepared = claim.prepared
                if prepared is None:
                    prepared = await self.prepare(body)
                    await self.save(key, "prepared", prepared)
                result = await self.deliver(body, prepared)
            await self.save(key, "result", result.model_dump(mode="json"))
            return result
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
            async with self.sessions.begin() as session:
                await session.execute(
                    text(
                        f"UPDATE conversation_extraction SET worker=NULL, lease_until=NULL "
                        f"WHERE {_KEY} AND worker=:worker"
                    ),
                    key,
                )

    async def renew(self, key):
        while True:
            await asyncio.sleep(30)
            async with self.sessions.begin() as session:
                await session.execute(
                    text(
                        f"UPDATE conversation_extraction SET lease_until={_LEASE} "
                        f"WHERE {_KEY} AND worker=:worker"
                    ),
                    key,
                )

    async def save(self, key, column, value):
        assignment = f"{column}=CAST(:value AS jsonb)"
        if column == "result":
            assignment += ", prepared=NULL"
        async with self.sessions.begin() as session:
            saved = await session.execute(
                text(
                    f"UPDATE conversation_extraction SET {assignment} "
                    f"WHERE {_KEY} AND worker=:worker"
                ),
                {**key, "value": json.dumps(value)},
            )
            if saved.rowcount != 1:
                raise RuntimeError("Extraction claim expired.")

    @staticmethod
    def empty(body):
        return ConversationResult(thread=body.thread, tail=body.tail, cards=[], duplicate_count=0)

    async def reopened(self, body, result):
        if body.reason == "compaction":
            return result.model_copy(update={"already_extracted": True})
        cards = (await self.queue.list_pending(body.principal_id, body.thread_id, "thread")).cards
        return result.model_copy(update={"already_extracted": True, "cards": cards})

    async def prepare(self, body):
        async with self.sessions() as session:
            edits = await read_prompts(session, body.principal_id)
        with use_prompt_words(edits):
            return await self._prepare(body)

    async def _prepare(self, body):
        run = mint_ulid()
        machine = body.machine_id or body.host
        model = await self.provider.resolve_model(body.principal_id, run)
        selected_model = model
        last_model = None

        async def request(messages):
            return await self.provider.complete(
                messages,
                model=model,
                run_uid=run,
                machine_id=machine,
                principal_id=body.principal_id,
            )

        async def complete(instructions, prompt, schema):
            nonlocal model, last_model
            messages = [
                {"role": "system", "content": instructions},
                {
                    "role": "user",
                    "content": prompt
                    + "\nReturn JSON matching "
                    + json.dumps(schema.model_json_schema()),
                },
            ]
            for attempt in range(2):
                try:
                    content = await request(messages)
                except NoModelEndpoint:
                    if model == self.provider.configured_model:
                        raise
                    model = self.provider.configured_model
                    content = await request(messages)
                last_model = model
                try:
                    return schema.model_validate_json(_strip_fence(content))
                except ValidationError as error:
                    if attempt:
                        raise RepairFailed(
                            "Extractor returned invalid structured facts."
                            + edited_prompt_hint(
                                "extract.facts", "extract.repair", "extract.verdict"
                            )
                        ) from error
                    messages.extend(
                        [
                            {"role": "assistant", "content": content},
                            {
                                "role": "user",
                                "content": memory_wording("extract.json") + str(error),
                            },
                        ]
                    )

        try:
            summary = memory_wording("extract.summary")
            policy = dict(
                id="baseline",
                parent=None,
                instructions=summary,
                memory_size=min(128, self.settings.memory_max_tokens),
            )
            if body.reason == "compaction":
                async with self.sessions() as session:
                    learned = (await compaction_snapshot(session, body.principal_id))["active"]
                policy.update(learned or {})
                if policy["id"] == "baseline" or policy["id"].startswith("manual-"):
                    policy["instructions"] = body.fallback_instructions or summary
                if body.instructions and (
                    body.manual_instructions or body.instructions != COMPACTION_SUMMARY_PROMPT
                ):
                    policy.update(
                        parent=policy["id"],
                        id="manual-" + hashlib.sha256(body.instructions.encode()).hexdigest()[:16],
                        instructions=body.instructions,
                    )
            limit = min(
                policy["memory_size"],
                body.memory_size or self.settings.memory_max_tokens,
                self.settings.memory_max_tokens,
            )
            policy["memory_size"] = limit
            transcript = json.dumps(
                [m.model_dump(exclude_none=True) for m in body.messages], ensure_ascii=False
            )
            if body.clarification:
                transcript += "\nPlan clarification before compaction:\n" + body.clarification
            draft = await complete(
                memory_wording("extract.facts"),
                f"Each memory must fit {limit} cl100k tokens.\n"
                + policy["instructions"].replace("{messages}", transcript),
                ExtractionDraft,
            )

            async def repair(prompt):
                return (
                    await complete(memory_wording("extract.facts"), prompt, SeedSplitDraft)
                ).candidates

            facts, groups = [], {}
            locations = {m.id: m.location for m in body.messages}
            for item in await checked_facts(
                draft.candidates, limit, repair, memory_wording("extract.repair")
            ):
                keywords = list(
                    dict.fromkeys(k.strip().casefold() for k in item.keywords if k.strip())
                )
                try:
                    candidate = ExtractionCandidate(
                        label=item.label.strip(),
                        body=item.body.strip(),
                        kind=item.kind,
                        keywords=keywords,
                        project_key=body.project_key,
                        verdict="new",
                    )
                except ValidationError:
                    # ADR-022: an unusable draft cannot prevent its siblings reaching review.
                    continue
                neighbors = (
                    await self.memory.search(
                        SearchMemoriesQuery(principal_id=body.principal_id, query=item.body, k=5)
                    )
                ).results
                nearby = [
                    dict(memory_id=str(n.memory_id), label=n.label, body=n.body) for n in neighbors
                ]
                try:
                    verdict = await complete(
                        memory_wording("extract.verdict"),
                        verdict_prompt(item, nearby),
                        ExtractionVerdictDraft,
                    )
                    proposed = checked_verdict(verdict, nearby)
                except (RepairFailed, MemoryModelError):
                    proposed = ExtractionVerdictDraft(verdict="new", target_ids=[])
                uid = uuid4()
                fact = dict(
                    label=item.label,
                    body=item.body,
                    source_message_ids=item.source_message_ids,
                    verdict=proposed.verdict,
                    proposal=proposed.model_dump(mode="json"),
                    candidate_id=str(uid),
                )
                facts.append(fact)
                if proposed.verdict == "already_known":
                    known = next(n for n in neighbors if n.memory_id in proposed.target_ids)
                    fact["outcome"] = dict(
                        status="already_known",
                        memory_id=str(known.memory_id),
                        label=known.label,
                        source="model",
                    )
                    continue
                folders = sorted(
                    {locations[mid] for mid in item.source_message_ids if locations.get(mid)}
                )
                try:
                    location = (
                        (os.path.commonpath(folders) or body.location) if folders else body.location
                    )
                except ValueError:
                    location = body.location
                candidate = candidate.model_copy(
                    update=dict(
                        origin_locations=folders if len(folders) > 1 else [],
                        verdict=proposed.verdict,
                        target_ids=proposed.target_ids,
                    )
                )
                groups.setdefault(location, []).append((uid, candidate))
            requests = [
                ExtractionRequest(
                    principal_id=body.principal_id,
                    thread_id=body.thread_id,
                    machine_id=machine,
                    editor="compaction" if body.reason == "compaction" else "extraction",
                    origin_location=location,
                    candidates=[c for _, c in group],
                    candidate_ids=[i for i, _ in group],
                ).model_dump(mode="json")
                for location, group in groups.items()
            ]
            return dict(
                working_summary=draft.working_summary,
                open_loops=draft.open_loops,
                facts=facts,
                groups=requests,
                policy=policy,
                model=last_model,
                fallback_from=selected_model if selected_model != last_model else None,
            )
        finally:
            self.provider.finish(body.principal_id, run)

    async def deliver(self, body, prepared):
        result = self.empty(body)
        result.working_summary = prepared["working_summary"]
        result.open_loops = prepared["open_loops"]
        result.policy = prepared["policy"]
        result.model = prepared.get("model")
        result.fallback_from = prepared.get("fallback_from")
        result.facts = prepared["facts"]
        facts = {fact["candidate_id"]: fact for fact in result.facts}
        result.duplicate_count = sum(f["verdict"] == "already_known" for f in result.facts)
        for group in prepared["groups"]:
            request = ExtractionRequest.model_validate(group)
            admitted = await self.queue.extract(request)
            result.cards.extend(admitted.cards)
            result.duplicate_count += admitted.duplicate_count
            for candidate, outcome in zip(request.candidates, admitted.outcomes, strict=True):
                fact = facts[str(outcome.candidate_id)]
                if (
                    body.reason != "compaction"
                    and outcome.status == "refused"
                    and "verdict targets" in (outcome.reason or "")
                ):
                    retry = request.model_copy(
                        update={
                            "candidate_ids": [uuid5(outcome.candidate_id, "new")],
                            "candidates": [
                                candidate.model_copy(update={"verdict": "new", "target_ids": []})
                            ],
                        }
                    )
                    fallback = await self.queue.extract(retry)
                    result.cards.extend(fallback.cards)
                    result.duplicate_count += fallback.duplicate_count
                    outcome = fallback.outcomes[0]
                fact["outcome"] = outcome.model_dump(mode="json", exclude_none=True)
                if body.reason != "compaction" and outcome.status == "refused":
                    raise ValueError(outcome.reason)
        return result
