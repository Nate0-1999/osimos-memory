"""Conversation views over the Palace's transcripts, selections and review queue."""

import json
from collections import defaultdict
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import select, text

from spine.db.models import (
    ConversationExtractionJob,
    InjectionEvent,
    MemoryRevision,
    MemoryUnit,
    ScorerConfig,
    TranscriptRecord,
)
from spine.ids import conversation_id
from spine.inject.decisions import ungraded_reason
from spine.m2k.service import candidate_histories


class Conversation(BaseModel):
    thread_id: UUID
    host: str = "harness"
    session_id: str | None = None
    project: str | None = None
    first_prompt: str | None = None
    last_activity: datetime | None = None


class TurnCard(BaseModel):
    memory_id: UUID
    label: str
    body: str
    score: float | None
    shown_as: str
    outcome: str | None
    contributions: dict[str, str | None]
    delivered: bool | None = None


class TurnInjection(BaseModel):
    injection_id: UUID
    cards: list[TurnCard] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    turn_id: str
    timestamp: datetime | None
    prompt: str = ""
    answer: str = ""
    injections: list[TurnInjection] = Field(default_factory=list)


# Bring back one summary per source and conversation, never the full transcript catalog.
_LIST = text("""
WITH records AS (
    SELECT thread_id, sequence, journal_line::jsonb AS r,
           CASE WHEN journal_line::jsonb#>>'{message,role}'='user'
                AND journal_line::jsonb#>>'{message,content}' ~ '[^[:space:]]'
                THEN journal_line::jsonb#>>'{message,content}' END AS prompt
    FROM transcript_record WHERE principal_id=:principal
), sources AS (
    SELECT id, CASE WHEN external_session_id IS NOT NULL OR agent_id IN ('codex','claude-code')
                    THEN agent_id END AS host,
           external_session_id AS session, project_key AS project,
           NULL::text AS prompt, NULL::timestamptz AS prompt_at,
           coalesce(snapshot_ts,created_at) AS activity FROM thread WHERE principal_id=:principal
    UNION ALL
    SELECT thread_id, max(r->>'host'), max(r->>'session_id'), max(r->>'project_key'),
           (array_agg(prompt ORDER BY sequence) FILTER (WHERE prompt IS NOT NULL))[1],
           min((r->>'captured_at')::timestamptz) FILTER (WHERE prompt IS NOT NULL),
           max((r->>'captured_at')::timestamptz) FROM records GROUP BY thread_id
    UNION ALL
    SELECT thread_id,NULL,NULL,NULL,
           (array_agg(prompt_text ORDER BY ts,id) FILTER (WHERE prompt_text ~ '[^[:space:]]'))[1],
           min(ts) FILTER (WHERE prompt_text ~ '[^[:space:]]'),max(ts)
    FROM injection_event WHERE principal_id=:principal GROUP BY thread_id
    UNION ALL
    SELECT (result->>'thread_id')::uuid,NULL,NULL,NULL,
           (array_agg(result->>'prompt' ORDER BY result->>'ts')
                FILTER (WHERE result->>'prompt' ~ '[^[:space:]]'))[1],
           min((result->>'ts')::timestamptz) FILTER (WHERE result->>'prompt' ~ '[^[:space:]]'),
           max((result->>'ts')::timestamptz)
    FROM extraction_receipt WHERE principal_id='' AND request_hash='inject/prepare:empty'
      AND result->>'principal_id'=:principal GROUP BY result->>'thread_id'
    UNION ALL
    SELECT birthplace_thread_id,NULL,NULL,NULL,NULL,NULL,max(created_at)
    FROM approval_queue_item WHERE principal_id=:principal AND birthplace='thread'
        AND birthplace_thread_id IS NOT NULL
    GROUP BY birthplace_thread_id
)
SELECT id AS thread_id, coalesce(max(host),'harness') AS host,max(session) AS session_id,
       max(project) AS project,
       (array_agg(prompt ORDER BY prompt_at) FILTER (WHERE nullif(prompt,'') IS NOT NULL))[1]
           AS first_prompt,max(activity) AS last_activity FROM sources GROUP BY id
""")


async def list_conversations(session, principal):
    rows = (await session.execute(_LIST, {"principal": principal})).mappings()
    catalog = {row["thread_id"]: Conversation(**row) for row in rows}
    jobs = await session.execute(
        select(ConversationExtractionJob.host, ConversationExtractionJob.thread)
        .where(
            ConversationExtractionJob.principal_id == principal,
            ConversationExtractionJob.host != "harness",
        )
        .distinct()
    )
    for host, name in jobs:
        uid = conversation_id(principal, host, name)
        entry = catalog.setdefault(uid, Conversation(thread_id=uid))
        entry.host, entry.session_id = host, name
    return sorted(
        catalog.values(),
        key=lambda row: (
            row.last_activity.timestamp() if row.last_activity else float("-inf"),
            row.thread_id,
        ),
        reverse=True,
    )


async def conversation_turns(session, principal, thread_id):
    lines = await session.scalars(
        select(TranscriptRecord.journal_line)
        .where(
            TranscriptRecord.principal_id == principal,
            TranscriptRecord.thread_id == thread_id,
        )
        .order_by(TranscriptRecord.sequence)
    )
    turns: dict[str, ConversationTurn] = {}
    sources = defaultdict(dict)
    messages = {}
    runs = {}
    gate_turns = {}
    last_post = {}
    current = None
    for line in lines:
        row = json.loads(line)
        event = row.get("event") or {}
        if isinstance(event, dict) and isinstance(payload := event.get("payload"), dict):
            if (
                event.get("type") == "run.started"
                and payload.get("run_id")
                and payload.get("prompt_id")
            ):
                runs[payload["run_id"]] = payload["prompt_id"]
            elif (
                event.get("type") == "gate.open"
                and payload.get("injection_id")
                and payload.get("run_id") in runs
            ):
                gate_turns[payload["injection_id"]] = runs[payload["run_id"]]
        msg = row.get("message")
        if not isinstance(msg, dict) or msg.get("role") not in {"assistant", "user"}:
            continue
        mid = str(msg.get("message_id") or len(messages))
        key = (
            row.get("turn_id")
            or messages.get(mid)
            or (
                mid
                if msg["role"] == "user"
                else messages.get(msg.get("parentId")) or current or mid
            )
        )
        messages[mid] = current = key
        turn = turns.setdefault(key, ConversationTurn(turn_id=key, timestamp=row["captured_at"]))
        content = msg.get("content")
        if isinstance(content, str):
            if msg["role"] == "user" and not turn.prompt:
                turn.prompt = content
            elif msg["role"] == "assistant":
                post, _, part = mid.rpartition(":")
                if row.get("host") and part.isdecimal() and last_post.get(key) == post:
                    turn.answer += "\n" + content
                else:
                    turn.answer = content
                last_post[key] = post if part.isdecimal() else mid
        refs = row.get("injection_sources", msg.get("injection_sources"))
        if isinstance(refs, dict):
            sources[key].update(refs)

    events = (
        await session.scalars(
            select(InjectionEvent)
            .where(
                InjectionEvent.principal_id == principal,
                InjectionEvent.thread_id == thread_id,
            )
            .order_by(InjectionEvent.ts, InjectionEvent.rank, InjectionEvent.id)
        )
    ).all()
    configs = (
        await session.scalars(
            select(ScorerConfig).where(ScorerConfig.version.in_({e.scorer_version for e in events}))
        )
    ).all()
    points = {
        p.event_uid: p
        for h in candidate_histories(events, {c.version: c for c in configs})
        for p in h.points
    }
    batches = {}
    for e in events:
        batch = str(e.injection_id)
        if batch not in batches:
            batches[batch] = (
                e.host_turn_id,
                e.prompt_text,
                e.ts,
                TurnInjection(injection_id=e.injection_id),
            )
        item = batches[batch][-1]
        frozen = e.features.get("_memory", {})
        card = TurnCard(
            memory_id=e.memory_id,
            label=frozen.get("label") or "Memory",
            body=frozen.get("body", ""),
            score=e.score,
            shown_as=e.shown_as,
            outcome=e.outcome,
            contributions=points[e.event_uid].contributions.model_dump(),
        )
        # A cut can have a second decision row. Keep the original selection and its latest grade.
        found = next((c for c in item.cards if c.memory_id == e.memory_id), None)
        if found is None:
            item.cards.append(card)
        elif card.shown_as != "budget_cut":
            if found.shown_as == "budget_cut" and e.features.get("_retrieval", {}).get(
                "sources"
            ) != ["feedback"]:
                item.cards[item.cards.index(found)] = card
            else:
                found.outcome = card.outcome
    empty = await session.execute(
        text("""
        SELECT candidate_id,result FROM extraction_receipt WHERE principal_id=''
        AND request_hash='inject/prepare:empty' AND result->>'principal_id'=:principal
        AND result->>'thread_id'=:thread
    """),
        {"principal": principal, "thread": str(thread_id)},
    )
    for uid, receipt in empty:
        native, prompt, stamp, view = batches.get(
            str(uid), (None, "", None, TurnInjection(injection_id=uid))
        )
        batches[str(uid)] = (
            receipt.get("host_turn_id") or native,
            receipt.get("prompt") or prompt,
            receipt.get("ts") or stamp,
            view,
        )
    reasons = {
        ungraded_reason(view.injection_id, signal, veto): (view, signal)
        for *_, view in batches.values()
        for signal in ("mid_thread_added", "mid_thread_removed")
        for veto in (False, True)
    }
    if reasons:
        revisions = await session.scalars(
            select(MemoryRevision)
            .join(MemoryUnit, MemoryRevision.memory_id == MemoryUnit.id)
            .where(
                MemoryUnit.principal_id == principal,
                MemoryRevision.editor == "system:feedback",
                MemoryRevision.reason.in_(reasons),
            )
            .order_by(MemoryRevision.revision)
        )
        marks = {}
        for revision in revisions:
            view, signal = reasons[revision.reason]
            marks[(view.injection_id, revision.memory_id)] = (view, signal, revision)
        for view, signal, revision in marks.values():
            card = next((c for c in view.cards if c.memory_id == revision.memory_id), None)
            if card is not None:
                card.outcome = signal
            else:
                view.cards.append(
                    TurnCard(
                        memory_id=revision.memory_id,
                        label=revision.label,
                        body=revision.body,
                        score=None,
                        shown_as="not_selected",
                        outcome=signal,
                        contributions={},
                    )
                )
    linked_turns = defaultdict(list)
    for key, refs in sources.items():
        for batch in refs:
            linked_turns[batch].append(key)
    for batch, (native, prompt, stamp, injection) in batches.items():
        linked = linked_turns[batch]
        native = native or gate_turns.get(batch)
        if native and native not in linked:
            linked.append(native)
        for key in linked or [batch]:
            turn = turns.setdefault(
                key, ConversationTurn(turn_id=key, prompt=prompt, timestamp=stamp)
            )
            if not turn.prompt:
                turn.prompt = prompt
            members = sources[key].get(batch)
            view = injection.model_copy(deep=True)
            if members is not None:
                for card in view.cards:
                    card.delivered = str(card.memory_id) in members
            turn.injections.append(view)
    return sorted(
        turns.values(), key=lambda t: t.timestamp.timestamp() if t.timestamp else float("-inf")
    )
