"""A-057 transcript backup and resurrection contract proofs."""

import hashlib
import json
from datetime import UTC, datetime
from uuid import UUID

import pytest
from conftest import basis_vector
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


def _record(thread_id: UUID, sequence: int, text_value: str = "hello") -> dict[str, object]:
    line = json.dumps(
        {
            "captured_at": datetime(2026, 8, 14, sequence, tzinfo=UTC).isoformat(),
            "message": {"role": "user", "content": text_value},
            "thread_id": str(thread_id),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "thread_id": str(thread_id),
        "sequence": sequence,
        "journal_line": line,
        "sha256": hashlib.sha256(line.encode()).hexdigest(),
    }


@pytest.mark.asyncio
async def test_conversation_view_reads_transcript_only_turn_for_one_principal(memory_client):
    """A-057 / M8MS4: a viewer must see the stored answer without exposing another owner's turn."""
    thread = UUID(int=5740)
    rows = [_record(thread, 1, "Where is the river?"), _record(thread, 2, "Beside the trail.")]
    for index, row in enumerate(rows):
        value = json.loads(row["journal_line"])
        value.update(record_type="message", host="codex", session_id="river", turn_id="first")
        value["message"].update(role=("user", "assistant")[index], message_id=str(index))
        row["journal_line"] = json.dumps(value)
        row["sha256"] = hashlib.sha256(row["journal_line"].encode()).hexdigest()
    assert (
        await memory_client.post("/v1/transcripts", json={"principal_id": "owner", "records": rows})
    ).is_success
    listing = await memory_client.get("/v1/conversations", params={"principal_id": "owner"})
    assert listing.is_success
    assert listing.json()[0]["first_prompt"] == "Where is the river?"
    path = f"/v1/conversations/{thread}/turns"
    (turn,) = (await memory_client.get(path, params={"principal_id": "owner"})).json()
    assert turn["answer"] == "Beside the trail."
    assert turn["injections"] == []
    assert (await memory_client.get(path, params={"principal_id": "other"})).json() == []


@pytest.mark.asyncio
async def test_empty_prepare_is_linked_to_the_recorded_turn(memory_client, embedding_provider):
    """A-057 / SD-175: an empty selection stays distinct from a turn that had no prepare."""
    from spine.ids import conversation_id

    thread = conversation_id("owner", "codex", "river-session")
    prompt = "Where is the river?"
    embedding_provider.set(prompt, basis_vector(0))
    prepared = await memory_client.post(
        "/v1/inject/prepare",
        json={
            "thread_id": str(thread),
            "agent_id": "codex",
            "external_session_id": "river-session",
            "host_turn_id": "one",
            "project_key": "/tmp/repo",
            "machine_id": "desktop",
            "principal_id": "owner",
            "model_context_tokens": 1000,
            "prompt": prompt,
        },
    )
    assert prepared.is_success
    batch = prepared.json()["injection_id"]
    (listing,) = (
        await memory_client.get("/v1/conversations", params={"principal_id": "owner"})
    ).json()
    assert (
        listing["session_id"],
        listing["host"],
        listing["project"],
        listing["first_prompt"],
    ) == ("river-session", "codex", "/tmp/repo", prompt)
    (receipt_turn,) = (
        await memory_client.get(
            f"/v1/conversations/{thread}/turns", params={"principal_id": "owner"}
        )
    ).json()
    assert receipt_turn["turn_id"] == "one" and receipt_turn["timestamp"]
    assert receipt_turn["prompt"] == prompt
    records = []
    for sequence, message in enumerate(
        (
            {"message_id": "one", "role": "user", "content": prompt},
            {"message_id": "two", "role": "user", "content": prompt},
            {
                "message_id": "answer",
                "parentId": "one",
                "role": "assistant",
                "content": "At the trail.",
                "injection_sources": {batch: []},
            },
        ),
        1,
    ):
        record = _record(thread, sequence)
        row = json.loads(record["journal_line"])
        row["message"] = message
        record["journal_line"] = json.dumps(row)
        record["sha256"] = hashlib.sha256(record["journal_line"].encode()).hexdigest()
        records.append(record)
    assert (
        await memory_client.post(
            "/v1/transcripts", json={"principal_id": "owner", "records": records}
        )
    ).is_success
    first, second = (
        await memory_client.get(
            f"/v1/conversations/{thread}/turns", params={"principal_id": "owner"}
        )
    ).json()
    assert first["answer"] == "At the trail."
    assert first["injections"] == [{"injection_id": batch, "cards": []}]
    assert second["injections"] == []


@pytest.mark.asyncio
async def test_append_replay_list_and_status_are_exact(memory_client: AsyncClient) -> None:
    """A-057 preserves exact journal bytes and makes retries idempotent."""
    thread_id = UUID(int=5701)
    body = {"principal_id": "owner", "records": [_record(thread_id, 1), _record(thread_id, 2)]}

    first = await memory_client.post("/v1/transcripts", json=body)
    replay = await memory_client.post("/v1/transcripts", json=body)
    listing = await memory_client.get("/v1/transcripts", params={"principal_id": "owner"})
    status = await memory_client.get("/v1/transcripts/status", params={"principal_id": "owner"})

    assert first.status_code == 200
    assert first.json()["accepted"] == 2
    assert replay.json()["replayed"] == 2
    assert [row["journal_line"] for row in listing.json()["records"]] == [
        record["journal_line"] for record in body["records"]
    ]
    assert status.json()["thread_count"] == 1
    assert status.json()["record_count"] == 2
    assert status.json()["latest_received_at"] is not None


@pytest.mark.asyncio
async def test_changed_replay_or_gap_refuses_the_whole_batch(memory_client: AsyncClient) -> None:
    """A-057 refuses divergence and gaps without partially appending a batch."""
    thread_id = UUID(int=5702)
    initial = await memory_client.post(
        "/v1/transcripts", json={"principal_id": "owner", "records": [_record(thread_id, 1)]}
    )
    changed = await memory_client.post(
        "/v1/transcripts",
        json={"principal_id": "owner", "records": [_record(thread_id, 1, "changed")]},
    )
    gap = await memory_client.post(
        "/v1/transcripts",
        json={
            "principal_id": "owner",
            "records": [_record(thread_id, 2), _record(UUID(int=5703), 2)],
        },
    )
    listing = await memory_client.get("/v1/transcripts", params={"principal_id": "owner"})

    assert initial.status_code == 200
    assert changed.status_code == 409
    assert gap.status_code == 409
    assert len(listing.json()["records"]) == 1


@pytest.mark.asyncio
async def test_validation_and_database_both_defend_immutability(
    memory_client: AsyncClient,
    memory_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """A-057 rejects corrupted wire rows and database UPDATE/DELETE mutation."""
    thread_id = UUID(int=5704)
    record = _record(thread_id, 1)
    corrupt = dict(record)
    corrupt["sha256"] = "0" * 64
    response = await memory_client.post(
        "/v1/transcripts", json={"principal_id": "owner", "records": [corrupt]}
    )
    assert response.status_code == 422

    await memory_client.post("/v1/transcripts", json={"principal_id": "owner", "records": [record]})
    async with memory_session_factory() as session:
        with pytest.raises(DBAPIError, match="append-only"):
            async with session.begin():
                await session.execute(
                    text(
                        "UPDATE transcript_record SET journal_line = '{}' "
                        "WHERE principal_id = 'owner'"
                    )
                )


@pytest.mark.asyncio
async def test_catalog_recovers_only_external_jobs(memory_client, memory_session_factory):
    """A-057 and SD-175 recover old hook names without inventing another Harness thread."""
    from spine.db.models import ConversationExtractionJob
    from spine.ids import conversation_id

    async with memory_session_factory.begin() as session:
        for host in ("harness", "codex"):
            session.add(
                ConversationExtractionJob(
                    principal_id="owner", host=host, thread="old", scope="session", tail="end"
                )
            )
    rows = (await memory_client.get("/v1/conversations", params={"principal_id": "owner"})).json()
    assert [(row["host"], row["session_id"], row["thread_id"]) for row in rows] == [
        ("codex", "old", str(conversation_id("owner", "codex", "old")))
    ]


@pytest.mark.asyncio
async def test_catalog_uses_first_nonblank_prompt(memory_client):
    """A-057 and SD-171 name a conversation by the first prompt the person can recognize."""
    records = [
        _record(UUID(int=5742), i, value)
        for i, value in enumerate(("  ", "First question", "Later question"), 1)
    ]
    assert (
        await memory_client.post(
            "/v1/transcripts", json={"principal_id": "owner", "records": records}
        )
    ).is_success
    (row,) = (await memory_client.get("/v1/conversations", params={"principal_id": "owner"})).json()
    assert row["first_prompt"] == "First question"


@pytest.mark.asyncio
async def test_catalog_skips_queue_items_without_thread(memory_session_factory):
    """A-057 requires that a missing queue birthplace cannot hide the rest of the catalog."""
    from spine.transcripts.conversations import list_conversations

    async with memory_session_factory.begin() as session:
        await session.execute(
            text(
                "CREATE TEMP TABLE approval_queue_item ON COMMIT DROP AS "
                "SELECT * FROM public.approval_queue_item WHERE false"
            )
        )
        await session.execute(
            text(
                "INSERT INTO approval_queue_item(principal_id,birthplace) VALUES ('owner','thread')"
            )
        )
        assert await list_conversations(session, "owner") == []
