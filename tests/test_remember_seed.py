"""Exercise raw text through Memory alone, with a recorded local model."""

import json
from uuid import uuid4

import httpx
import pytest
from conftest import basis_vector
from sqlalchemy import text


@pytest.mark.parametrize(
    "memory_app",
    [
        {
            "chat_base_url": "http://127.0.0.1:11434/v1",
            "chat_model": "qwen3:1.7b",
            "openai_api_key": "ollama",
        }
    ],
    indirect=True,
)
async def test_offline_remember_and_seed_use_local_model_and_thread_spend(
    memory_app, memory_client, embedding_provider, memory_session_factory
):
    """ADR-024 / SD-177: a local Palace must accept both sources and charge their thread."""
    note = "The blue pump uses the copper valve."
    seed = "The yellow crane lifts the steel beam."
    markdown = "# Manual\n" + seed
    for index, value in enumerate((note, seed, markdown)):
        embedding_provider.set(value, basis_vector(index))
    replies = iter(
        [
            {"label": "Pump valve", "keywords": ["pump", "valve"]},
            {
                "candidates": [
                    {
                        "label": "Crane beam",
                        "body": seed,
                        "kind": "fact",
                        "keywords": ["crane", "beam"],
                    }
                ]
            },
            {"verdict": "new", "target_ids": []},
        ]
    )

    def respond(request):
        assert request.url.host == "127.0.0.1"
        body = json.loads(request.content)
        assert body["model"] == "qwen3:1.7b"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(next(replies))}}]}
        )

    provider = memory_app.state.extractor.provider
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    thread = uuid4()
    common = {"principal_id": "local", "machine_id": "laptop", "thread_id": str(thread)}
    try:
        saved = await memory_client.post("/v1/remember", json={**common, "text": note})
        assert saved.status_code == 200, saved.text
        assert saved.json()["ok"] and saved.json()["label"] == "Pump valve"
        seeded = await memory_client.post(
            "/v1/seeds",
            json={
                **common,
                "source_name": "manual.md",
                "markdown": markdown,
                "batch_uid": str(uuid4()),
            },
        )
        assert seeded.status_code == 200, seeded.text
        assert [card["candidate"]["body"] for card in seeded.json()["cards"]] == [seed]
        async with memory_session_factory() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT thread_id, model FROM spend_event WHERE product_type='llm.request'"
                    )
                )
            ).all()
            assert rows == [(thread, "qwen3:1.7b")] * 3
    finally:
        await provider.aclose()


async def test_imported_prompt_respects_owner_edits_and_restores(memory_client):
    """P2 / SD-178: reconnecting an older Harness must never resurrect a restored prompt."""
    url = "/v1/agent-prompts/remember.divide"
    owner = {"principal_id": "local"}
    legacy = {"text": "Keep the original dates.", "base_hash": "1" * 64}

    async def imported():
        response = await memory_client.put(url, params={**owner, "if_absent": True}, json=legacy)
        assert response.status_code == 200, response.text
        return response.json()

    assert (await imported())["text"] == legacy["text"]
    for wording in ("Prefer the newer wording.", None):
        saved = await memory_client.put(url, params=owner, json={**legacy, "text": wording})
        assert saved.status_code == 200
        assert (await imported()) == saved.json()


async def test_divider_retries_same_edit_and_reinforces_only_complete_family(
    memory_app, memory_client, embedding_provider
):
    """A-049 / SD-178: preserve the exact source, the edit through retry and repeat lineage."""
    from spine.agent_prompts import MEMORY_PROMPTS

    prompt = MEMORY_PROMPTS["remember.divide"]
    params = {"principal_id": "local"}
    edit = {"text": "Keep the schedule together.", "base_hash": prompt.digest}
    path = "/v1/agent-prompts/remember.divide"
    assert (await memory_client.put(path, params=params, json=edit)).is_success
    facts = [
        {"label": "Pump", "body": "The pump stops at noon.", "keywords": ["noon", "pump"]},
        {"label": "Crane", "body": "The crane opens at dawn.", "keywords": ["crane", "dawn"]},
    ]
    source = " ".join(f["body"] for f in facts) * 32
    for i, value in enumerate((source, *(f["body"] for f in facts))):
        embedding_provider.set(value, basis_vector(i))
    sent = []

    class Recorded:
        configured_model = "recorded"

        async def resolve_model(self, *_):
            return self.configured_model

        async def complete(self, messages, **kwargs):
            sent.append(messages)
            if len(sent) == 1:
                assert (
                    await memory_client.put(
                        path, params=params, json={**edit, "text": "New release wording."}
                    )
                ).is_success
                return '{"candidates":[]}'
            return json.dumps({"candidates": facts})

        def finish(self, *_):
            pass

    memory_app.state.extractor.provider = Recorded()
    request = {
        "principal_id": "local",
        "machine_id": "laptop",
        "thread_id": str(uuid4()),
        "text": source,
        "project_key": "dock",
        "origin_path": "dock.md",
    }
    saved = await memory_client.post("/v1/remember", json=request)
    assert saved.status_code == 200, saved.text
    assert saved.json()["message"] == "Remembered 2 linked memories: 'Pump', 'Crane'."
    assert len(sent) == 2
    assert all(edit["text"] in messages[0]["content"] for messages in sent)
    replay = await memory_client.post("/v1/remember", json=request)
    assert replay.json()["message"] == "Already known — reinforced 'Pump', 'Crane'."
    assert "New release wording." in sent[-1][0]["content"]
    active = (await memory_client.get("/v1/memories", params={"status": "active"})).json()["items"]
    assert {row["body"] for row in active} == {f["body"] for f in facts}
    assert all(
        row["stats"]["reinforcements"] == 1
        and row["origin_thread_id"] == request["thread_id"]
        and row["project_key"] == "dock"
        for row in active
    )
    tombstones = (await memory_client.get("/v1/memories", params={"status": "tombstoned"})).json()[
        "items"
    ]
    assert [row["body"] for row in tombstones] == [source.strip()]


async def test_seed_checks_repairs_and_reuses_pending_document(
    memory_app, memory_client, embedding_provider
):
    """A-033 / ADR-022: repair before queue birth, then reuse the same pending review on retry."""
    fact = "The north gate opens at dawn."
    markdown = "# Hours\n" + fact
    item = {"label": "North gate", "keywords": ["gate", "dawn"], "body": fact, "kind": "fact"}
    for i, value in enumerate((fact, markdown)):
        embedding_provider.set(value, basis_vector(i))
    answers = iter(
        [
            {"candidates": [{**item, "body": "It opens at dawn."}]},
            {"candidates": [item]},
            {"verdict": "merge", "target_ids": [str(uuid4())]},
        ]
    )
    from unittest.mock import AsyncMock, Mock

    provider = Mock()
    provider.resolve_model = AsyncMock(return_value="recorded")
    provider.complete = AsyncMock(side_effect=lambda *_, **kw: json.dumps(next(answers)))
    memory_app.state.extractor.provider = provider
    body = {
        "principal_id": "local",
        "machine_id": "desk",
        "batch_uid": str(uuid4()),
        "markdown": markdown,
        "source_name": "pasted-2026-12-05T04-11-00Z.md",
    }
    first = await memory_client.post("/v1/seeds", json=body)
    assert first.status_code == 200, first.text
    replay = await memory_client.post(
        "/v1/seeds",
        json={**body, "batch_uid": str(uuid4()), "source_name": "pasted-2026-12-06T04-11-00Z.md"},
    )
    assert replay.json() == first.json()
    [card] = first.json()["cards"]
    assert (card["candidate"]["body"], card["verdict"], card["source_name"], card["state"]) == (
        fact,
        "new",
        "pasted.md",
        "pending",
    )
    assert len(provider.complete.await_args_list) == 3
    assert (
        "does not name its own subject"
        in provider.complete.await_args_list[1].args[0][1]["content"]
    )


async def test_prepared_outbox_fact_keeps_lineage_without_model(memory_client, embedding_provider):
    """A-079: the earlier outbox already drafted the fact and recorded its origin."""
    fact = "The station displays the tide table."
    embedding_provider.set(fact, basis_vector(0))
    request = dict(
        principal_id="local",
        machine_id="desk",
        editor="user",
        kind="fact",
        label="Harbor tide",
        body=fact,
        keywords=["harbor", "tide"],
        origin_thread_id=str(uuid4()),
        thread_origin="original thread",
    )
    for message in ("Remembered", "Already known"):
        reply = await memory_client.post("/v1/remember", json=request)
        assert reply.status_code == 200 and reply.json()["message"].startswith(message), reply.text
    [unit] = (await memory_client.get("/v1/memories", params={"status": "active"})).json()["items"]
    assert unit["origin_thread_id"] == request["origin_thread_id"]
    assert unit["thread_origin"] == request["thread_origin"]
    assert unit["stats"]["reinforcements"] == 1


@pytest.mark.parametrize(
    "memory_app",
    [
        {
            "openai_api_key": "recorded",
            "chat_base_url": "http://localhost/v1",
            "chat_model": "recorded",
        }
    ],
    indirect=True,
)
async def test_interrupted_divider_keeps_source_and_charges_its_thread(memory_app, memory_client):
    """A-049 / ADR-024: a truncated list must never silently save part of the source."""
    thread = str(uuid4())
    calls = []

    def truncated(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "recorded"}]})
        calls.append(request.url.host)
        item = dict(label="Dock", body="The dock closes on Sunday.", keywords=["dock", "Sunday"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": json.dumps({"candidates": [item]})},
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 5},
            },
        )

    provider = memory_app.state.extractor.provider
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(truncated))
    try:
        result = (
            await memory_client.post(
                "/v1/remember",
                json=dict(
                    principal_id="local",
                    machine_id="desk",
                    thread_id=thread,
                    text="The dock closes on Sunday. " * 90,
                ),
            )
        ).json()
        assert not result["ok"] and result["usage"] == dict(
            requests=2, input_tokens=16, output_tokens=10
        )
        assert calls == ["localhost", "localhost"]
        assert not (await memory_client.get("/v1/memories")).json()["items"]
    finally:
        await provider.aclose()


def recorded_facts(memory_app, answers):
    from unittest.mock import AsyncMock, Mock

    provider = Mock()
    replies = iter(answers)
    provider.resolve_model = AsyncMock(return_value="recorded")
    provider.complete = AsyncMock(side_effect=lambda *_, **kw: json.dumps(next(replies)))
    memory_app.state.extractor.provider = provider
    return provider


@pytest.mark.parametrize("invalid_first_draft", [False, True])
async def test_short_multi_fact_has_two_divider_attempts(
    memory_app, memory_client, embedding_provider, invalid_first_draft
):
    """A-049: a metadata retry cannot spend either of the divider's two attempts."""
    parts = ["The dock closes at noon.", "The crane lifts copper."]
    source = " ".join(parts)
    for i, s in enumerate([source, *parts]):
        embedding_provider.set(s, basis_vector(i))
    draft = {"label": "Schedule", "keywords": ["time", "dock"], "multiple_facts": True}
    family = {
        "candidates": [
            dict(body=p, label=p.split()[1], keywords=["schedule", "port"]) for p in parts
        ]
    }
    answers = ([{}] if invalid_first_draft else []) + [draft, {"candidates": []}, family]
    provider = recorded_facts(memory_app, answers)
    res = await memory_client.post(
        "/v1/remember", json=dict(principal_id="local", machine_id="desk", text=source)
    )
    assert res.json()["ok"] and "2 linked" in res.json()["message"], res.text
    assert provider.complete.await_count == len(answers)


@pytest.mark.parametrize("bad", [{"label": "Too many letters"}, {"keywords": ["dock", "DOCK"]}])
async def test_seed_rechecks_repaired_metadata_before_verdict(
    memory_app, memory_client, embedding_provider, bad
):
    """A-033 / A-049: a repaired seed must meet the same metadata limits before review."""
    markdown = "The dock opens at noon."
    item = dict(label="Dock", body="It opens at noon.", keywords=["dock", "noon"], kind="fact")
    repaired = {**item, "body": markdown, **bad}
    embedding_provider.set(markdown, basis_vector(0))
    provider = recorded_facts(
        memory_app,
        [{"candidates": [item]}, {"candidates": [repaired]}, {"verdict": "new", "target_ids": []}],
    )
    res = await memory_client.post(
        "/v1/seeds",
        json=dict(
            batch_uid=str(uuid4()),
            principal_id="local",
            machine_id="desk",
            source_name="notes.md",
            markdown=markdown,
            label_max=5,
        ),
    )
    assert res.status_code == 422 and "invalid" in res.text, res.text
    assert provider.complete.await_count == 2
    assert not (
        await memory_client.get("/v1/approval-queue", params={"principal_id": "local"})
    ).json()["cards"]


async def test_label_conflict_fallback_respects_selected_limit(
    memory_app, memory_client, embedding_provider
):
    """A-049: a collision cannot silently widen the owner's chosen label cap."""
    existing = "The gate opens at dawn."
    fact = "Harbor lanterns have brass caps."
    for i, s in enumerate((existing, fact)):
        embedding_provider.set(s, basis_vector(i))
    common = dict(
        principal_id="local",
        machine_id="desk",
        kind="fact",
        label="Hours",
        editor="user",
        keywords=["dock", "gate"],
    )
    assert (await memory_client.post("/v1/remember", json={**common, "body": existing})).json()[
        "ok"
    ]
    # Use the raw route for the new request, which carries the caller's cap.
    recorded_facts(memory_app, [dict(label="Hours", keywords=["brass", "caps"])])
    res = await memory_client.post(
        "/v1/remember", json=dict(principal_id="local", machine_id="desk", text=fact, label_max=5)
    )
    assert res.json()["label"] == "Harbo", res.text


async def test_keyword_repair_preserves_literal_slot_in_generated_words(
    memory_app, memory_client, embedding_provider
):
    """P2 / SD-178: template substitution must leave the supplied keyword text intact."""
    fact = "The ferry leaves at sunrise."
    embedding_provider.set(fact, basis_vector(0))
    provider = recorded_facts(
        memory_app,
        [
            dict(label="Ferry", keywords=["{body}"]),
            dict(label="Ferry", keywords=["ferry", "sunrise"]),
        ],
    )
    res = await memory_client.post(
        "/v1/remember", json=dict(principal_id="local", machine_id="desk", text=fact)
    )
    assert res.json()["ok"]
    prompt = provider.complete.await_args_list[1].args[0][1]["content"]
    assert "['{body}']" in prompt and fact in prompt


async def test_token_overrun_on_last_request_reports_tokens(memory_app, memory_client):
    """A-049: report the cap that stopped a returned draft when its last request was allowed."""
    provider = recorded_facts(memory_app, [])

    def complete(messages, *, job, **kw):
        job.output_tokens += 12
        return json.dumps(dict(label="Dock", keywords=["dock", "hours"]))

    provider.complete.side_effect = complete
    res = await memory_client.post(
        "/v1/remember",
        json=dict(
            principal_id="local",
            machine_id="desk",
            text="The dock shuts at noon.",
            run_request_limit=1,
            run_total_tokens_limit=10,
        ),
    )
    assert res.json()["limit_reached"] == "tokens"


@pytest.mark.parametrize("missing", ["model", "embedding"])
async def test_provider_failure_explicitly_confirms_no_remember_write(
    memory_app, memory_client, missing, embedding_provider, monkeypatch
):
    """A-079: only a proven unsaved remember can return to the retry queue."""
    from unittest.mock import AsyncMock

    from spine.embeddings import EmbeddingTransportError

    if missing == "embedding":
        recorded_facts(memory_app, [dict(label="Dock", keywords=["dock", "hours"])])
        monkeypatch.setattr(
            embedding_provider, "embed", AsyncMock(side_effect=EmbeddingTransportError("offline"))
        )
    res = await memory_client.post(
        "/v1/remember",
        json=dict(principal_id="local", machine_id="desk", text="The dock opens at noon."),
    )
    assert res.status_code == 503 and res.json().get("remember_saved") is False, res.text


async def test_partial_family_reinforcement_never_confirms_no_save(
    memory_app, memory_client, embedding_provider, monkeypatch
):
    """A-079: if one child was reinforced, a later embedding failure must prevent replay."""
    from uuid import uuid4

    from spine.embeddings import EmbeddingTransportError

    children = [
        dict(label="Dock", body="The dock closes at noon.", keywords=["dock", "noon"]),
        dict(label="Cup", body="The copper cup holds water.", keywords=["cup", "water"]),
    ]
    source = " ".join(c["body"] for c in children)
    for i, value in enumerate([source, *(c["body"] for c in children)]):
        embedding_provider.set(value, basis_vector(i))
    req = dict(
        principal_id="local",
        machine_id="desk",
        editor="user",
        origin_thread_id=str(uuid4()),
        source_body=source,
        children=children,
    )
    assert (await memory_client.post("/v1/remember", json=req)).json()["ok"]
    original = memory_app.state.extractor.memory.patch

    async def fails_on_second(command):
        if command.body == children[1]["body"]:
            raise EmbeddingTransportError("provider disconnected")
        return await original(command)

    monkeypatch.setattr(memory_app.state.extractor.memory, "patch", fails_on_second)
    reply = await memory_client.post("/v1/remember", json=req)
    assert reply.json().get("remember_saved") is not False
    rows = (await memory_client.get("/v1/memories", params={"status": "active"})).json()["items"]
    assert {r["label"]: r["stats"].get("reinforcements", 0) for r in rows} == {"Dock": 1, "Cup": 0}
