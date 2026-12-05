import pytest
from conftest import TOKEN
from httpx import ASGITransport, AsyncClient


async def test_extraction_without_a_memory_key_names_the_missing_setting(app):
    """ADR-022 keeps failed machine proposals out of review when the extractor has no key."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/conversation-extractions",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={
                "principal_id": "local",
                "host": "editor",
                "thread": "notebook",
                "messages": [{"id": "m1", "role": "assistant", "text": "Copper is conductive."}],
                "reason": "close",
            },
        )
    assert response.status_code == 503, response.text
    assert "SPINE_OPENAI_API_KEY" in response.json()["detail"]


async def test_concurrent_close_and_idle_resume_one_prepared_review(
    memory_app, memory_client, embedding_provider, monkeypatch
):
    """A-096 and ADR-022 preserve each decision if delivery stops after writing a card."""
    import asyncio

    import pytest
    from conftest import basis_vector

    extractor = memory_app.state.extractor
    body = "The notebook is copper."
    fact = {
        "label": "Notebook",
        "kind": "fact",
        "body": body,
        "keywords": ["notebook", "copper"],
        "source_message_ids": ["a1"],
    }
    embedding_provider.set(body, basis_vector(0))

    summary = dict(working_summary="Copper notebook", open_loops=["Bind the pages"])
    extractor.provider = ScriptedExtractor(
        dict(summary, candidates=[dict(fact, label="x" * 75)]),
        dict(summary, candidates=[dict(fact, body="It is copper.")]),
        dict(candidates=[dict(fact, source_message_ids=[])]),
        dict(verdict="new", target_ids=[]),
    )
    path = "/v1/conversation-extractions"
    request = {
        "principal_id": "local",
        "host": "editor",
        "thread": "copper",
        "reason": "close",
        "messages": [{"id": "a1", "role": "assistant", "text": body, "location": "/work/notebook"}],
    }
    deliver = extractor.queue.extract

    async def lost(receipt):
        await deliver(receipt)
        raise ConnectionError("lost after queue commit")

    with monkeypatch.context() as patch:
        patch.setattr(extractor.queue, "extract", lost)
        with pytest.raises(ConnectionError, match="after queue commit"):
            await memory_client.post(path, json=request)
    a, b = await asyncio.gather(
        memory_client.post(path, json=request),
        memory_client.post(path, json=dict(request, reason="idle")),
    )
    assert a.status_code == b.status_code == 200, (a.text, b.text)
    assert sorted([a.json()["already_extracted"], b.json()["already_extracted"]]) == [False, True]
    assert len(extractor.provider.calls) == 4
    [card] = a.json()["cards"]
    assert b.json()["cards"][0]["item_uid"] == card["item_uid"]
    assert card["candidate"]["body"] == body
    assert card["candidate"]["origin_location"] == "/work/notebook"
    [drawn] = a.json()["facts"]
    assert drawn["source_message_ids"] == ["a1"] and drawn["outcome"]["status"] == "admitted"


@pytest.mark.parametrize("host", ["harness", "another-editor"])
async def test_idle_extracts_the_stored_message_tail_once_even_after_new_journal_events(
    memory_client, memory_app, host
):
    """A-033 and A-057 let Memory learn from an abandoned, backed-up conversation."""
    from datetime import UTC, datetime, timedelta
    from uuid import uuid4

    from spine.extraction.idle import sweep
    from spine.ids import conversation_id

    session_id = str(uuid4()) if host == "harness" else "editor-session"
    thread = str(conversation_id("local", host, session_id))
    old = datetime.now(UTC) - timedelta(days=2)
    messages = [
        dict(
            record_type="message",
            **({} if host == "harness" else dict(host=host, session_id=session_id)),
            captured_at=old.isoformat(),
            tail_message_id="a1",
            message=dict(message_id="a1", role="assistant", content="The notebook is copper."),
        ),
        dict(
            record_type="thread_location",
            captured_at=datetime.now(UTC).isoformat(),
            current_location="/work",
        ),
    ]
    await backup(memory_client, thread, messages)
    extractor = memory_app.state.extractor
    extractor.provider = ScriptedExtractor(
        dict(working_summary="Copper", open_loops=[], candidates=[])
    )
    await sweep(extractor)
    await sweep(extractor)
    closed = await memory_client.post(
        "/v1/conversation-extractions",
        json=dict(principal_id="local", host=host, thread=session_id, reason="close"),
    )
    assert closed.json()["already_extracted"] and closed.json()["working_summary"] == "Copper"
    [call] = extractor.provider.calls
    assert "The notebook is copper." in call[-1]["content"]


async def test_repaired_facts_keep_sources_and_fit_even_after_three_failed_shortening_rounds():
    """SPEC C.6 preserves an overlong fact and its evidence when the model cannot shorten it."""
    from spine.extraction.facts import ExtractionCandidateDraft, checked_facts
    from spine.tokens import cl100k_token_count

    fact = ExtractionCandidateDraft(
        label="Notebook",
        body="copper " * 200,
        kind="fact",
        keywords=["notebook", "copper"],
        source_message_ids=["m4"],
    )
    attempts = []

    async def repeat(prompt):
        attempts.append(prompt)
        return [fact.model_copy(update={"source_message_ids": []})]

    [saved] = await checked_facts([fact], 128, repeat)
    assert len(attempts) == 3 and "too long" in attempts[0]
    assert saved.source_message_ids == ["m4"] and cl100k_token_count(saved.body) <= 128


class ScriptedExtractor:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    async def resolve_model(self, *args):
        return "fixture"

    async def complete(self, messages, **kwargs):
        import json

        self.calls.append(messages)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return json.dumps(response)

    def finish(self, *args):
        pass


def message(mid, parent, captured, **row):
    return dict(
        record_type="message",
        captured_at=captured.isoformat(),
        tail_message_id=mid,
        message=dict(message_id=mid, parentId=parent, role="user", content=mid),
        **row,
    )


async def backup(client, thread, rows):
    import hashlib
    import json

    records = []
    for seq, row in enumerate(rows, 1):
        row.setdefault("captured_at", "2026-01-01T00:00:00+00:00")
        line = json.dumps(dict(thread_id=thread, **row))
        records.append(
            dict(
                thread_id=thread,
                sequence=seq,
                journal_line=line,
                sha256=hashlib.sha256(line.encode()).hexdigest(),
            )
        )
    response = await client.post(
        "/v1/transcripts", json=dict(principal_id="local", records=records)
    )
    assert response.is_success, response.text


async def test_stored_rewind_uses_active_ancestry_and_the_retained_message_clock(
    memory_app, memory_client, monkeypatch
):
    """A-033 and A-057 exclude withdrawn messages from extraction and the idle clock."""
    from datetime import UTC, datetime, timedelta
    from uuid import uuid4

    from spine.extraction.contracts import ConversationExtraction
    from spine.extraction.idle import sweep

    now = datetime.now(UTC)
    old = now - timedelta(days=3)
    thread = str(uuid4())
    root = message("root", None, old)
    del root["message"]["parentId"]
    await backup(
        memory_client,
        thread,
        [
            message("former root", None, old),
            root,
            message("abandoned", "root", old),
            dict(record_type="rewind", tail_message_id="root"),
            message("kept", "root", old),
            message("withdrawn", "kept", now),
            dict(record_type="unstarted_run", tail_message_id="kept"),
        ],
    )
    extractor = memory_app.state.extractor
    request = ConversationExtraction(
        principal_id="local", host="harness", thread=thread, reason="close"
    )
    stored, latest, _ = await extractor.stored(request)
    assert [m.id for m in stored.messages] == ["root", "kept"]
    assert latest == old and stored.tail == "kept"
    extractor.provider = ScriptedExtractor(
        dict(working_summary="kept", open_loops=[], candidates=[])
    )
    await sweep(extractor)
    assert len(extractor.provider.calls) == 1
    from unittest.mock import AsyncMock

    repeat = AsyncMock()
    monkeypatch.setattr(extractor, "run", repeat)
    await sweep(extractor)
    repeat.assert_not_awaited()


async def test_stored_null_message_tail_and_context_only_location(memory_app, memory_client):
    """A-033 keeps the last message and its project folder across context updates."""
    from datetime import UTC, datetime
    from uuid import uuid4

    from spine.extraction.contracts import ConversationExtraction

    thread = str(uuid4())
    await backup(
        memory_client,
        thread,
        [
            dict(record_type="thread_location", current_location="/notes"),
            dict(record_type="thread_context", project_key="book"),
            dict(record_type="thread_context", project_key="book", current_location=None),
            dict(message("root", None, datetime.now(UTC)), tail_message_id=None),
        ],
    )
    stored, _, _ = await memory_app.state.extractor.stored(
        ConversationExtraction(principal_id="local", host="harness", thread=thread, reason="close")
    )
    assert (stored.tail, stored.location, stored.project_key) == ("root", "/notes", "book")


async def test_idle_adopts_a_legacy_extracted_tail_once(memory_app, memory_client, monkeypatch):
    """A-057 keeps an archived pre-migration tail out of subsequent idle sweeps."""
    from datetime import UTC, datetime, timedelta
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from spine.extraction.idle import sweep

    thread = str(uuid4())
    await backup(
        memory_client,
        thread,
        [
            message("root", None, datetime.now(UTC) - timedelta(days=2)),
            dict(record_type="extraction", tail_message_id="root"),
        ],
    )
    extractor = memory_app.state.extractor
    extractor.provider = ScriptedExtractor()
    await sweep(extractor)
    call = AsyncMock(wraps=extractor.run)
    monkeypatch.setattr(extractor, "run", call)
    await sweep(extractor)
    call.assert_not_awaited()
    assert not extractor.provider.calls


def draft(body, ids):
    return dict(
        working_summary="Book",
        open_loops=[],
        candidates=[
            dict(
                label="Notebook",
                kind="fact",
                body=body,
                keywords=["book", "paper"],
                source_message_ids=ids,
            )
        ],
    )


@pytest.mark.parametrize("unavailable", [False, True])
async def test_invalid_verdict_becomes_a_new_card(
    memory_app, memory_client, embedding_provider, unavailable
):
    """ADR-022 keeps the proposed fact when both verdict replies contain unusable IDs."""
    from conftest import basis_vector

    body = "The notebook uses copper covers."
    embedding_provider.set(body, basis_vector(0))
    invalid = dict(verdict="merge", target_ids=["not-an-id"])
    from spine.curation.provider import MemoryModelError

    replies = [MemoryModelError("Verdict unavailable")] if unavailable else [invalid, invalid]
    memory_app.state.extractor.provider = ScriptedExtractor(draft(body, ["a"]), *replies)
    result = await memory_client.post(
        "/v1/conversation-extractions",
        json=dict(
            principal_id="local",
            host="editor",
            thread="book",
            reason="close",
            messages=[dict(id="a", role="assistant", text=body)],
        ),
    )
    assert result.status_code == 200, result.text
    assert result.json()["facts"][0]["verdict"] == "new" and len(result.json()["cards"]) == 1


@pytest.mark.parametrize("mixed", [False, True])
async def test_compaction_retries_return_the_run_cards_and_preserve_each_folder(
    memory_app, memory_client, embedding_provider, mixed
):
    """A-079 and ADR-022 keep provenance and the same review receipts across retries."""
    from conftest import basis_vector

    path = "/v1/conversation-extractions"
    runs = []
    for i, (folders, expected) in enumerate(
        [
            (["/one"], "/one"),
            ([], "/thread"),
            (["one", "two"], "/thread"),
            (
                ["/one", "relative"] if mixed else ["/two/a", "/two/b"],
                "/thread" if mixed else "/two",
            ),
        ]
    ):
        body = f"The notebook has {i + 1} paper inserts."
        embedding_provider.set(body, basis_vector(i))
        messages = [dict(id="a", role="user", text=body)]
        if folders:
            messages = [
                dict(id=str(j), role="user", text=body, location=folder)
                for j, folder in enumerate(folders)
            ]
        memory_app.state.extractor.provider = ScriptedExtractor(
            draft(body, [m["id"] for m in messages]), dict(verdict="new", target_ids=[])
        )
        request = dict(
            host="editor",
            thread="common",
            reason="compaction",
            tail=str(i),
            principal_id="local",
            location="/thread",
            messages=messages,
        )
        result = await memory_client.post(path, json=request)
        assert result.status_code == 200, result.text
        [card] = result.json()["cards"]
        assert card["candidate"]["origin_location"] == expected
        runs.append((request, card))
    cached = await memory_client.post(path, json=runs[0][0])
    assert cached.json()["cards"] == [runs[0][1]]


async def test_extractor_policy_routes(memory_client):
    """A-021 and A-057 give the owner a selectable extraction policy and idle deadline."""
    base = "/v1/conversation-extractions"
    policy = base + "/model-policy"
    assert (await memory_client.get(policy, params={"principal_id": "local"})).json() == {
        "policy": "pinned:openrouter:z-ai/glm-5.3-flash"
    }
    assert (await memory_client.get(policy, params={"principal_id": "other"})).status_code == 403
    for principal, value, status in [
        ("other", "max", 403),
        ("local", "bad", 422),
        ("local", "pinned:openrouter:sample/model", 200),
        ("local", "elbow", 200),
    ]:
        result = await memory_client.put(policy, json=dict(principal_id=principal, policy=value))
        assert result.status_code == status
        if status == 200:
            assert (await memory_client.get(policy, params={"principal_id": "local"})).json() == {
                "policy": value
            }


async def test_idle_cutoff_and_disabled_route(memory_app, memory_client):
    """A-057 gives backup-off hosts the same idle deadline as the stored thread worker."""
    from datetime import UTC, datetime, timedelta

    base = "/v1/conversation-extractions"
    cutoff = datetime.fromisoformat(
        (await memory_client.get(base + "/idle-cutoff")).json()["cutoff"]
    )
    assert abs((datetime.now(UTC) - cutoff) - timedelta(hours=24)) < timedelta(seconds=5)
    memory_app.state.extractor.settings.extraction_idle_hours = None
    assert (await memory_client.get(base + "/idle-cutoff")).json() == {"cutoff": None}


async def test_known_and_refused_merge_verdicts_use_the_existing_review_queue(
    memory_client, memory_app, embedding_provider
):
    """ADR-022 and A-032 count known facts and offer a new card when a merge target goes stale."""
    from conftest import basis_vector

    base = "The archive uses paper folders."
    fresh = "The archive stores copper notebooks."
    for i, body in enumerate([base, fresh]):
        embedding_provider.set(body, basis_vector(i))
    response = await memory_client.post(
        "/v1/memories",
        json=dict(
            principal_id="local",
            label="Archive",
            body=base,
            kind="fact",
            editor="user",
            machine_id="fixture",
        ),
    )
    assert response.is_success, response.text
    uid = response.json()["created"]["memory_id"]
    for verdict, body in [("already_known", base), ("merge", fresh)]:
        memory_app.state.extractor.provider = ScriptedExtractor(
            draft(body, ["m"]), dict(verdict=verdict, target_ids=[uid, uid])
        )
        response = await memory_client.post(
            "/v1/conversation-extractions",
            json=dict(
                principal_id="local",
                host="editor",
                thread=verdict,
                reason="close",
                messages=[dict(id="m", role="user", text=body)],
            ),
        )
        assert response.is_success, response.text
        result = response.json()
        if verdict == "already_known":
            assert result["duplicate_count"] == 1 and result["cards"] == []
            assert result["facts"][0]["outcome"]["memory_id"] == uid
        else:
            assert result["facts"][0]["verdict"] == "merge"
            assert result["cards"][0]["verdict"] == "new"


async def test_extractor_spend_has_one_reference_per_provider_call(
    monkeypatch, memory_session_factory
):
    """A-021 and A-086 attribute each extractor call and fall back when its catalog is offline."""
    from datetime import UTC, datetime
    from decimal import Decimal
    from unittest.mock import AsyncMock

    import httpx

    from spine.curation.policy import ExtractorPolicy
    from spine.curation.provider import OpenRouterBackgroundProvider
    from spine.ids import mint_ulid
    from spine.model_policy import BenchmarkModel, ModelCatalog, ModelCatalogUnavailable, ModelRoute

    spend = AsyncMock()
    policy = ExtractorPolicy(memory_session_factory, "openrouter:vendor/fallback")
    await policy.save("local", "elbow")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        )
    ) as client:
        provider = OpenRouterBackgroundProvider(
            api_key="fixture",
            model="openrouter:vendor/fallback",
            policy=policy,
            spend_service=spend,
            client=client,
        )
        try:
            run = mint_ulid()
            for _ in range(2):
                await provider.complete(
                    [], model="fixture", run_uid=run, principal_id="local", machine_id="fixture"
                )
            events = [call.args[0][0] for call in spend.append.await_args_list]
            assert len({event.ref for event in events}) == 2
            slug = "vendor/selected"
            catalog = ModelCatalog(
                rows=(BenchmarkModel(slug, Decimal(20), Decimal(1), Decimal(1)),),
                model_routes={slug: ModelRoute(slug, 5000)},
                fetched_at=datetime.now(UTC),
            )
            monkeypatch.setattr(provider._catalog, "load", AsyncMock(return_value=catalog))
            assert await provider.resolve_model("local", mint_ulid()) == slug
            monkeypatch.setattr(
                provider._catalog, "load", AsyncMock(side_effect=ModelCatalogUnavailable("offline"))
            )
            assert await provider.resolve_model("local", mint_ulid()) == "vendor/fallback"
            provider._catalog.load.assert_awaited_once()
        finally:
            await provider.aclose()


async def test_elbow_without_a_catalog_uses_the_configured_local_model(
    memory_session_factory, monkeypatch
):
    """A-021 lets the configured local model serve extraction when it has no benchmark table."""
    from unittest.mock import AsyncMock

    from spine.curation.policy import ExtractorPolicy
    from spine.curation.provider import OpenRouterBackgroundProvider
    from spine.model_policy import ModelCatalogUnavailable

    base = "http://fixture/v1"
    provider = OpenRouterBackgroundProvider(
        api_key="fixture",
        base_url=base,
        model="local-model",
        spend_service=AsyncMock(),
        policy=ExtractorPolicy(memory_session_factory, "local-model", base_url=base),
    )
    try:
        monkeypatch.setattr(
            provider._catalog, "load", AsyncMock(side_effect=ModelCatalogUnavailable("offline"))
        )
        assert await provider.resolve_model("local", "test") == "local-model"
    finally:
        await provider.aclose()


async def test_one_close_groups_each_card_by_its_own_source_folder(
    memory_app, memory_client, embedding_provider
):
    """A-033 and ADR-022 retain the source folder for each card in one review batch."""
    from conftest import basis_vector

    locations = ["/project/alpha", "/project/beta", None]
    messages = []
    facts = []
    for index, location in enumerate(locations):
        body = f"The project keeps notebook number {index}."
        embedding_provider.set(body, basis_vector(index))
        mid = f"u{index}"
        messages.append(dict(id=mid, role="user", text=body, location=location))
        facts.extend(draft(body, [mid])["candidates"])
    memory_app.state.extractor.provider = ScriptedExtractor(
        dict(working_summary="Notebooks", open_loops=[], candidates=facts),
        *[dict(verdict="new", target_ids=[]) for _ in facts],
    )
    result = await memory_client.post(
        "/v1/conversation-extractions",
        json=dict(
            principal_id="local",
            host="editor",
            thread="folders",
            reason="close",
            location="/project",
            messages=messages,
        ),
    )
    assert result.is_success, result.text
    assert {
        card["candidate"]["body"]: card["candidate"]["origin_location"]
        for card in result.json()["cards"]
    } == {m["text"]: m["location"] or "/project" for m in messages}


@pytest.mark.parametrize("kind", ["curator", "extractor"])
@pytest.mark.parametrize("model", ["local-model", "qwen3:1.7b"])
async def test_local_background_roles_use_offline_init_names(
    memory_session_factory, monkeypatch, kind, model
):
    """A-021 preserves the wire model on the offline home's OpenAI-compatible server."""
    from unittest.mock import AsyncMock

    from spine.curation.policy import CuratorPolicy, ExtractorPolicy
    from spine.curation.provider import OpenRouterBackgroundProvider, OpenRouterCuratorProvider

    base = "http://127.0.0.1:11434/v1/"
    store = (CuratorPolicy if kind == "curator" else ExtractorPolicy)(
        memory_session_factory, model, base_url=base
    )
    provider = (OpenRouterCuratorProvider if kind == "curator" else OpenRouterBackgroundProvider)(
        api_key="fixture", model=model, base_url=base, policy=store, spend_service=AsyncMock()
    )
    try:
        catalog = AsyncMock(
            side_effect=AssertionError("local server must not query the broker catalog")
        )
        monkeypatch.setattr(provider._catalog, "load", catalog)
        assert await store.read("local") == f"pinned:openai:{model}"
        assert await provider.resolve_model("local", "default") == model
        for policy, expected in [
            ("pinned:openai:other", "other"),
            ("elbow", model),
            ("max", model),
        ]:
            await store.save("local", policy)
            assert await provider.resolve_model("local", policy) == expected
        catalog.assert_not_awaited()
    finally:
        await provider.aclose()


@pytest.mark.parametrize("both_refused", [False, True])
async def test_no_endpoints_retries_the_configured_model_once(
    memory_app, memory_client, embedding_provider, both_refused
):
    """A-086 and A-021 preserve background routing and attribute the actual fallback model."""
    import json
    from unittest.mock import AsyncMock

    import httpx
    from conftest import basis_vector

    from spine.curation.provider import OpenRouterBackgroundProvider

    policy = memory_app.state.extractor_policy
    await policy.save("local", "pinned:openrouter:vendor/unreachable")
    calls = []
    body = "The copper book contains indexes."
    embedding_provider.set(body, basis_vector(0))

    def respond(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": []})
        data = json.loads(req.content)
        calls.append(data["model"])
        assert data["provider"]["require_parameters"]
        if both_refused or len(calls) == 1:
            return httpx.Response(
                404,
                json={
                    "error": {
                        "message": "No endpoints found that can handle the requested parameters"
                    }
                },
            )
        content = draft(body, ["m"]) if len(calls) == 2 else dict(verdict="new", target_ids=[])
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(content)}}]}
        )

    spend = AsyncMock()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = OpenRouterBackgroundProvider(
            api_key="fixture",
            model="openrouter:vendor/configured",
            base_url="https://openrouter.ai/api/v1/",
            client=client,
            policy=policy,
            spend_service=spend,
        )
        memory_app.state.extractor.provider = provider
        try:
            res = await memory_client.post(
                "/v1/conversation-extractions",
                json=dict(
                    host="editor",
                    principal_id="local",
                    thread="fallback",
                    reason="close",
                    messages=[dict(id="m", role="user", text=body)],
                ),
            )
            if both_refused:
                assert res.status_code == 503 and "refused by the provider" in res.json()["detail"]
                version = res.headers["x-extractor-configuration"]
                state = await memory_client.get(
                    "/v1/conversation-extractions/configuration", params={"principal_id": "local"}
                )
                assert state.json()["version"] == version
                await policy.save("local", "max")
                changed = await memory_client.get(
                    "/v1/conversation-extractions/configuration", params={"principal_id": "local"}
                )
                assert changed.json()["version"] != version
                assert calls == ["vendor/unreachable", "vendor/configured"]
            else:
                assert res.is_success, res.text
                assert calls == ["vendor/unreachable", "vendor/configured", "vendor/configured"]
                assert (
                    res.json()["model"] == "vendor/configured"
                    and res.json()["fallback_from"] == "vendor/unreachable"
                )
                assert [c.args[0][0].model for c in spend.append.await_args_list] == calls[1:]
        finally:
            await provider.aclose()


async def test_bad_candidate_is_isolated_from_other_cards(
    memory_app, memory_client, embedding_provider
):
    """ADR-022 and A-033 preserve valid cards when a sibling fails the queue shape."""
    from conftest import basis_vector

    body = "The copper book contains indexes."
    bad = "The brass map uses squares."
    for i, b in enumerate([body, bad]):
        embedding_provider.set(b, basis_vector(i))
    candidates = [
        dict(draft(b, ["m", "n"])["candidates"][0], label=label, keywords=keywords)
        for b, label, keywords in [
            (bad, " ", ["brass", "map"]),
            (bad, "Map", ["Copper", "copper"]),
            (body, "Book", [" ", "Copper", "copper", "Index"]),
        ]
    ]
    memory_app.state.extractor.provider = ScriptedExtractor(
        dict(working_summary="Book", open_loops=[], candidates=candidates),
        *[dict(verdict="new", target_ids=[]) for _ in candidates],
    )
    res = await memory_client.post(
        "/v1/conversation-extractions",
        json=dict(
            host="editor",
            principal_id="local",
            thread="shape",
            reason="compaction",
            location="/thread",
            messages=[
                dict(id="m", role="user", text=body, location="one"),
                dict(id="n", role="user", text=bad, location="two"),
            ],
        ),
    )
    assert res.is_success, res.text
    [card] = res.json()["cards"]
    assert (
        card["candidate"]["keywords"] == ["copper", "index"]
        and card["candidate"]["origin_location"] == "/thread"
    )
    assert [
        fact["body"] for fact in res.json()["facts"] if fact["outcome"]["status"] == "admitted"
    ] == [body]


@pytest.mark.parametrize("close_word", ["closeword", None])
async def test_late_compaction_and_replayed_close_partition_the_backed_up_exchange(
    memory_client, memory_app, tmp_path, monkeypatch, close_word
):
    """ADR-016 and A-057 preserve both spans when close succeeds before a failed cut retries."""
    import json
    from contextlib import closing

    from spine.extraction.idle import sweep
    from spine.host_capture import drain
    from spine.host_hook import Hook, dispatch

    monkeypatch.setenv("SPINE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SPINE_TOKEN", "scratch")
    monkeypatch.setenv("OSIMOS_HOME", str(tmp_path))
    monkeypatch.setattr("spine.host_capture.wake", lambda *_: None)
    transcript = tmp_path / "rollout"
    event = dict(session_id="late", cwd=str(tmp_path), transcript_path=str(transcript))
    records, cuts = [], []

    def request(path, body, timeout):
        if path == "/v1/transcripts":
            records.extend(body["records"])
        elif path.endswith("extractions"):
            cuts.append(body)
            if body["reason"] == "compaction" and len(cuts) == 1:
                raise ConnectionError("unavailable before extraction")

    hook = Hook("codex", "late")
    hook.request = request
    with closing(hook.db):
        for name, word in [("PreCompact", "cutword"), ("SessionEnd", close_word)]:
            if word is None:
                dispatch("codex", dict(event, hook_event_name=name), 3)
                continue
            with transcript.open("a") as stream:
                print(
                    json.dumps(
                        dict(
                            type="response_item",
                            timestamp="2026-01-01T00:00:00Z",
                            payload=dict(type="message", role="user", content=word, id=word),
                        )
                    ),
                    file=stream,
                )
            dispatch("codex", dict(event, hook_event_name=name), 3)
        drain(hook, "", -1)
        drain(hook, "", -1)
    cut, close, retry = cuts
    assert cut == retry and close["reason"] == "close"
    appended = await memory_client.post(
        "/v1/transcripts", json=dict(principal_id="local", records=records)
    )
    assert appended.is_success, appended.text
    extractor = memory_app.state.extractor
    extractor.provider = ScriptedExtractor(
        *[dict(working_summary="summary", open_loops=[], candidates=[])] * 2
    )
    for index, body in enumerate([close, retry, close, cut]):
        result = await memory_client.post("/v1/conversation-extractions", json=body)
        assert result.is_success, result.text
        assert result.json()["already_extracted"] == (index >= 2 or (index == 1 and not close_word))
        if index == 0:
            await sweep(extractor)
    prompts = [call[-1]["content"] for call in extractor.provider.calls]
    assert len(prompts) == (2 if close_word else 1)
    assert "cutword" in prompts[-1] and "closeword" not in prompts[-1]
    if close_word:
        assert close_word in prompts[0] and "cutword" not in prompts[0]


@pytest.mark.parametrize("first,second", [("compaction", "close"), ("close", "compaction")])
async def test_sequential_online_boundaries_extract_one_span(
    memory_app, memory_client, first, second
):
    """A-057 keeps successive host boundaries at a completed tail from repeating model work."""
    from datetime import UTC, datetime

    from spine.ids import conversation_id

    host, session = "codex", "online"
    thread = str(conversation_id("local", host, session))
    marker = dict(record_type="host_extraction_boundary", tail_message_id="word")
    rows = [message("word", None, datetime.now(UTC)), dict(marker, reason=first, after=None)]
    provider = ScriptedExtractor(
        *[dict(working_summary="one span", open_loops=[], candidates=[])] * 2
    )
    memory_app.state.extractor.provider = provider
    for reason in (first, second):
        await backup(memory_client, thread, rows)
        result = await memory_client.post(
            "/v1/conversation-extractions",
            json=dict(principal_id="local", host=host, thread=session, tail="word", reason=reason),
        )
        assert result.is_success, result.text
        rows.extend(
            [
                dict(record_type="extraction", tail_message_id="word"),
                dict(marker, reason=second, after="word"),
            ]
        )
    assert len(provider.calls) == 1


async def test_prompt_snapshot_releases_its_connection_before_the_extractor_request(
    memory_app, memory_client, memory_session_factory
):
    """P2 / SD-177 / ADR-022: extractors can wait on the model without holding a connection."""
    from spine.agent_prompts import MEMORY_PROMPTS

    pool = memory_session_factory.kw["bind"].sync_engine.pool
    observations = []

    class Provider(ScriptedExtractor):
        async def complete(self, messages, **kwargs):
            observations.append((pool.checkedout(), messages[0]["content"]))
            return await super().complete(messages, **kwargs)

    extractor = memory_app.state.extractor
    extractor.provider = Provider(dict(working_summary="Meeting", open_loops=[], candidates=[]))
    prompt = MEMORY_PROMPTS["extract.facts"]
    save = await memory_client.put(
        "/v1/agent-prompts/extract.facts",
        params={"principal_id": "local"},
        json={"text": "Keep meeting dates.", "base_hash": prompt.digest},
    )
    assert save.status_code == 200
    response = await memory_client.post(
        "/v1/conversation-extractions",
        json={
            "principal_id": "local",
            "host": "editor",
            "thread": "pool-test",
            "reason": "compaction",
            "messages": [{"id": "m1", "role": "user", "text": "The group meets on Monday."}],
        },
    )
    assert response.status_code == 200, response.text
    [(checked_out, words)] = observations
    assert "Keep meeting dates." in words
    assert checked_out == 0


@pytest.mark.parametrize(
    ("policy_id", "thread", "fallback", "expected"),
    [
        ("baseline", None, "Home {messages}", "Home {messages}"),
        ("manual-previous", None, "Home {messages}", "Home {messages}"),
        ("generation-2", None, "Home {messages}", "Learned {messages}"),
        ("generation-2", "Thread {messages}", "Home {messages}", "Thread {messages}"),
        ("baseline", None, None, "Memory {messages}"),
        ("manual-previous", None, None, "Memory {messages}"),
    ],
)
async def test_compaction_prompt_precedence_preserves_the_incumbent_size(
    memory_app, memory_client, monkeypatch, policy_id, thread, fallback, expected
):
    """P2 / SD-177: changing summary words must preserve the size and policy fields."""
    import json

    from spine.agent_prompts import MEMORY_PROMPTS
    from spine.extraction import service

    summary = MEMORY_PROMPTS["extract.summary"]
    url = "/v1/agent-prompts/extract.summary"
    edit = {"base_hash": summary.digest, "text": "Memory {messages}"}
    saved = await memory_client.put(url, params={"principal_id": "local"}, json=edit)
    assert saved.status_code == 200, saved.text
    invalid = await memory_client.put(
        url, params={"principal_id": "local"}, json={**edit, "text": "Missing slot"}
    )
    assert invalid.status_code == 422 and "{messages}" in invalid.json()["detail"]

    async def snapshot(session, owner):
        return {
            "active": {
                "id": policy_id,
                "parent": "previous",
                "instructions": "Learned {messages}",
                "memory_size": 17,
                "marker": "retained",
            }
        }

    monkeypatch.setattr(service, "compaction_snapshot", snapshot)
    memory_app.state.extractor.provider = ScriptedExtractor(
        dict(working_summary="", open_loops=[], candidates=[])
    )
    messages = [{"id": "one", "role": "user", "text": "Keep the next date."}]
    response = await memory_client.post(
        "/v1/conversation-extractions",
        json={
            "principal_id": "local",
            "host": "editor",
            "thread": "policies",
            "reason": "compaction",
            "fallback_instructions": fallback,
            "instructions": thread,
            "messages": messages,
        },
    )
    assert response.status_code == 200, response.text
    request = memory_app.state.extractor.provider.calls[0][-1]["content"]
    assert request.partition("\nReturn JSON matching ")[0] == (
        "Each memory must fit 17 cl100k tokens.\n"
        + expected.replace("{messages}", json.dumps(messages))
    )
    policy = response.json()["policy"]
    assert (policy["instructions"], policy["memory_size"], policy.get("marker")) == (
        expected,
        17,
        "retained",
    )
