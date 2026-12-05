"""Conditional Stage reads against the real PostgreSQL projection and write paths."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from test_m2k_api import _insert_graph_fixture
from test_spend import _event

from spine.m2k.service import M2KService
from spine.spend.service import SpendService

HEADER = "X-Osimos-Revision"


async def graph(client, revision="", principal="owner", ids=None):
    return await client.post(
        "/v1/memory-graph/query",
        headers={HEADER: revision},
        json={"principal_id": principal, "memory_ids": ids},
    )


async def spend(client, revision="", principal="owner", scope="principal"):
    return await client.get(
        "/v1/spend/table",
        headers={HEADER: revision},
        params={"principal_id": principal, "scope": scope},
    )


def unchanged(response):
    assert response.status_code == 204 and not response.content
    assert response.headers["X-Nocturne-As-Of"] == response.headers["X-Osimos-As-Of"]
    assert datetime.fromisoformat(response.headers["X-Osimos-As-Of"]).tzinfo


@pytest.mark.parametrize("mutation", ["edit", "retire", "edge", "revision", "replace_edge"])
async def test_graph_revision_covers_head_and_lineage_writes(
    memory_client, memory_session_factory, mutation
):
    """A-035: a conditional graph must deliver a changed head, edge or historical revision."""
    first = await graph(memory_client)
    assert first.status_code == 200
    await _insert_graph_fixture(memory_session_factory)
    before = await graph(memory_client, first.headers[HEADER])
    assert before.status_code == 200 and len(before.json()["nodes"]) == 2
    unchanged(await graph(memory_client, before.headers[HEADER]))
    statements = {
        "edit": "UPDATE memory_unit SET label='edited'",
        "retire": "UPDATE memory_unit SET status='tombstoned'",
        "edge": "UPDATE memory_edge SET edge_type='supersedes'",
        "revision": "UPDATE memory_revision SET body='corrected'",
        "replace_edge": """WITH removed AS (DELETE FROM memory_edge RETURNING *)
            INSERT INTO memory_edge (edge_uid,from_memory_id,to_memory_id,edge_type,created_at)
            SELECT edge_uid,to_memory_id,from_memory_id,'relates_to',created_at FROM removed""",
    }
    async with memory_session_factory.begin() as session:
        await session.execute(text(statements[mutation]))
    after = await graph(memory_client, before.headers[HEADER])
    assert after.status_code == 200 and after.headers[HEADER] != before.headers[HEADER]
    assert any(after.json()[field] != before.json()[field] for field in ["nodes", "edges"])


async def test_graph_revision_has_the_same_scope_as_its_body(memory_client, memory_session_factory):
    """A-035: empty selections and another principal cannot inherit an unscoped graph."""
    empty = await graph(memory_client, ids=[])
    peer = await graph(memory_client, principal="peer")
    await _insert_graph_fixture(memory_session_factory)
    for r in (empty, peer):
        assert r.json()["nodes"] == []
    assert len((await graph(memory_client)).json()["nodes"]) == 2
    assert (await graph(memory_client, ids=[])).json()["nodes"] == []
    unchanged(await graph(memory_client, empty.headers[HEADER], ids=[]))
    unchanged(await graph(memory_client, peer.headers[HEADER], principal="peer"))
    assert (await graph(memory_client, principal=None)).status_code == 422


async def test_spend_revision_covers_receipt_writes_without_leaking_other_principals(
    memory_client,
    memory_session_factory,
):
    """ADR-024: even a count-neutral restored ledger must invalidate the affected spend table."""
    peer = await spend(memory_client, principal="peer")
    empty = await spend(memory_client)
    row = _event()
    assert (await memory_client.post("/v1/spend/events", json={"events": [row]})).is_success
    before = await spend(memory_client, empty.headers[HEADER])
    assert before.status_code == 200 and len(before.json()["receipts"]) == 1
    unchanged(await spend(memory_client, before.headers[HEADER]))
    unchanged(await spend(memory_client, peer.headers[HEADER], principal="peer"))
    # The product refuses conflicting replays. Simulate a restore through the same
    # truncate and seed path used by the database fixture, retaining the original ID.
    corrected = {**row, "cost_usd": "1.25"}
    assert (
        await memory_client.post("/v1/spend/events", json={"events": [corrected]})
    ).status_code == 409
    async with memory_session_factory.begin() as session:
        await session.execute(text("TRUNCATE spend_event"))
    assert (await memory_client.post("/v1/spend/events", json={"events": [corrected]})).is_success
    after = await spend(memory_client, before.headers[HEADER])
    assert after.status_code == 200 and after.headers[HEADER] != before.headers[HEADER]
    assert after.json()["receipts"][0]["cost_usd"] != before.json()["receipts"][0]["cost_usd"]


@pytest.mark.parametrize("scope", ["principal", "palace"])
async def test_spend_clock_boundaries_match_the_real_projection(
    memory_client, memory_session_factory, monkeypatch, scope
):
    """ADR-024: hourly totals use receipt time and Palace day lanes use materialized minutes."""
    import importlib

    router = importlib.import_module("spine.spend.router")
    start = datetime(2026, 8, 1, 10, tzinfo=UTC)
    now = start + timedelta(minutes=59, seconds=55)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(router, "datetime", Clock)
    row = {**_event(ts=(start + timedelta(seconds=50)).isoformat()), "principal_id": "local"}
    assert (await memory_client.post("/v1/spend/events", json={"events": [row]})).is_success
    async with memory_session_factory.begin() as session:
        await session.execute(text("REFRESH MATERIALIZED VIEW v_spend_rate"))

    async def read(tag=""):
        return await spend(memory_client, tag, principal="local", scope=scope)

    before = await read()
    now = start + timedelta(hours=1, seconds=10)
    unchanged(await read(before.headers[HEADER]))
    now += timedelta(minutes=1)
    expired = await read(before.headers[HEADER])
    assert expired.status_code == 200 and expired.json()["threads"][0]["hourly_receipt_lines"] == 0
    now = start + timedelta(days=1, seconds=10)
    rate = await read(expired.headers[HEADER])
    if scope == "palace":
        assert rate.status_code == 200
        assert not any(lane["dimension"] == "total" for lane in rate.json()["rates"])
    else:
        unchanged(rate)
    now += timedelta(minutes=1)
    day = await read(rate.headers.get(HEADER, expired.headers[HEADER]))
    assert day.status_code == 200 and day.json()["rates"] == []


@pytest.mark.parametrize("feed", ["graph", "spend"])
async def test_concurrent_commit_cannot_mislabel_a_projection(
    memory_client, memory_session_factory, monkeypatch, feed
):
    """A-035 / ADR-024: force a commit between validation and projection in the request itself."""
    cls, name, read = (
        (M2KService, "graph_revision", graph)
        if feed == "graph"
        else (SpendService, "table_revision", spend)
    )
    original = getattr(cls, name)

    async def commit_after_validation(*args, **kwargs):
        revision = await original(*args, **kwargs)
        if feed == "graph":
            await _insert_graph_fixture(memory_session_factory)
        else:
            assert (
                await memory_client.post("/v1/spend/events", json={"events": [_event()]})
            ).is_success
        return revision

    with monkeypatch.context() as patch:
        patch.setattr(cls, name, commit_after_validation)
        first = await read(memory_client)
    field = "nodes" if feed == "graph" else "receipts"
    assert first.status_code == 200 and first.json()[field] == []
    next_read = await read(memory_client, first.headers[HEADER])
    assert next_read.status_code == 200 and next_read.json()[field]


async def test_reconciliation_updates_vitals_without_changing_receipt_projection(
    memory_client, memory_session_factory
):
    """A-037: a reconciliation appends its own row and leaves the visible spend receipts intact."""
    from decimal import Decimal

    from test_reconciliation import _Gateway

    from spine.spend.reconciliation import ReconciliationService
    from spine.vitals.service import VitalsService

    before = await spend(memory_client, principal="local", scope="palace")
    service = ReconciliationService(
        memory_session_factory, _Gateway(Decimal("10")), tolerance_usd=Decimal("0.000001")
    )
    assert (await service.reconcile_once()).status == "baseline"
    vitals = await VitalsService(memory_session_factory, reconciliation_configured=True).snapshot()
    assert vitals.reconciliation.status == "baseline"
    unchanged(await spend(memory_client, before.headers[HEADER], principal="local", scope="palace"))


async def test_materialized_rate_refresh_changes_only_the_projection_that_reads_it(
    memory_client, memory_session_factory
):
    """ADR-024: refreshing the rate view after an append must invalidate an open Palace chart."""
    receipt = {**_event(ts=datetime.now(UTC).isoformat()), "principal_id": "local"}
    assert (await memory_client.post("/v1/spend/events", json={"events": [receipt]})).is_success
    whole = await spend(memory_client, principal="local", scope="palace")
    own = await spend(memory_client, principal="local")
    async with memory_session_factory.begin() as session:
        await session.execute(text("REFRESH MATERIALIZED VIEW v_spend_rate"))
    changed = await spend(memory_client, whole.headers[HEADER], principal="local", scope="palace")
    assert changed.status_code == 200 and changed.json()["rates"] != whole.json()["rates"]
    unchanged(await spend(memory_client, own.headers[HEADER], principal="local"))


@pytest.mark.parametrize("read,expensive_sql", [(graph, "<=>"), (spend, "with base as")])
async def test_matching_validator_skips_the_expensive_query(
    memory_client, memory_session_factory, read, expensive_sql
):
    """A-035 / ADR-024: unchanged reads must skip the expensive PostgreSQL projection."""
    from sqlalchemy import event

    await _insert_graph_fixture(memory_session_factory)
    engine = memory_session_factory.kw["bind"].sync_engine
    statements = []

    def capture(connection, cursor, sql, parameters, context, executemany):
        statements.append(sql.lower())

    event.listen(engine, "before_cursor_execute", capture)
    try:
        first = await read(memory_client)
        assert first.status_code == 200 and any(expensive_sql in sql for sql in statements)
        statements.clear()
        unchanged(await read(memory_client, first.headers[HEADER]))
        assert statements and not any(expensive_sql in sql for sql in statements)
    finally:
        event.remove(engine, "before_cursor_execute", capture)


@pytest.mark.parametrize("feed", ["graph", "spend"])
async def test_published_client_can_renew_each_projection(memory_client, feed):
    """A-035: a request with only the published header receives both validators and timestamps."""

    async def read(tag):
        headers = {"X-Nocturne-Revision": tag}
        if feed == "graph":
            return await memory_client.post(
                "/v1/memory-graph/query",
                headers=headers,
                json={"principal_id": "owner", "memory_ids": None},
            )
        return await memory_client.get(
            "/v1/spend/table", headers=headers, params={"principal_id": "owner"}
        )

    full = await read("")
    assert full.status_code == 200
    assert full.headers["X-Nocturne-Revision"] == full.headers[HEADER]
    unchanged(await read(full.headers["X-Nocturne-Revision"]))
