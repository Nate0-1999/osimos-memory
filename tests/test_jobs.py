"""SD-059 / PLAN M3SJ: durable jobs survive service lifetimes without duplicate runs."""

from uuid import uuid4

import pytest
from sqlalchemy import text

from spine.ids import mint_ulid


@pytest.mark.asyncio
async def test_saved_recipe_claims_are_atomic_and_scoped(memory_client, memory_session_factory):
    """SPEC C.4 / M3SJ: replay, concurrent claim, scope and restart preserve one execution."""
    job_id = mint_ulid()
    owner = {"principal_id": "jobs-verification", "machine_id": "jobs-machine"}
    definition = {
        "name": "Check",
        "prompt": "Write hello",
        "folder": "/tmp",
        "model_policy": "pinned:openai/gpt-4.1-nano",
        "budget_usd": "0.1",
        "exit_condition": "test -f hello",
        "cron": "* * * * *",
    }
    saved = await memory_client.put(
        f"/v1/jobs/{job_id}",
        json={
            **owner,
            "definition": definition,
            "expected_revision": 0,
        },
    )
    assert saved.status_code == 200, saved.text
    body = {
        **owner,
        "run_id": mint_ulid(),
        "thread_id": str(uuid4()),
        "trigger_key": "manual-1",
        "expected_revision": 1,
        "manual": True,
    }
    first = await memory_client.post(f"/v1/jobs/{job_id}/runs", json=body)
    assert first.status_code == 200, first.text
    assert (await memory_client.post(f"/v1/jobs/{job_id}/runs", json=body)).status_code == 409
    hidden = await memory_client.get("/v1/jobs", params={**owner, "principal_id": "other"})
    assert hidden.json() == {"jobs": [], "runs": []}
    assert (
        await memory_client.post(
            f"/v1/job-runs/{body['run_id']}/finish",
            json={
                **owner,
                "principal_id": "other",
                "state": "completed",
                "verdict": "wrong owner",
            },
        )
    ).status_code == 409
    finish = await memory_client.post(
        f"/v1/job-runs/{body['run_id']}/finish",
        json={
            **owner,
            "state": "completed",
            "verdict": "Exit check passed.",
        },
    )
    assert finish.status_code == 200
    finish_path = f"/v1/job-runs/{body['run_id']}/finish"
    result = {**owner, "state": "completed", "verdict": "Exit check passed."}
    replay = await memory_client.post(finish_path, json=result)
    assert replay.status_code == 200
    assert replay.json() == finish.json()
    for change in ({"state": "interrupted"}, {"verdict": "Different"}, {"machine_id": "other"}):
        assert (await memory_client.post(finish_path, json={**result, **change})).status_code == 409
    from spine.jobs import JobService

    restarted = JobService(memory_session_factory)
    restored = await restarted.list(**owner)
    assert restored["runs"][0]["definition"] == saved.json()["definition"]
    assert restored["runs"][0]["state"] == "completed"
    async with memory_session_factory() as session, session.begin():
        await session.execute(
            text("UPDATE workflow_job SET next_run_at=now()-interval '1 minute' WHERE job_id=:id"),
            {"id": job_id},
        )
    due = (await restarted.list(**owner))["jobs"][0]
    body.update(
        run_id=mint_ulid(),
        thread_id=str(uuid4()),
        manual=False,
        trigger_key=due["next_run_at"].isoformat(),
    )
    assert (await memory_client.post(f"/v1/jobs/{job_id}/runs", json=body)).status_code == 200
    assert (await memory_client.post(f"/v1/jobs/{job_id}/runs", json=body)).status_code == 409


@pytest.mark.asyncio
async def test_bad_schedule_does_not_save(memory_client):
    """SPEC C.4 / M3SJ: a cron typo is caught at authoring time, before daemon work."""
    result = await memory_client.put(
        f"/v1/jobs/{mint_ulid()}",
        json={
            "principal_id": "jobs-verification",
            "machine_id": "machine",
            "expected_revision": 0,
            "definition": {
                "name": "Bad cron",
                "prompt": "hello",
                "folder": "/tmp",
                "model_policy": "elbow",
                "budget_usd": "0.1",
                "exit_condition": "true",
                "cron": "every minute",
            },
        },
    )
    assert result.status_code == 422


@pytest.mark.asyncio
async def test_request_replay_preserves_input_deadline_and_saved_revision(memory_client):
    """A-084: retries must keep the approved definition, input and original run deadline."""
    job_id = mint_ulid()
    owner = {"principal_id": "verification", "machine_id": "local"}
    definition = {
        "name": "Notes",
        "prompt": "Summarize",
        "folder": "/tmp",
        "model_policy": "auto",
        "budget_usd": "1",
        "exit_condition": "true",
        "request_timeout_seconds": 30,
        "memory_scope": "none",
    }
    path = f"/v1/jobs/{job_id}"
    assert (
        await memory_client.put(
            path, json={**owner, "definition": definition, "expected_revision": 0}
        )
    ).status_code == 200
    body = {
        **owner,
        "run_id": mint_ulid(),
        "thread_id": str(uuid4()),
        "trigger_key": str(uuid4()),
        "request_text": "Two notes",
        "expected_revision": 1,
        "manual": True,
    }
    assert (
        await memory_client.post(path + "/runs", json={**body, "request_text": "  "})
    ).status_code == 422
    run = (await memory_client.post(path + "/runs", json=body)).json()
    assert run["request"]["input"] == body["request_text"]
    assert run["request"]["sender"] == owner["principal_id"]
    assert run["request"]["revision"] == 1
    assert run["request"]["deadline"] > run["request"]["received"]
    replay = {**body, "run_id": mint_ulid(), "thread_id": str(uuid4())}
    assert (await memory_client.post(path + "/runs", json=replay)).json() == run
    assert (
        await memory_client.post(path + "/runs", json={**replay, "request_text": "changed"})
    ).status_code == 409


@pytest.mark.asyncio
async def test_partial_request_answer_survives_acknowledgement_retry(memory_client):
    """A-069 / SD-155: a lost acknowledgement preserves the partial answer and its human flag."""
    owner = {"principal_id": "verification", "machine_id": "local"}
    job = f"/v1/jobs/{mint_ulid()}"
    definition = {
        "name": "Letters",
        "prompt": "Sort letters",
        "folder": "/tmp",
        "model_policy": "elbow",
        "budget_usd": "0.12",
        "exit_condition": "done",
        "memory_scope": "none",
        "request_timeout_seconds": 90,
        "max_pieces": 4,
        "max_attempts": 3,
    }
    saved = await memory_client.put(
        job, json={**owner, "definition": definition, "expected_revision": 0}
    )
    assert saved.status_code == 200
    run_id = mint_ulid()
    run = await memory_client.post(
        job + "/runs",
        json={
            **owner,
            "run_id": run_id,
            "thread_id": str(uuid4()),
            "trigger_key": str(uuid4()),
            "request_text": "Classify these letters",
            "expected_revision": 1,
            "manual": True,
        },
    )
    assert run.json()["definition"]["max_attempts"] == 3
    assert run.json()["definition"]["max_pieces"] == 4
    answer = {
        **owner,
        "state": "failed",
        "verdict": "A: sorted\nB: missing date",
        "needs_person": True,
    }
    path = f"/v1/job-runs/{run_id}/finish"
    first = (await memory_client.post(path, json=answer)).json()
    assert first["request"]["needs_person"] and first["verdict"] == answer["verdict"]
    assert (await memory_client.post(path, json=answer)).json() == first
    assert (
        await memory_client.post(path, json={**answer, "needs_person": False})
    ).status_code == 409
