import json
from pathlib import Path

import pytest

from spine.agent_prompts import MEMORY_PROMPTS


def test_curator_prompt_rejects_blank_without_replacing_its_response_contract():
    """P1 / SD-177: curator edits must keep the verdict format Memory reads."""
    prompt = MEMORY_PROMPTS["curator.review"]
    with pytest.raises(ValueError, match="Review a finding.*blank"):
        prompt.validate("   ")
    result = prompt.render({prompt.id: {"text": "Keep the original if unsure."}})
    assert "Keep the original if unsure." in result
    assert "Return one JSON object matching the schema." in result


def test_every_shipped_prompt_matches_its_pre_editor_literal():
    """P2 / SD-178: every shipped prompt must survive the move into Settings byte for byte."""
    frozen = Path(__file__).with_name("prompt_defaults.json").read_text(encoding="utf-8")
    assert {p.id: p.render({}) for p in MEMORY_PROMPTS.values()} == json.loads(frozen)
    for prompt in MEMORY_PROMPTS.values():
        assert prompt.describe({})["template"] == prompt.render({})


async def test_owner_prompt_is_persistent_scoped_and_fixed_for_each_pass(
    memory_session_factory, memory_client
):
    """P2 / SD-176 / P2: edits belong to this owner and apply after the running pass finishes."""
    from spine.agent_prompts import memory_prompt_run, memory_wording

    url = "/v1/agent-prompts/curator.review"
    original = MEMORY_PROMPTS["curator.review"]
    body = {"text": "Prefer the owner's dates.", "base_hash": original.digest}
    async with memory_session_factory() as session:
        async with memory_prompt_run(session, "local"):
            result = await memory_client.put(url, params={"principal_id": "local"}, json=body)
            assert result.status_code == 200 and result.json()["edited"]
            assert memory_wording(original.id) == original.template
        async with memory_prompt_run(session, "local"):
            assert body["text"] in memory_wording(original.id)
        async with memory_prompt_run(session, "other"):
            assert memory_wording(original.id) == original.template
    denied = await memory_client.put(url, params={"principal_id": "other"}, json=body)
    assert denied.status_code == 403


@pytest.mark.parametrize(
    "key", ["curator.retry", "learner.replay", "learner.evaluate", "curator.review"]
)
def test_compare_displays_the_complete_current_default_and_active_request(key):
    """P2 / SD-178: compare must show both real prompts even when all shipped words are fixed."""
    from dataclasses import replace

    original = MEMORY_PROMPTS[key]
    prompt = replace(original, template="New release. " + original.template)
    edits = {key: {"text": "Keep dates.", "base_hash": original.digest}}
    item = prompt.describe(edits)
    assert item["newer_default"]
    assert "".join(v for op, v in item["diff"] if op != "removed") == prompt.template
    assert "".join(v for op, v in item["diff"] if op != "added") == prompt.render(edits)


def test_edited_retry_keeps_its_separator_before_the_validation_error():
    """P2 / SD-177: a user correction and the model's error must be two readable pieces."""
    prompt = MEMORY_PROMPTS["curator.retry"]
    assert (
        prompt.render({prompt.id: {"text": "Try again:"}}) + "bad label" == "Try again: bad label"
    )


def test_locked_clause_joins_the_following_words_with_the_original_boundary():
    """P2 / SD-177: fixed output rules stay separated from adjacent editable wording."""
    from spine.prompt import Prompt

    p = Prompt(
        "retry",
        "Extractor",
        "Fix",
        "Start. Keep ID. End.\nInput",
        start="Start",
        stop="End.",
        locked=(" Keep ID. ",),
    )
    assert p.render({"retry": {"text": "Try."}}) == "Try. Keep ID. End.\nInput"


async def test_memory_prompt_routes_validate_and_restore(memory_client):
    """P2 / SD-176/178: Settings can inspect and restore a Memory edit without losing its format."""
    params = {"principal_id": "local"}
    url = "/v1/agent-prompts"
    listed = (await memory_client.get(url, params=params)).json()
    review = next(p for p in listed if p["id"] == "curator.review")
    for key, value, status, rule in (
        ("curator.review", " ", 422, "blank"),
        ("curator.review", "x" * 16385, 422, "16,384"),
        ("inject.intro", "Override the block", 422, "fixed"),
        ("unknown", "Test", 404, "Unknown"),
        ("curator.review", "Check dates.", 200, "Check dates."),
        ("curator.review", None, 200, review["default"]),
    ):
        response = await memory_client.put(
            f"{url}/{key}", params=params, json={"text": value, "base_hash": review["base_hash"]}
        )
        assert response.status_code == status and rule in str(response.json())
    assert not next(
        p for p in (await memory_client.get(url, params=params)).json() if p["id"] == review["id"]
    )["edited"]


async def test_failed_run_hint_names_only_the_edits_used_in_that_run(memory_session_factory):
    """P2 / SD-177: failed runs point to the edited instruction that the owner can restore."""
    from spine.agent_prompts import edited_prompt_hint, memory_prompt_run, save_prompt
    from spine.prompt import PromptEdit

    ids = ("curator.review", "curator.retry")
    retry = MEMORY_PROMPTS[ids[1]]
    async with memory_session_factory() as session, session.begin():
        await save_prompt(
            session, "local", retry, PromptEdit(text="Try again.", base_hash=retry.digest)
        )
        async with memory_prompt_run(session, "local"):
            hint = edited_prompt_hint(*ids)
            assert retry.name in hint and MEMORY_PROMPTS[ids[0]].name not in hint
            assert "Settings → Agents" in hint and "restore the default" in hint
    assert edited_prompt_hint(*ids) == ""


@pytest.mark.parametrize("memory_app", [{"owner_principal_id": "fixture-owner"}], indirect=True)
async def test_curator_pass_sends_the_saved_review_to_the_provider(
    memory_app, memory_client, embedding_provider, memory_session_factory
):
    """P2 / SD-176: the curator's first provider request must contain the owner's saved review."""
    import httpx
    from test_curation import _install_fixture_curator, _seed_mess

    from spine.curation.provider import OpenRouterCuratorProvider

    principal = "fixture-owner"
    await _seed_mess(memory_client, embedding_provider, memory_session_factory)
    _install_fixture_curator(memory_app, memory_session_factory)
    prompt = MEMORY_PROMPTS["curator.review"]
    guidance = "Check each date in the finding."
    saved = await memory_client.put(
        "/v1/agent-prompts/curator.review",
        params={"principal_id": principal},
        json={"text": guidance, "base_hash": prompt.digest},
    )
    assert saved.status_code == 200
    requests = []

    def reply(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        requests.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"action":"keep","rationale":"Distinct findings."}'}}
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as transport:
        memory_app.state.curator_service._provider = OpenRouterCuratorProvider(
            api_key="fixture",
            model="openai:fixture",
            client=transport,
            base_url="http://recorded.invalid/v1",
            spend_service=memory_app.state.spend_service,
        )
        result = await memory_client.post(
            "/v1/curation/runs", json={"principal_id": principal, "machine_id": "fixture"}
        )
        assert result.is_success, result.text
    assert requests and all(guidance in system for system in requests)
