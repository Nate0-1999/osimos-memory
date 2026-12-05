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
    import hashlib

    baseline = json.loads(Path(__file__).with_name("prompt_default_hashes.json").read_text())
    assert {
        p.id: hashlib.sha256(p.render({}).encode()).hexdigest() for p in MEMORY_PROMPTS.values()
    } == baseline
    for prompt in MEMORY_PROMPTS.values():
        assert prompt.describe({})["template"] == prompt.render({})


async def test_owner_prompt_is_persistent_scoped_and_fixed_for_each_pass(
    memory_session_factory, memory_client
):
    """SD-176 / P2: edits belong to this owner and apply after the running pass finishes."""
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
