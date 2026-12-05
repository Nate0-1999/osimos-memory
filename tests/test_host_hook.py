"""Host callbacks must preserve the user's turn across retries and Memory failures."""

import json
import os
import subprocess
import sys


def test_prompt_hook_returns_silently_when_memory_is_down(tmp_path):
    """Invariant 14 and M8MS3 require a dead Memory service to leave the prompt usable."""
    event = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s",
        "turn_id": "t",
        "cwd": str(tmp_path),
        "prompt": "remember",
        "transcript_path": None,
    }
    result = subprocess.run(
        [sys.executable, "-m", "spine.host_hook", "codex"],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "OSIMOS_HOME": str(tmp_path / "data"),
            "SPINE_URL": "http://127.0.0.1:1",
            "SPINE_TOKEN": "scratch",
        },
        timeout=5,
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")


def test_resumed_block_and_late_stop_use_the_delivered_batch(tmp_path, monkeypatch):
    """SPEC C.4 and M8MS3 bind delayed answers to delivered memories across restore and rescore."""
    from spine.host_capture import drain
    from spine.host_hook import Hook, dispatch

    monkeypatch.setenv("OSIMOS_HOME", str(tmp_path / "osimos"))
    monkeypatch.setenv("SPINE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SPINE_TOKEN", "scratch")
    monkeypatch.setattr("spine.host_capture.wake", lambda *_: None)
    requests = []

    def request(self, path, body=None, timeout=3):
        requests.append((path, body))
        card = {"memory_id": "member", "label": "River", "kind": "fact", "body": "river"}
        prepared = {"final_block": "river", "injected": [card], "injection_id": "fresh"}
        if path.startswith("/v1/inject/threads/"):
            return {
                "prepared": {**prepared, "final_block": "river (earlier timestamp)"},
                "pending": False,
                "event_sources": {"member": "original"},
            }
        if path.endswith("prepare"):
            if body["prompt"] == "second":
                return {
                    **prepared,
                    "final_block": "lake",
                    "injection_id": "later",
                    "injected": [{**card, "body": "lake"}],
                }
            return prepared

    monkeypatch.setattr(Hook, "request", request)

    def event(name, **extra):
        return dispatch(
            "codex", dict(hook_event_name=name, cwd=str(tmp_path), session_id="s", **extra), 3
        )

    assert event("SessionStart", source="startup") is None and not requests
    assert (
        event("SessionStart", source="resume")["hookSpecificOutput"]["additionalContext"]
        == "river (earlier timestamp)"
    )
    assert event("UserPromptSubmit", turn_id="1", prompt="first") is None
    assert (
        event("UserPromptSubmit", turn_id="2", prompt="second")["hookSpecificOutput"][
            "additionalContext"
        ]
        == "lake"
    )
    assert event("UserPromptSubmit", turn_id="2", prompt="second") is None
    for _ in range(2):
        event("Stop", turn_id="1", last_assistant_message="river")
    hook = Hook("codex", "s")
    try:
        drain(hook, "", -1)
    finally:
        hook.db.close()
    assert [b["injection_id"] for path, b in requests if path.endswith("/answer")] == ["original"]
    prepares = [b for path, b in requests if path.endswith("/prepare")]
    assert [(b["external_session_id"], b["host_turn_id"], b["thread_id"]) for b in prepares] == [
        ("s", "1", hook.thread),
        ("s", "2", hook.thread),
    ]
    messages = [
        json.loads(r["journal_line"])
        for path, b in requests
        if path.endswith("/transcripts")
        for r in b["records"]
        if "message" in json.loads(r["journal_line"])
    ]
    assert any(
        r["turn_id"] == "1"
        and r["message"]["role"] == "assistant"
        and r["injection_sources"] == {"original": ["member"]}
        for r in messages
    )


def test_offline_compaction_replays_the_exact_transcript_and_one_notice(tmp_path, monkeypatch):
    """ADR-016 and M8MS3 preserve the cut and tool evidence after a lost upload response."""
    from spine.host_capture import drain
    from spine.host_hook import Hook, dispatch

    monkeypatch.setenv("OSIMOS_HOME", str(tmp_path / "osimos"))
    monkeypatch.setenv("SPINE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SPINE_TOKEN", "scratch")
    monkeypatch.setattr("spine.host_capture.wake", lambda *_: None)
    transcript = tmp_path / "transcript"

    def append(mid, parts):
        with transcript.open("a") as f:
            print(
                json.dumps(
                    dict(
                        type="user",
                        uuid=mid,
                        timestamp="2026-12-01T00:00:00Z",
                        message=dict(role="user", content=parts),
                    )
                ),
                file=f,
            )

    append("a", [{"type": "tool_result", "content": [{"type": "text", "text": "result A"}]}])
    event = dict(
        hook_event_name="PreCompact",
        trigger="auto",
        cwd=str(tmp_path),
        transcript_path=str(transcript),
        session_id="s",
        prompt_id="first",
    )
    dispatch("claude-code", event, 3)
    append("b", "after cut")
    hook = Hook("claude-code", "s")
    requests = []

    def request(path, body, timeout):
        requests.append((path, body))
        if len(requests) == 1:
            raise ConnectionResetError()

    hook.request = request
    import pytest

    try:
        with pytest.raises(ConnectionResetError):
            drain(hook, "", -1)
        dispatch("claude-code", {**event, "hook_event_name": "SessionEnd", "reason": "other"}, 3)
        drain(hook, "", -1)
        drain(hook, "", -1)
    finally:
        hook.db.close()
    uploads = [b["records"] for path, b in requests if path == "/v1/transcripts"]
    assert uploads[0] == uploads[1][: len(uploads[0])]
    rows = [json.loads(r["journal_line"]) for r in uploads[1]]
    assert [r["message"]["content"] for r in rows if "message" in r] == ["result A", "after cut"]
    assert [(b["reason"], b["tail"]) for path, b in requests if path.endswith("extractions")] == [
        ("compaction", "a:0"),
        ("close", "b:0"),
    ]
    assert sum(path.startswith("/v1/compactions?") for path, _ in requests) == 1


def test_partial_environment_never_borrows_the_selected_profiles_token(tmp_path, monkeypatch):
    """Invariant 14 and M8MS3 keep an address override from disclosing a profile bearer."""
    import pytest

    from spine.host_hook import connection_settings

    profile = tmp_path / "palaces" / "work"
    profile.mkdir(parents=True)
    (tmp_path / "palace-selection").write_text("work")
    path = profile / "env"
    path.write_text('SPINE_URL="http://localhost:1234"\nSPINE_TOKEN="work-token"\n')
    path.chmod(0o600)
    for name in ["SPINE_URL", "SPINE_TOKEN"]:
        monkeypatch.delenv(name, raising=False)
    assert connection_settings(tmp_path)[:2] == ("http://localhost:1234", "work-token")
    monkeypatch.setenv("SPINE_URL", "http://elsewhere")
    with pytest.raises((ValueError, KeyError)):
        connection_settings(tmp_path)


def test_null_transcript_keeps_the_known_exchange(tmp_path, monkeypatch):
    """ADR-016 keeps the actual prompt and answer when Codex provides a null transcript path."""
    from spine.host_capture import drain
    from spine.host_hook import Hook, dispatch

    monkeypatch.setenv("OSIMOS_HOME", str(tmp_path))
    monkeypatch.setenv("SPINE_URL", "http://localhost:1")
    monkeypatch.setenv("SPINE_TOKEN", "scratch")
    monkeypatch.setattr("spine.host_capture.wake", lambda *_: None)
    rows = []

    def request(self, path, body=None, timeout=3):
        if path.endswith("prepare"):
            raise ConnectionRefusedError()
        if path.endswith("transcripts"):
            rows.extend(json.loads(record["journal_line"]) for record in body["records"])

    monkeypatch.setattr(Hook, "request", request)
    event = dict(session_id="s", turn_id="t", cwd=str(tmp_path), transcript_path=None)
    import pytest

    with pytest.raises(ConnectionRefusedError):
        dispatch("codex", {**event, "hook_event_name": "UserPromptSubmit", "prompt": "river?"}, 3)
    dispatch("codex", {**event, "hook_event_name": "Stop", "last_assistant_message": "blue"}, 3)
    hook = Hook("codex", "s")
    try:
        drain(hook, "", -1)
    finally:
        hook.db.close()
    assert [r["message"]["content"] for r in rows if "message" in r] == ["river?", "blue"]


def test_new_session_retries_a_closed_sessions_offline_delivery(tmp_path, monkeypatch):
    """ADR-016 keeps a closed session deliverable when the next prompt starts another thread."""
    from spine.host_capture import send_pending
    from spine.host_hook import dispatch

    monkeypatch.setenv("OSIMOS_HOME", str(tmp_path))
    monkeypatch.setenv("SPINE_URL", "http://localhost:1")
    monkeypatch.setenv("SPINE_TOKEN", "scratch")
    calls = []
    monkeypatch.setattr("spine.host_capture.wake", lambda *_: None)
    event = dict(cwd=str(tmp_path), transcript_path=None, session_id="ended")
    dispatch("codex", {**event, "hook_event_name": "SessionEnd", "reason": "other"}, 3)
    monkeypatch.setattr("spine.host_capture.wake", send_pending)
    monkeypatch.setattr("spine.host_capture.drain", lambda hook, *args: calls.append(hook.session))
    dispatch(
        "codex",
        {**event, "session_id": "new", "hook_event_name": "SessionStart", "source": "startup"},
        3,
    )
    assert calls == ["new", "ended"]
