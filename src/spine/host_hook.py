"""Memory's JSON-stdin command for Codex and Claude Code."""

import fcntl
import hashlib
import http.client
import json
import math
import os
import re
import shlex
import signal
import socket
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from spine.ids import conversation_id

CAPTURE_EVENTS = {"Stop", "PreCompact", "SessionEnd"}


def connection_settings(root):
    env = os.environ
    if "SPINE_URL" in env or "SPINE_TOKEN" in env:
        values = env
    else:
        selected = root / "palace-selection"
        name = selected.read_text().strip() if selected.exists() else "main"
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,29}", name):
            raise ValueError("invalid profile")
        profile = root if name == "main" else root / "palaces" / name
        path = profile / "env"
        if path.stat().st_mode & 0o077:
            raise ValueError("profile must be private")
        values = {}
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                key, encoded = line.split("=", 1)
                values[key] = json.loads(encoded)
    url, token = values["SPINE_URL"], values["SPINE_TOKEN"]
    principal = values.get("PRINCIPAL_ID", "local")
    machine = values.get("MACHINE_ID") or socket.gethostname()
    if not all(isinstance(v, str) and v.strip() for v in (url, token, principal, machine)):
        raise ValueError("invalid Memory settings")
    parsed = urlsplit(url)
    if (
        not token
        or parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
    ):
        raise ValueError("invalid Memory connection")
    return url.rstrip("/"), token, principal, machine


class Hook:
    def __init__(self, host, session):
        root = Path(os.environ.get("OSIMOS_HOME") or Path.home() / ".osimos")
        self.url, self.token, self.principal, self.machine = connection_settings(root)
        self.host, self.session = host, session
        self.thread = str(conversation_id(self.principal, host, session))
        destination = hashlib.sha256(
            json.dumps([self.url, self.principal, self.machine]).encode()
        ).hexdigest()
        self.directory = root / "hooks" / destination / self.thread
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.pending = self.directory.parent / "pending" / self.thread
        self.db = sqlite3.connect(self.directory / "state.sqlite3", timeout=1)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.db.execute("""CREATE TABLE IF NOT EXISTS captures(
            id INTEGER PRIMARY KEY, identity TEXT UNIQUE, payload TEXT, boundary INTEGER,
            notice TEXT, answered INTEGER DEFAULT 0, notified INTEGER DEFAULT 0)""")

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (key, json.dumps(value)))

    def request(self, path, body=None, timeout=3):
        url = urlsplit(self.url)
        transport = (
            http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        )
        with closing(transport(url.hostname, url.port, timeout=timeout)) as conn:
            data = None if body is None else json.dumps(body).encode()
            conn.request(
                "GET" if data is None else "POST",
                url.path.rstrip("/") + path,
                data,
                {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raise OSError(f"Memory returned {response.status}")
            return json.loads(response.read() or b"null")

    def project(self, cwd):
        project = self.get("project")
        if project is None:
            root = next((p for p in (cwd, *cwd.parents) if (p / ".git").exists()), cwd)
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO state VALUES ('project',?)", (json.dumps(str(root)),)
                )
            project = self.get("project")
        return Path(project)

    def inject(self, event, turn, timeout):
        cwd = Path(event["cwd"]).resolve()
        project = self.project(cwd)
        name = event["hook_event_name"]
        preceding = self.get("restored")
        if name == "UserPromptSubmit":
            if not turn or self.get("receipt/" + turn) is not None:
                return
            with self.db:
                self.put("active", turn)
                if preceding:
                    # A failed rescore still leaves the restored text in this turn.
                    self.put("receipt/" + turn, preceding["sources"])
                    self.put("restored", None)
                self.put("prompt/" + turn, [datetime.now(UTC).isoformat(), event["prompt"]])
            prepared = self.request(
                "/v1/inject/prepare",
                dict(
                    thread_id=self.thread,
                    agent_id=self.host,
                    external_session_id=self.session,
                    host_turn_id=turn,
                    principal_id=self.principal,
                    machine_id=self.machine,
                    project_key=str(project),
                    current_location=str(cwd),
                    location_path=str(cwd.relative_to(project))
                    if cwd.is_relative_to(project)
                    else None,
                    mode="autonomous",
                    current_memory_ids=self.get("current", []),
                    prompt=event["prompt"],
                    model_context_tokens=int(os.environ.get("MODEL_CONTEXT_TOKENS", "32768")),
                ),
                timeout,
            )
            members = [card["memory_id"] for card in prepared["injected"]]
            sources = {prepared["injection_id"]: members} if members else {}
        else:
            source = event.get("source")
            if source not in {"resume", "compact"}:
                return
            restore = self.request(
                "/v1/inject/threads/"
                + self.thread
                + "?"
                + urlencode({"principal_id": self.principal}),
                timeout=timeout,
            )
            if not restore or restore["pending"]:
                return
            prepared = restore["prepared"]
            members = [card["memory_id"] for card in prepared["injected"]]
            sources = {}
            for mid in members:
                sources.setdefault(restore["event_sources"][mid], []).append(mid)
        block = prepared["final_block"] if members else ""
        # Passive updates can change the rendered timestamp without changing any memory text.
        cards = [
            [card[k] for k in ("memory_id", "kind", "label", "body")]
            for card in prepared["injected"]
        ]
        digest = hashlib.sha256(json.dumps(cards).encode()).hexdigest()
        repeated = name == "UserPromptSubmit" and preceding and preceding["digest"] == digest
        with self.db:
            self.put("current", members)
            if name == "UserPromptSubmit":
                if not repeated:
                    if preceding:
                        for batch, ids in preceding["sources"].items():
                            remaining = [mid for mid in ids if mid not in members]
                            if remaining:
                                sources.setdefault(batch, []).extend(remaining)
                    self.put("receipt/" + turn, sources)
            else:
                active = self.get("active")
                if active and event.get("source") == "compact":
                    self.put("receipt/" + active, sources)
                    self.put("restored", None)
                else:
                    self.put("restored", {"digest": digest, "sources": sources})
        if block and not repeated:
            return {"hookSpecificOutput": {"hookEventName": name, "additionalContext": block}}


def turn_id(host, event):
    return event.get("turn_id" if host == "codex" else "prompt_id")


def dispatch(host, event, timeout):
    from spine.host_capture import enqueue, wake

    name = event["hook_event_name"]
    if host not in {"codex", "claude-code"} or name not in CAPTURE_EVENTS | {
        "SessionStart",
        "UserPromptSubmit",
    }:
        return
    session = event["session_id"]
    if not isinstance(session, str) or not session or not Path(event["cwd"]).is_absolute():
        return
    hook = Hook(host, session)
    with closing(hook.db):
        turn = turn_id(host, event)
        if name in CAPTURE_EVENTS:
            enqueue(hook, event, turn or (hook.get("active") if name == "Stop" else None))
            return
        if next(hook.pending.parent.glob("*"), None) is not None:
            wake(hook)
        with (hook.directory / "prompt.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return hook.inject(event, turn, timeout)


def main():
    os.umask(0o077)
    try:
        if sys.argv[1:2] == ["--print-config"]:
            if sys.argv[2:] not in (["codex"], ["claude-code"]):
                print(
                    "usage: osimos-memory-hook --print-config {codex,claude-code}", file=sys.stderr
                )
                sys.exit(2)
            executable = [os.path.abspath(sys.argv[0])]
            if __name__ == "__main__":
                executable = [sys.executable, "-m", "spine.host_hook"]
            command = shlex.join([*executable, sys.argv[2]])
            handler = [{"hooks": [{"type": "command", "command": command, "timeout": 5}]}]
            names = ["SessionStart", "UserPromptSubmit", "Stop", "PreCompact", "SessionEnd"]
            print(json.dumps({"hooks": dict.fromkeys(names, handler)}, indent=2))
            return
        timeout = float(os.environ.get("OSIMOS_HOOK_TIMEOUT_SECONDS", "3"))
        if not math.isfinite(timeout) or timeout <= 0:
            return
        timeout = min(timeout, 4)

        def expired(*_):
            raise TimeoutError("hook deadline")

        signal.signal(signal.SIGALRM, expired)
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            result = dispatch(sys.argv[1], json.load(sys.stdin), timeout)
        finally:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            signal.setitimer(signal.ITIMER_REAL, 0)
        if result:
            print(json.dumps(result), flush=True)
    except Exception:
        # Hook failures must never interrupt a host prompt.
        return


if __name__ == "__main__":
    main()
