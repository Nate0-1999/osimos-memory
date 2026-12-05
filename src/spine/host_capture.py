"""Deliver host transcript boundaries after returning control to the host."""

import fcntl
import hashlib
import http.client
import json
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing, suppress
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

from spine.host_hook import Hook
from spine.host_transcript import read_rows, row_messages, turn_answer
from spine.ids import mint_ulid


def wake(hook, identity="", fd=None):
    # Pin the destination across a profile switch. Credentials stay in the child environment.
    env = dict(
        os.environ,
        SPINE_URL=hook.url,
        SPINE_TOKEN=hook.token,
        PRINCIPAL_ID=hook.principal,
        MACHINE_ID=hook.machine,
    )
    subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-m",
            "spine.host_capture",
            hook.host,
            hook.session,
            identity,
            str(fd if fd is not None else -1),
        ],
        pass_fds=() if fd is None else (fd,),
        env=env,
        cwd=hook.directory,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def enqueue(hook, event, turn):
    stream = None
    try:
        path = event.get("transcript_path")
        if path and Path(path).is_absolute():
            try:
                stream = open(path, "rb")
            except OSError:
                pass
        source, end = "", 0
        if stream:
            found = os.fstat(stream.fileno())
            if not stat.S_ISREG(found.st_mode):
                return
            source, end = f"{found.st_dev}-{found.st_ino}", found.st_size
        name = event["hook_event_name"]
        answer = event.get("last_assistant_message") if name == "Stop" else None
        key = json.dumps(
            [name, turn, source, end, answer, event.get("trigger"), event.get("reason")]
        )
        notice = mint_ulid()
        identity = hashlib.sha256(key.encode()).hexdigest() if name == "Stop" else notice
        payload = dict(
            name=name,
            path=path,
            source=source,
            end=end,
            cwd=str(Path(event["cwd"]).resolve()),
            answer=answer,
            sources=hook.get("receipt/" + turn, {}) if turn else {},
            prompt=hook.get("prompt/" + turn) if turn and name == "Stop" else None,
            turn=turn,
            timestamp=datetime.now(UTC).isoformat(),
        )
        with hook.db:
            row = hook.db.execute(
                "INSERT OR IGNORE INTO captures(identity,payload,notice) VALUES(?,?,?)",
                (identity, json.dumps(payload), notice),
            )
            if row.rowcount:
                hook.pending.parent.mkdir(mode=0o700, exist_ok=True)
                hook.pending.write_text(json.dumps([hook.host, hook.session]))
                if name in {"PreCompact", "SessionEnd"}:
                    hook.put("restored", None)
                if (turn and hook.get("active") == turn and name == "Stop") or name == "SessionEnd":
                    hook.put("active", None)
                    hook.put("restored", None)
                if name == "Stop" and turn:
                    hook.db.execute("DELETE FROM state WHERE key=?", ("prompt/" + turn,))
        wake(hook, identity, stream.fileno() if stream else None)
    finally:
        if stream:
            stream.close()


def stage(hook, job, event, fd):
    """Freeze new lines and the event's tail in one local transaction before networking."""
    db = hook.db
    cwd = Path(event["cwd"])
    project = hook.project(cwd)
    tail = hook.get("tail")
    with db:

        def record(mid, stamp, data):
            line = json.dumps(
                dict(thread_id=hook.thread, captured_at=stamp, **data), ensure_ascii=False
            )
            return db.execute(
                "INSERT OR IGNORE INTO journal(mid,line) VALUES (?,?)", (mid, line)
            ).rowcount

        def message(mid, stamp, role, content, location, turn):
            nonlocal tail
            entry = dict(
                message_id=mid,
                parentId=tail,
                role=role,
                content=content,
                location=location or str(cwd),
            )
            if record(
                mid,
                stamp,
                dict(
                    record_type="message",
                    message=entry,
                    tail_message_id=mid,
                    host=hook.host,
                    session_id=hook.session,
                    turn_id=turn,
                    injection_sources=(
                        event["sources"]
                        if turn and turn == event["turn"]
                        else hook.get("receipt/" + turn, {})
                        if turn
                        else {}
                    ),
                ),
            ):
                tail = mid

        if not db.execute("SELECT 1 FROM journal LIMIT 1").fetchone():
            record(
                "",
                event["timestamp"],
                dict(
                    record_type="thread_context",
                    current_location=str(cwd),
                    project_key=str(project),
                    host=hook.host,
                    session_id=hook.session,
                ),
            )
        for part in conversation(hook, event, fd):
            message(*part)
        hook.put("tail", tail)
        boundary = db.execute("SELECT seq FROM journal WHERE mid=?", (tail or "",)).fetchone()[0]
        if tail and event["name"] in {"PreCompact", "SessionEnd"}:
            reason = "compaction" if event["name"] == "PreCompact" else "close"
            record(
                f"cut/{reason}/{tail}",
                event["timestamp"],
                dict(
                    record_type="host_extraction_boundary",
                    tail_message_id=tail,
                    reason=reason,
                    after=hook.get("cut"),
                ),
            )
            hook.put("cut", tail)
        db.execute(
            "UPDATE captures SET boundary=?,payload=? WHERE id=?",
            (boundary, json.dumps(event), job),
        )


def conversation(hook, event, fd):
    """Prefer native journal records and fill missing Stop text from the event."""
    source, end, turn = event["source"], event["end"], event["turn"]
    cursor = hook.get("offset/" + source, 0)
    stop = event["name"] == "Stop" and turn
    event_answer = event["answer"]
    find_answer = stop and any(event["sources"].values()) and not event_answer

    def fallback(role, entry):
        if not (stop and entry and entry[1]):
            return
        stamp, content = entry
        key = f"text/{turn}/{role}"
        digest = hashlib.sha256(content.encode()).hexdigest()
        if hook.get(key) in (["file", digest], ["event", digest]) or hook.get(
            f"{key}/file/{digest}"
        ):
            return
        lines = content.split("\n")
        count, chain = hook.get(key + "/joined", [0, ""])
        if count and len(lines) >= count and joined_digest("", lines[:count]) == chain:
            lines = lines[count:]
        if not lines:
            return
        hook.put(key, ["event", digest])
        hook.put(key + "/pending", [hashlib.sha256(line.encode()).hexdigest() for line in lines])
        yield f"{turn}:{role}", stamp, role, "\n".join(lines), event["cwd"], turn

    if end > cursor or (find_answer and end):
        with os.fdopen(os.dup(fd), "rb") if fd is not None else open(event["path"], "rb") as stream:
            info = os.fstat(stream.fileno())
            if f"{info.st_dev}-{info.st_ino}" != source or info.st_size < end:
                raise OSError("transcript changed before capture")
            if find_answer:
                event["answer"] = turn_answer(hook.host, stream, end, turn)
            stream.seek(cursor)
            active = hook.get("rollout-turn/" + source)
            for offset, row in read_rows(stream, end):
                if row.get("type") == "turn_context" and isinstance(row.get("payload"), dict):
                    active = row["payload"].get("turn_id")
                row_turn = active if hook.host == "codex" else row.get("promptId")
                try:
                    parts = list(row_messages(hook.host, row, f"{source}-{offset}"))
                except Exception as exc:
                    hook.put(f"transcript-error/{source}/{offset}", f"{type(exc).__name__}: {exc}")
                    continue
                supplied = set()
                # Compare the host event to the whole text of a multipart message.
                for role in {part[2] for part in parts}:
                    if not isinstance(row_turn, str) or not row_turn or role == "tool":
                        continue
                    content = "\n".join(part[3] for part in parts if part[2] == role)
                    key = f"text/{row_turn}/{role}"
                    digest = hashlib.sha256(content.encode()).hexdigest()
                    lines = content.split("\n")
                    pending = hook.get(key + "/pending", [])
                    hashes = [hashlib.sha256(line.encode()).hexdigest() for line in lines]
                    if pending[: len(lines)] == hashes:
                        supplied.add(role)
                        hook.put(key + "/pending", pending[len(lines) :])
                        hook.put(key, ["file", digest])
                    elif hook.get(key) == ["event", digest]:
                        # Receipts from installations before line-level reconciliation.
                        supplied.add(role)
                        hook.put(key, ["file", digest])
                    hook.put(f"{key}/file/{digest}", True)
                    count, chain = hook.get(key + "/joined", [0, ""])
                    hook.put(key + "/joined", [count + len(lines), joined_digest(chain, lines)])
                if parts and row_turn == turn and parts[0][2] != "user":
                    yield from fallback("user", event["prompt"])
                yield from ((*part, row_turn) for part in parts if part[2] not in supplied)
            hook.put("rollout-turn/" + source, active)
            hook.put("offset/" + source, stream.tell())
    yield from fallback("user", event["prompt"])
    yield from fallback("assistant", [event["timestamp"], event_answer])


def joined_digest(previous, lines):
    """Compare newline-joined text across capture boundaries without storing a second transcript."""
    digest = bytes.fromhex(previous)
    for line in lines:
        digest = hashlib.sha256(digest + line.encode()).digest()
    return digest.hex()


def upload(hook):
    while True:
        rows = hook.db.execute(
            "SELECT seq,line FROM journal WHERE line IS NOT NULL ORDER BY seq LIMIT 100"
        ).fetchall()
        if not rows:
            return
        records = [
            dict(
                sequence=seq,
                thread_id=hook.thread,
                journal_line=line,
                sha256=hashlib.sha256(line.encode()).hexdigest(),
            )
            for seq, line in rows
        ]
        hook.request(
            "/v1/transcripts", dict(principal_id=hook.principal, records=records), timeout=10
        )
        with hook.db:
            hook.db.execute("UPDATE journal SET line=NULL WHERE seq<=?", (rows[-1][0],))


def deliver(hook, row):
    job, raw, boundary, notice, answered, notified = row
    event = json.loads(raw)
    name = event["name"]
    if not answered and name == "Stop" and event["answer"]:
        for batch, members in event["sources"].items():
            if not members:
                continue
            hook.request(
                "/v1/inject/answer",
                dict(injection_id=batch, memory_ids=members, assistant_text=event["answer"]),
                timeout=10,
            )
        with hook.db:
            hook.db.execute("UPDATE captures SET answered=1 WHERE id=?", (job,))
    if not notified and name == "PreCompact":
        hook.request(
            "/v1/compactions?" + urlencode({"principal_id": hook.principal}),
            dict(event_uid=notice, thread_id=hook.thread),
            timeout=10,
        )
        with hook.db:
            hook.db.execute("UPDATE captures SET notified=1 WHERE id=?", (job,))
    if name in {"PreCompact", "SessionEnd"}:
        tail = hook.db.execute("SELECT mid FROM journal WHERE seq=?", (boundary,)).fetchone()[0]
        if tail:
            hook.request(
                "/v1/conversation-extractions",
                dict(
                    principal_id=hook.principal,
                    host=hook.host,
                    thread=hook.session,
                    reason="close" if name == "SessionEnd" else "compaction",
                    tail=tail,
                    machine_id=hook.machine,
                ),
                timeout=1800,
            )
    with hook.db:
        hook.db.execute("UPDATE captures SET payload=NULL WHERE id=?", (job,))


def drain(hook, identity, fd):
    with (hook.directory / "capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hook.db.execute(
            "CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY,mid TEXT UNIQUE,line TEXT)"
        )
        for job, key, raw in hook.db.execute(
            "SELECT id,identity,payload FROM captures "
            "WHERE boundary IS NULL AND payload IS NOT NULL ORDER BY id"
        ).fetchall():
            try:
                event = json.loads(raw)
                try:
                    stage(hook, job, event, fd if key == identity and fd >= 0 else None)
                except OSError as exc:
                    # Keep the host's event text when its original file is gone.
                    with hook.db:
                        hook.put(f"capture-error/{job}", str(exc))
                    stage(hook, job, dict(event, source="", end=0), None)
            except Exception as exc:
                with hook.db:
                    hook.put(f"capture-error/{job}", f"{type(exc).__name__}: {exc}")
                    hook.db.execute("UPDATE captures SET payload=NULL WHERE id=?", (job,))
    with (hook.directory / "send.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        upload(hook)
        pending = hook.db.execute("""
            SELECT id,payload,boundary,notice,answered,notified FROM captures
            WHERE payload IS NOT NULL AND boundary IS NOT NULL ORDER BY id
        """).fetchall()
        for row in pending:
            try:
                deliver(hook, row)
            except (OSError, http.client.HTTPException):
                continue
            except Exception as exc:
                with hook.db:
                    hook.put(f"capture-error/{row[0]}", f"{type(exc).__name__}: {exc}")
        with hook.db:
            hook.db.execute("BEGIN IMMEDIATE")
            if not hook.db.execute(
                "SELECT 1 FROM captures WHERE payload IS NOT NULL LIMIT 1"
            ).fetchone():
                hook.pending.unlink(missing_ok=True)


def send_pending(hook, identity="", fd=-1):
    with suppress(OSError, ValueError, sqlite3.Error, http.client.HTTPException):
        drain(hook, identity, fd)
    for marker in hook.pending.parent.glob("*"):
        if marker != hook.pending:
            with suppress(OSError, ValueError, sqlite3.Error, http.client.HTTPException):
                other = Hook(*json.loads(marker.read_text()))
                with closing(other.db):
                    drain(other, "", -1)


if __name__ == "__main__":
    os.umask(0o077)
    with suppress(OSError, ValueError, sqlite3.Error):
        instance = Hook(sys.argv[1], sys.argv[2])
        with closing(instance.db):
            send_pending(instance, sys.argv[3], int(sys.argv[4]))
