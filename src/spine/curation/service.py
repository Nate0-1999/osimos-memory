"""M3CU orchestration: trigger -> report -> verdict -> deterministic queue tool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import func, insert, select, text
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from spine.agent_prompts import memory_prompt_run
from spine.curation.contracts import (
    CuratorActivity,
    CuratorRunReceipt,
    CuratorVerdictDraft,
    HealthFinding,
    PalaceHealthReport,
)
from spine.curation.diagnostics import HealthReportBuilder
from spine.curation.progress import read_progress, record_progress
from spine.curation.provider import CuratorProviderError, CuratorVerdictProvider
from spine.db.models import (
    ApprovalQueueItem,
    CuratorAction,
    CuratorFinding,
    CuratorRun,
    CuratorTriggerState,
    CuratorVerdict,
    SpendEvent,
)
from spine.ids import mint_ulid
from spine.queue.service import QueueService

Trigger = Literal["writes", "manual", "injection_pressure", "cron", "compaction"]
PAIR_LIMIT = 25
VERDICT_VERSION = "curator-verdict-v2"


@dataclass(frozen=True, slots=True)
class _JudgedFinding:
    finding_uid: str
    verdict_uid: str
    finding: HealthFinding
    draft: CuratorVerdictDraft
    suppressed: bool


class CuratorService:
    """Own one bounded, palace-anchored curator pass at a time per principal."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        report_builder: HealthReportBuilder,
        verdict_provider: CuratorVerdictProvider,
        queue_service: QueueService,
        *,
        trigger_every: int = 25,
        pressure_trigger_every: int = 3,
    ) -> None:
        if trigger_every <= 0 or pressure_trigger_every <= 0:
            raise ValueError("curator trigger thresholds must be positive")
        self._session_factory = session_factory
        self._report_builder = report_builder
        self._provider = verdict_provider
        self._queue_service = queue_service
        self._trigger_every = trigger_every
        self._pressure_trigger_every = pressure_trigger_every

    async def run_due(self) -> list[CuratorRunReceipt]:
        """Run principals whose write or removal-pressure cursor, or a compaction, is due."""

        state = CuratorTriggerState.__table__
        async with self._session_factory() as session:
            due_rows = (
                (
                    await session.execute(
                        select(
                            state.c.principal_id,
                            (
                                state.c.admitted_writes - state.c.last_run_writes
                                >= self._trigger_every
                            ).label("writes_due"),
                            (
                                state.c.pressure_events - state.c.last_run_pressure
                                >= self._pressure_trigger_every
                            ).label("pressure_due"),
                        )
                        .where(
                            (
                                state.c.admitted_writes - state.c.last_run_writes
                                >= self._trigger_every
                            )
                            | (
                                state.c.pressure_events - state.c.last_run_pressure
                                >= self._pressure_trigger_every
                            )
                        )
                        .order_by(state.c.principal_id.asc())
                    )
                )
                .mappings()
                .all()
            )
            # v2.133: a compaction's facts approved since the last pass began are merged with
            # what the Palace holds.
            compacted = (
                (
                    await session.execute(
                        text(
                            """
                        SELECT DISTINCT q.principal_id
                        FROM approval_queue_item q
                        JOIN memory_revision r
                          ON r.memory_id = q.candidate_memory_id AND r.editor = 'compaction'
                        WHERE q.state = 'approved'
                          AND q.decided_at > COALESCE(
                            (SELECT max(p.ts) FROM curator_progress p
                             WHERE p.principal_id = q.principal_id AND p.phase = 'run.started'),
                            '-infinity')
                        ORDER BY q.principal_id
                        """
                        )
                    )
                )
                .scalars()
                .all()
            )
        triggers: dict[str, Trigger] = {principal: "compaction" for principal in compacted} | {
            due["principal_id"]: "writes" if due["writes_due"] else "injection_pressure"
            for due in due_rows
        }
        receipts: list[CuratorRunReceipt] = []
        for principal_id, trigger in sorted(triggers.items()):
            receipt = await self.run(principal_id, machine_id="spine:curator", trigger=trigger)
            if receipt is not None:
                receipts.append(receipt)
        return receipts

    async def run(
        self,
        principal_id: str,
        *,
        machine_id: str,
        trigger: Trigger = "manual",
    ) -> CuratorRunReceipt | None:
        """Run one pass, refusing concurrent duplicate work with a database advisory lock."""

        async with self._session_factory() as lock_session:
            acquired = bool(
                await lock_session.scalar(
                    text(
                        "SELECT pg_try_advisory_lock("
                        "hashtextextended('curator:' || :principal_id, 0))"
                    ),
                    {"principal_id": principal_id},
                )
            )
            if not acquired:
                return None
            run_uid = mint_ulid()
            try:
                await record_progress(self._session_factory, principal_id, run_uid, "run.started")
                async with memory_prompt_run(lock_session, principal_id):
                    receipt = await self._run_locked(
                        principal_id,
                        run_uid=run_uid,
                        machine_id=machine_id,
                        trigger=trigger,
                    )
                await record_progress(
                    self._session_factory,
                    principal_id,
                    run_uid,
                    "run.completed" if receipt.status == "completed" else "run.failed",
                )
                return receipt
            except BaseException:
                await record_progress(self._session_factory, principal_id, run_uid, "run.failed")
                raise
            finally:
                await lock_session.scalar(
                    text(
                        "SELECT pg_advisory_unlock("
                        "hashtextextended('curator:' || :principal_id, 0))"
                    ),
                    {"principal_id": principal_id},
                )

    async def progress(self, principal_id: str, after: int = 0):
        return await read_progress(self._session_factory, principal_id, after)

    async def activity(self, principal_id: str) -> CuratorActivity:
        state = CuratorTriggerState.__table__
        run = CuratorRun.__table__
        queue = ApprovalQueueItem.__table__
        async with self._session_factory() as session:
            state_row = (
                (
                    await session.execute(
                        select(*state.c).where(state.c.principal_id == principal_id)
                    )
                )
                .mappings()
                .one_or_none()
            )
            run_row = (
                (
                    await session.execute(
                        select(*run.c)
                        .where(run.c.principal_id == principal_id)
                        .order_by(run.c.completed_at.desc(), run.c.run_uid.desc())
                        .limit(1)
                    )
                )
                .mappings()
                .one_or_none()
            )
            pending = await session.scalar(
                select(func.count())
                .select_from(queue)
                .where(
                    queue.c.principal_id == principal_id,
                    queue.c.birthplace == "curator",
                    queue.c.state == "pending",
                )
            )
            growth = (
                (
                    await session.execute(
                        text("""
                WITH points AS (
                    SELECT (report->>'as_of')::timestamptz AS at,
                           (report->>'active_units')::int AS active_units
                    FROM curator_run WHERE principal_id = :principal AND status = 'completed'
                    UNION ALL
                    SELECT now(), count(*)::int FROM memory_unit
                    WHERE principal_id = :principal AND status = 'active'
                )
                SELECT points.*, (
                    SELECT count(*) FROM memory_revision r
                    JOIN memory_unit u ON u.id = r.memory_id
                    WHERE u.principal_id = :principal AND r.ts <= points.at
                      AND r.reason ~ '^curation/[^/]+/(merge|supersede|retire)$'
                ) AS curator_removals
                FROM points ORDER BY at
            """),
                        {"principal": principal_id},
                    )
                )
                .mappings()
                .all()
            )
        admitted = 0 if state_row is None else int(state_row["admitted_writes"])
        cursor = 0 if state_row is None else int(state_row["last_run_writes"])
        pressure = 0 if state_row is None else int(state_row["pressure_events"])
        pressure_cursor = 0 if state_row is None else int(state_row["last_run_pressure"])
        outstanding = max(0, admitted - cursor)
        pressure_outstanding = max(0, pressure - pressure_cursor)
        return CuratorActivity(
            principal_id=principal_id,
            admitted_writes=admitted,
            last_run_writes=cursor,
            pressure_events=pressure,
            last_run_pressure=pressure_cursor,
            trigger_every=self._trigger_every,
            pressure_trigger_every=self._pressure_trigger_every,
            writes_until_run=max(0, self._trigger_every - outstanding),
            pressure_until_run=max(0, self._pressure_trigger_every - pressure_outstanding),
            latest_run=None if run_row is None else _receipt(run_row),
            pending_cards=int(pending or 0),
            growth=[dict(point) for point in growth],
        )

    async def _run_locked(
        self,
        principal_id: str,
        *,
        run_uid: str,
        machine_id: str,
        trigger: Trigger,
    ) -> CuratorRunReceipt:
        report = await self._report_builder.build(principal_id)
        admitted, pressure = await self._trigger_snapshot(principal_id)
        judged: list[_JudgedFinding] = []
        async with self._session_factory() as session:
            remembered = set(
                (
                    await session.scalars(
                        select(CuratorFinding.fingerprint)
                        .join(CuratorRun, CuratorRun.run_uid == CuratorFinding.run_uid)
                        .join(
                            CuratorVerdict, CuratorVerdict.finding_uid == CuratorFinding.finding_uid
                        )
                        .where(
                            CuratorRun.principal_id == principal_id,
                            CuratorFinding.fingerprint.in_(
                                [f.fingerprint for f in report.findings]
                            ),
                            # Earlier duplicate judgments could not choose contradict.
                            CuratorFinding.evidence["verdict_version"].astext == VERDICT_VERSION,
                            CuratorVerdict.action == "keep",
                        )
                    )
                ).all()
            )
        report.review_summary = {
            "pair_limit": PAIR_LIMIT,
            "reviewed_pairs": 0,
            "skipped_unchanged": 0,
            "skipped_limit": 0,
        }
        # Review the strongest pairs first; a fixed corpus has a fixed tie order.
        findings = sorted(
            report.findings,
            key=lambda f: (
                -float(f.evidence.get("cosine", 0)),
                f.kind != "contradiction",
                f.ordinal,
            ),
        )
        reviewed_pairs = 0
        error = None
        try:
            for finding in findings:
                if finding.fingerprint in remembered:
                    report.review_summary["skipped_unchanged"] += 1
                    continue
                if len(finding.memory_ids) == 2:
                    if reviewed_pairs >= PAIR_LIMIT:
                        report.review_summary["skipped_limit"] += 1
                        continue
                    reviewed_pairs += 1
                    report.review_summary["reviewed_pairs"] = reviewed_pairs
                async with self._session_factory() as session:
                    feedback = (
                        (
                            await session.execute(
                                select(CuratorAction.detail)
                                .join(
                                    CuratorFinding,
                                    CuratorFinding.finding_uid == CuratorAction.finding_uid,
                                )
                                .join(CuratorRun, CuratorRun.run_uid == CuratorFinding.run_uid)
                                .where(
                                    CuratorRun.principal_id == principal_id,
                                    CuratorFinding.kind == finding.kind,
                                    CuratorAction.detail.has_key("feedback"),
                                )
                                .order_by(CuratorAction.created_at, CuratorAction.action_uid)
                            )
                        )
                        .scalars()
                        .all()
                    )
                if feedback:
                    finding = finding.model_copy(
                        update={"evidence": {**finding.evidence, "owner_feedback": list(feedback)}}
                    )
                finding = finding.model_copy(
                    update={"evidence": {**finding.evidence, "verdict_version": VERDICT_VERSION}}
                )
                finding_uid = mint_ulid()
                verdict_uid = mint_ulid()
                await record_progress(
                    self._session_factory,
                    principal_id,
                    run_uid,
                    "finding.started",
                    memory_ids=finding.memory_ids,
                    finding_uid=finding_uid,
                )
                draft = await self._provider.verdict(
                    finding,
                    report,
                    run_uid=run_uid,
                    machine_id=machine_id,
                )
                _require_allowed(finding, draft)
                await record_progress(
                    self._session_factory,
                    principal_id,
                    run_uid,
                    "finding.completed",
                    memory_ids=finding.memory_ids,
                    finding_uid=finding_uid,
                    action=draft.action,
                )
                suppressed = await self._was_seen_unchanged(finding, draft.action)
                judged.append(
                    _JudgedFinding(
                        finding_uid=finding_uid,
                        verdict_uid=verdict_uid,
                        finding=finding,
                        draft=draft,
                        suppressed=suppressed,
                    )
                )
        except Exception as exc:
            error = _bounded_error(exc)

        actions: list[tuple[_JudgedFinding, str, str | None, dict[str, Any]]] = []
        queued = 0
        for item in judged:
            proposal = item.draft.model_dump(mode="json", exclude_none=True)
            proposal["finding_fingerprint"] = item.finding.fingerprint
            proposal["sources"] = item.finding.evidence.get("memories", [])
            proposal["signals"] = item.finding.evidence.get("signals", {})
            if item.suppressed:
                actions.append((item, "noop", None, {"reason": "unchanged rejected proposal"}))
                continue
            if item.draft.action == "keep":
                actions.append((item, "noop", None, {"reason": "surgeon verdict kept corpus"}))
                continue
            try:
                card = await self._queue_service.enqueue_curator(
                    run_uid=run_uid,
                    finding_uid=item.finding_uid,
                    principal_id=principal_id,
                    machine_id=machine_id,
                    action=item.draft.action,
                    memory_ids=item.finding.memory_ids,
                    proposal=proposal,
                )
            except Exception as exc:
                actions.append((item, "refused", None, {"reason": _bounded_error(exc)}))
                continue
            if card is None:
                actions.append(
                    (item, "refused", None, {"reason": "proposal collided with live corpus"})
                )
                continue
            queued += 1
            actions.append(
                (
                    item,
                    "queued",
                    card.item_uid,
                    {"verdict": item.draft.action, "finding": item.finding.fingerprint},
                )
            )

        await self._persist_run(
            run_uid,
            principal_id=principal_id,
            trigger=trigger,
            report=report,
            admitted=admitted,
            pressure=pressure,
            judged=judged,
            actions=actions,
            queued=queued,
            error=error,
        )
        if error is None:
            await self._advance_cursor(principal_id, admitted, pressure)
        return await self._run_receipt(run_uid)

    async def _trigger_snapshot(self, principal_id: str) -> tuple[int, int]:
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(
                        CuratorTriggerState.admitted_writes,
                        CuratorTriggerState.pressure_events,
                    ).where(CuratorTriggerState.principal_id == principal_id)
                )
            ).one_or_none()
        return (0, 0) if row is None else (int(row[0]), int(row[1]))

    async def _was_seen_unchanged(self, finding: HealthFinding, action: str) -> bool:
        async with self._session_factory() as session:
            count = await session.scalar(
                select(func.count())
                .select_from(CuratorFinding)
                .join(CuratorVerdict, CuratorVerdict.finding_uid == CuratorFinding.finding_uid)
                .join(
                    ApprovalQueueItem,
                    ApprovalQueueItem.curator_finding_uid == CuratorFinding.finding_uid,
                )
                .where(
                    CuratorFinding.fingerprint == finding.fingerprint,
                    CuratorVerdict.action == action,
                    ApprovalQueueItem.state.in_(("pending", "rejected")),
                )
            )
        return bool(count)

    async def _persist_run(
        self,
        run_uid: str,
        *,
        principal_id: str,
        trigger: Trigger,
        report: PalaceHealthReport,
        admitted: int,
        pressure: int,
        judged: list[_JudgedFinding],
        actions: list[tuple[_JudgedFinding, str, str | None, dict[str, Any]]],
        queued: int,
        error: str | None,
    ) -> None:
        await self._record_model(report, run_uid)
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    insert(CuratorRun).values(
                        run_uid=run_uid,
                        principal_id=principal_id,
                        trigger=trigger,
                        report_version=report.version,
                        report=report.model_dump(mode="json"),
                        admitted_writes_snapshot=admitted,
                        pressure_snapshot=pressure,
                        verdict_count=len(judged),
                        queued_count=queued,
                        executed_count=0,
                        status="completed" if error is None else "failed",
                        error=error,
                    )
                )
                for item in judged:
                    await session.execute(
                        insert(CuratorFinding).values(
                            finding_uid=item.finding_uid,
                            run_uid=run_uid,
                            ordinal=item.finding.ordinal,
                            kind=item.finding.kind,
                            memory_ids=[str(value) for value in item.finding.memory_ids],
                            evidence=item.finding.evidence,
                            fingerprint=item.finding.fingerprint,
                        )
                    )
                    await session.execute(
                        insert(CuratorVerdict).values(
                            verdict_uid=item.verdict_uid,
                            finding_uid=item.finding_uid,
                            action=item.draft.action,
                            rationale=item.draft.rationale,
                            proposal=item.draft.model_dump(mode="json", exclude_none=True),
                        )
                    )
                for item, outcome, queue_item_uid, detail in actions:
                    await session.execute(
                        insert(CuratorAction).values(
                            action_uid=mint_ulid(),
                            verdict_uid=item.verdict_uid,
                            finding_uid=item.finding_uid,
                            queue_item_uid=queue_item_uid,
                            outcome=outcome,
                            detail=detail,
                        )
                    )

    async def _record_model(self, report: PalaceHealthReport, run_uid: str) -> None:
        async with self._session_factory() as session:
            models = (
                await session.scalars(
                    select(SpendEvent.model)
                    .distinct()
                    .where(
                        SpendEvent.run_id == run_uid,
                        SpendEvent.purpose == "curation",
                        SpendEvent.model.is_not(None),
                    )
                    .order_by(SpendEvent.model)
                )
            ).all()
        report.review_summary["model"] = ", ".join(models) or None

    async def _advance_cursor(self, principal_id: str, admitted: int, pressure: int) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    postgresql_insert(CuratorTriggerState)
                    .values(
                        principal_id=principal_id,
                        admitted_writes=admitted,
                        last_run_writes=admitted,
                        pressure_events=pressure,
                        last_run_pressure=pressure,
                    )
                    .on_conflict_do_update(
                        index_elements=[CuratorTriggerState.principal_id],
                        set_={
                            "last_run_writes": admitted,
                            "last_run_pressure": pressure,
                            "updated_at": func.now(),
                        },
                    )
                )

    async def _run_receipt(self, run_uid: str) -> CuratorRunReceipt:
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        select(*CuratorRun.__table__.c).where(CuratorRun.run_uid == run_uid)
                    )
                )
                .mappings()
                .one()
            )
        return _receipt(row)


def _receipt(row: Any) -> CuratorRunReceipt:
    return CuratorRunReceipt(
        run_uid=row["run_uid"],
        principal_id=row["principal_id"],
        trigger=row["trigger"],
        status=row["status"],
        admitted_writes_snapshot=row["admitted_writes_snapshot"],
        pressure_snapshot=row["pressure_snapshot"],
        verdict_count=row["verdict_count"],
        queued_count=row["queued_count"],
        executed_count=row["executed_count"],
        report=PalaceHealthReport.model_validate(row["report"]),
        error=row["error"],
        completed_at=row["completed_at"],
    )


def _require_allowed(finding: HealthFinding, draft: CuratorVerdictDraft) -> None:
    allowed = {
        "duplicate": {"keep", "merge", "contradict", "supersede"},
        "contradiction": {"keep", "contradict", "supersede"},
        "stale": {"keep", "supersede", "retire"},
        "slop": {"keep", "retire", "split"},
        "keyword": {"keep", "keyword_repair"},
    }[finding.kind]
    if draft.action not in allowed:
        raise CuratorProviderError(
            f"curator returned {draft.action!r} for {finding.kind!r}; allowed: {sorted(allowed)}"
        )


def _bounded_error(exc: Exception) -> str:
    message = " ".join(str(exc).split()) or type(exc).__name__
    return message[:500]


__all__ = ["CuratorService"]
