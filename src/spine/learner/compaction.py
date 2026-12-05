"""Replay compaction instructions inside the existing cross-loop optimization ledger."""

import hashlib
import json
import logging
import re
from collections import defaultdict, deque
from datetime import UTC, datetime
from decimal import Decimal
from urllib.parse import unquote, urlsplit

import httpx
from sqlalchemy import select, text

from spine.agent_prompts import memory_prompt_run, memory_wording
from spine.curation.policy import configured_model
from spine.curation.provider import post_completion, retryable_status
from spine.db.models import OptimizationRun, ScorerConfig
from spine.embeddings import EmbeddingAPIError, EmbeddingReceiptContext, EmbeddingTransportError
from spine.ids import mint_ulid
from spine.learner.model import identity_is_excluded
from spine.model_policy import OpenRouterCatalogClient
from spine.spend.contracts import SpendEventInput
from spine.tokens import cl100k_token_count

logger = logging.getLogger(__name__)


def _goes_back(error, call):
    """Name a provider stall that earns its one retry.

    A fit is many provider calls in a row; before this, one silent request failed the
    whole fit and wasted the spend already made (F169, M6CP). Anything else is raised.
    """
    cause = error.__cause__ if isinstance(error, EmbeddingTransportError) else error
    status = getattr(getattr(error, "response", error), "status_code", 0)
    if not (isinstance(cause, httpx.TimeoutException) or retryable_status(status)):
        raise error
    failure = f"HTTP {status}" if status else type(cause).__name__
    logger.warning("Compaction back-test %s call failed (%s); it goes back once", call, failure)
    return failure


async def history(session, principal):
    query = select(OptimizationRun).where(
        OptimizationRun.loop.in_(("compaction_source", "compaction_instructions"))
    )
    if principal is not None:
        query = query.where(
            OptimizationRun.corpus_stratification["principal_id"].astext == principal
        )
    return list((await session.scalars(query.order_by(OptimizationRun.run_uid))).all())


def policy_and_generations(rows, active_policy=None):
    generations = {}
    current = None
    for row in rows:
        if row.loop == "compaction_source":
            policy = row.incumbent_params["policy"]
            if current is None:
                current = policy
                generations[policy["id"]] = {
                    **policy,
                    "date": row.started_at.isoformat(),
                    "scores": None,
                    "adopted": True,
                }
        elif row.challenger_params:
            policy = row.challenger_params
            generations[policy["id"]] = {
                **policy,
                "date": row.started_at.isoformat(),
                "scores": row.backtest_scores,
                "adopted": row.verdict == "adopted",
                "verdict": row.verdict,
            }
            if row.verdict == "adopted":
                current = policy
    last = next((row for row in reversed(rows) if row.loop == "compaction_instructions"), None)
    if active_policy and active_policy["id"] in generations:
        current = active_policy
        generations[current["id"]]["adopted"] = True
        generations[current["id"]]["verdict"] = "adopted"
    return {
        "active": current,
        "generations": list(generations.values()),
        "last_backtest": last.verdict if last else None,
    }


async def compaction_snapshot(session, principal):
    rows = await history(session, principal)
    params = await session.scalar(select(ScorerConfig.params).where(ScorerConfig.active))
    return policy_and_generations(rows, (params or {}).get("_compaction"))


class CompactionLearner:
    def __init__(self, sessions, *, principal, settings, embeddings, spend, curator):
        self.sessions, self.principal, self.settings = sessions, principal, settings
        self.embeddings, self.spend = embeddings, spend
        self.curator = curator
        self._catalog_config = None

    async def snapshot(self):
        async with self.sessions() as session:
            return await compaction_snapshot(session, self.principal)

    async def record(self, trigger, principal):
        record = trigger.record.model_dump(mode="json")
        policy = record["policy"]
        if "{messages}" not in policy["instructions"] or not 1 <= policy["memory_size"] <= 128:
            raise ValueError(
                "Compaction policy needs {messages} and a positive size within 128 tokens."
            )
        async with self.sessions() as session, session.begin():
            if await session.get(OptimizationRun, trigger.event_uid):
                return
            await self._append(
                session,
                trigger.event_uid,
                "compaction_source",
                trigger.event_uid,
                {"policy": policy, "record": record},
                None,
                {},
                "recorded",
                principal=principal,
                thread=trigger.thread_id,
            )

    async def _append(
        self,
        session,
        uid,
        loop,
        event,
        incumbent,
        candidate,
        scores,
        verdict,
        *,
        principal=None,
        thread=None,
        corpus=(),
        started=None,
        costs=(),
        proposal_version=None,
    ):
        now = datetime.now(UTC)
        version = await session.scalar(select(ScorerConfig.version).where(ScorerConfig.active))
        session.add(
            OptimizationRun(
                run_uid=uid,
                loop=loop,
                trigger_kind="compaction" if thread else "manual",
                trigger_event_uid=event,
                trigger_thread_id=thread,
                corpus_fingerprint=hashlib.sha256(
                    json.dumps(list(corpus), sort_keys=True).encode()
                ).hexdigest(),
                corpus_size=len(corpus),
                corpus_max_size=self.settings.optimization_corpus_max_dispositions,
                corpus_stratification={"principal_id": principal or self.principal},
                incumbent_version=version,
                challenger_version=proposal_version,
                incumbent_params=incumbent,
                challenger_params=candidate,
                backtest_scores=scores,
                verdict=verdict,
                tie_break_applied={},
                cost_refs=list(costs),
                started_at=started or now,
                completed_at=now,
            )
        )

    async def prepare(self, session, event, *, memory_size=None, preview=False):
        try:
            async with memory_prompt_run(session, self.principal):
                return await self._prepare(session, event, memory_size=memory_size, preview=preview)
        except Exception:
            async with self.sessions() as session, session.begin():
                current = (await compaction_snapshot(session, self.principal))["active"]
                if current is not None:
                    await self._append(
                        session,
                        mint_ulid(),
                        "compaction_instructions",
                        event,
                        current,
                        None,
                        {},
                        "failed",
                    )
            raise

    async def _prepare(self, session, event, *, memory_size=None, preview=False):
        # The caller owns the scorer's snapshot and optimizer lock.
        rows = await history(session, self.principal)
        current = (await compaction_snapshot(session, self.principal))["active"]
        if current is None:
            return
        outcomes = (
            (
                await session.execute(
                    text("""
            SELECT memory_id::text, outcome, ts FROM creation_outcome
            WHERE principal_id = :principal ORDER BY ts
        """),
                    {"principal": self.principal},
                )
            )
            .mappings()
            .all()
        )
        labels = defaultdict(set)
        if not preview:
            from spine.learner.creation import creation_snapshot

            outcomes = (await creation_snapshot(session, self.principal))["events"]
        for outcome in outcomes:
            labels[str(outcome["memory_id"])].add(outcome["outcome"])
        groups = defaultdict(deque)
        for row in reversed(rows):
            if row.loop != "compaction_source":
                continue
            record = row.incumbent_params["record"]
            if not preview and identity_is_excluded(
                principal_id=self.principal, machine_id=record["machine_id"]
            ):
                continue
            facts = []
            for fact in record["facts"]:
                observed = labels[str(fact.get("memory_id", ""))]
                target = (
                    -1
                    if observed & {"deleted", "rejected", "never", "curator_retired"}
                    else 1
                    if "used" in observed
                    else 0
                )
                facts.append(
                    {"body": fact["body"], "target": target, "memory_id": fact["memory_id"]}
                )
            if any(fact["target"] for fact in facts):
                groups[str(row.trigger_thread_id)].append(
                    {
                        "id": row.run_uid,
                        "source": record["source"],
                        "facts": facts,
                    }
                )
        corpus = []
        while groups and len(corpus) < self.settings.optimization_corpus_max_dispositions:
            for key in list(groups):
                if len(corpus) == self.settings.optimization_corpus_max_dispositions:
                    break
                corpus.append(groups[key].popleft())
                if not groups[key]:
                    del groups[key]
        corpus.sort(key=lambda item: item["id"])
        if len(corpus) < 2:
            return
        # Candidate construction sees older spans only. Both prompts replay the same
        # newer spans; outcomes never appear in a replay request.
        cutoff = max(1, int(len(corpus) * (1 - self.settings.learner_holdout_fraction)))
        cutoff = min(cutoff, len(corpus) - 1)
        uid, started, costs = mint_ulid(), datetime.now(UTC), []
        candidate = (
            {**current, "memory_size": memory_size}
            if memory_size is not None
            else await self._call(
                memory_wording("learner.propose")
                + json.dumps({"current": current, "training": corpus[:cutoff]}),
                uid,
                costs,
            )
        )
        instructions, size = candidate["instructions"], candidate["memory_size"]
        if (
            not isinstance(instructions, str)
            or "{messages}" not in instructions
            or type(size) is not int
            or not 1 <= size <= 128
        ):
            raise ValueError("Invalid compaction instruction candidate")
        candidate = {
            "id": uid,
            "parent": current["id"],
            "instructions": instructions,
            "memory_size": size,
        }
        scores, token_sizes = {}, {}
        for name, policy in (("incumbent", current), ("candidate", candidate)):
            score, count, tokens = 0, 0, 0
            for span_index, span in enumerate(corpus):
                replay = await self._call(
                    memory_wording("learner.replay")
                    + str(policy["memory_size"])
                    + " cl100k tokens.\n"
                    + policy["instructions"].replace("{messages}", span["source"]),
                    uid,
                    costs,
                    kind="replay",
                )
                bodies = replay["facts"]
                if not isinstance(bodies, list) or any(
                    not isinstance(body, str) or cl100k_token_count(body) > policy["memory_size"]
                    for body in bodies
                ):
                    raise ValueError("Invalid compaction replay facts")
                embed = (
                    [fact["body"] for fact in span["facts"]] + bodies,
                    EmbeddingReceiptContext(
                        principal_id=self.principal,
                        run_id=uid,
                        origin_agent="compaction-learner",
                    ),
                )
                try:
                    vectors = await self.embeddings.embed_with_receipt(*embed)
                except (EmbeddingTransportError, EmbeddingAPIError) as error:
                    _goes_back(error, "embedding")
                    vectors = await self.embeddings.embed_with_receipt(*embed)
                reference = vectors[: len(span["facts"])]
                produced = vectors[len(reference) :]
                matched = set()
                for body, vector in zip(bodies, produced, strict=True):
                    similarities = [
                        sum(a * b for a, b in zip(vector, other, strict=True))
                        / max(
                            1e-12,
                            sum(a * a for a in vector) ** 0.5 * sum(b * b for b in other) ** 0.5,
                        )
                        for other in reference
                    ]
                    if similarities and max(similarities) >= self.settings.dedup_sim:
                        match = max(range(len(similarities)), key=similarities.__getitem__)
                        matched.add(match)
                        if name == "candidate":
                            memory_id = span["facts"][match]["memory_id"]
                            token_sizes[memory_id] = cl100k_token_count(body)
                # Novel facts are neutral. A removed match costs one; retaining a used
                # fact earns one. Duplicate paraphrases cannot pad the score.
                score += (
                    sum(
                        fact["target"] if index in matched else 0
                        for index, fact in enumerate(span["facts"])
                    )
                    if span_index >= cutoff
                    else 0
                )
                if span_index >= cutoff:
                    count += len(bodies)
                    tokens += sum(cl100k_token_count(body) for body in bodies)
            scores[name] = {"score": score, "facts": count, "tokens": tokens}

        def rank(value):
            return value["score"], -value["tokens"], -value["facts"]

        return {
            "id": uid,
            "event": event,
            "current": current,
            "candidate": candidate,
            "scores": scores,
            "better": rank(scores["candidate"]) > rank(scores["incumbent"]),
            "token_sizes": token_sizes,
            "corpus": corpus,
            "started": started,
            "costs": costs,
        }

    async def record_fit(self, session, prepared, *, verdict, proposal_version=None, fit=None):
        scores = {**prepared["scores"], "joint_fit": fit}
        await self._append(
            session,
            prepared["id"],
            "compaction_instructions",
            prepared["event"],
            prepared["current"],
            prepared["candidate"],
            scores,
            verdict,
            corpus=prepared["corpus"],
            started=prepared["started"],
            costs=prepared["costs"],
            proposal_version=proposal_version,
        )

    async def _call(self, prompt, uid, costs, *, kind="candidate"):
        key = self.settings.openai_api_key
        if key is None:
            raise ValueError("Compaction instruction learning needs a model credential")
        # Same configured cheap background model as this Palace's curator; no upgrade fallback.
        base = self.settings.chat_base_url.rstrip("/")
        provider, _, model = configured_model(self.settings.chat_model, base).partition(":")
        if self.curator is not None:
            model = await self.curator.resolve_model(self.principal, uid)
        if self._catalog_config != (base, key):
            self._catalog = OpenRouterCatalogClient(key.get_secret_value(), base_url=base)
            self._catalog_config = (base, key)
        properties = (
            {"facts": {"type": "array", "items": {"type": "string"}}}
            if kind == "replay"
            else {
                "instructions": {"type": "string"},
                "memory_size": {"type": "integer", "minimum": 1, "maximum": 128},
            }
        )
        async with httpx.AsyncClient() as client:
            response, retry = await post_completion(
                client,
                base + "/chat/completions",
                key.get_secret_value(),
                self._catalog,
                {
                    "model": model,
                    "usage": {"include": True},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "compaction_" + kind,
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": properties,
                                "required": list(properties),
                                "additionalProperties": False,
                            },
                        },
                    },
                    "messages": [
                        {
                            "role": "system",
                            "content": memory_wording("learner.evaluate"),
                        },
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=60,
                retry_stalls=True,
            )
        if response.is_error:
            try:
                error = response.json().get("error", {})
                reason = str(error.get("message", response.reason_phrase))
                raw = error.get("metadata", {}).get("raw")
                if raw:
                    reason += " · " + str(raw)
            except (ValueError, AttributeError, TypeError):
                reason = response.reason_phrase
            for value in (
                key.get_secret_value(),
                self.settings.token.get_secret_value(),
                unquote(urlsplit(self.settings.database_url).password or ""),
            ):
                if value:
                    reason = reason.replace(value, "[REDACTED]")
            reason = re.sub(r"(?i)\b(?:sk-[\w-]+|bearer\s+[\w.~-]+)", "[REDACTED]", reason)
            logger.warning(
                "Compaction back-test %s failed (HTTP %s): %s", kind, response.status_code, reason
            )
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        receipt = mint_ulid()
        await self.spend.append(
            [
                SpendEventInput(
                    event_uid=receipt,
                    ts=datetime.now(UTC),
                    product_type="llm.request",
                    quantity_type="request",
                    unit_of_measure="request",
                    quantity=Decimal(1),
                    cost_usd=Decimal(str(usage["cost"])) if usage.get("cost") is not None else None,
                    basis="measured" if usage.get("cost") is not None else "estimated",
                    behavior="variable",
                    purpose="extraction",
                    principal_id=self.principal,
                    origin_agent="compaction-learner",
                    run_id=uid,
                    model=data.get("model", model),
                    provider=provider,
                    ref=data.get("id", receipt),
                    meta={"usage": usage, **retry},
                )
            ]
        )
        costs.append(receipt)
        return json.loads(data["choices"][0]["message"]["content"])
