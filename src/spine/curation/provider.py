"""LLM verdict seam for curator findings; judgment only, never writes."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Protocol

import httpx
from pydantic import ValidationError

from spine.agent_prompts import edited_prompt_hint, memory_wording
from spine.curation.contracts import (
    CuratorVerdictDraft,
    HealthFinding,
    PalaceHealthReport,
)
from spine.curation.policy import CuratorPolicy, configured_model
from spine.extraction.facts import RepairFailed
from spine.ids import mint_ulid
from spine.model_policy import (
    ModelPolicyResolver,
    OpenRouterCatalogClient,
    filter_supported_parameters,
    rejected_parameter,
)
from spine.spend.contracts import SpendEventInput
from spine.spend.service import SpendService


class CuratorVerdictProvider(Protocol):
    async def resolve_model(self, principal_id: str, run_uid: str) -> str: ...

    async def verdict(
        self,
        finding: HealthFinding,
        report: PalaceHealthReport,
        *,
        run_uid: str,
        machine_id: str,
    ) -> CuratorVerdictDraft: ...


class MemoryModelError(RuntimeError):
    """A background model could not complete its request."""


class ExtractorRefused(MemoryModelError):
    def __init__(self):
        super().__init__("Memory's extractor model was refused by the provider.")


class NoModelEndpoint(ExtractorRefused):
    """The broker has no route supporting the requested parameters."""


class CuratorProviderError(MemoryModelError):
    """The verdict model failed or returned an invalid bounded verdict."""


class UnavailableCuratorProvider:
    """Fail plainly when a Palace has no configured curator model credential."""

    async def resolve_model(self, principal_id: str, run_uid: str) -> str:
        raise CuratorProviderError("curator model is not configured")

    async def verdict(
        self,
        finding: HealthFinding,
        report: PalaceHealthReport,
        *,
        run_uid: str,
        machine_id: str,
    ) -> CuratorVerdictDraft:
        del finding, report, run_uid, machine_id
        raise CuratorProviderError("curator model is not configured")


def retryable_status(status):
    return status in (408, 429) or status >= 500


async def post_completion(client, endpoint, api_key, catalog, body, *, timeout, retry_stalls=False):
    """Keep the chosen model and spend at most one retry on this request."""
    supported = await catalog.parameters_for(body["model"], client=client)
    routing = background_provider_routing(endpoint)
    body = {
        **body,
        **filter_supported_parameters({"temperature": 0}, supported),
        **routing,
    }
    if not routing:
        body.pop("usage", None)

    async def send():
        return await client.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=timeout,
        )

    try:
        response = await send()
    except httpx.TimeoutException as exc:
        if not retry_stalls:
            raise
        meta = {"went_back_after": type(exc).__name__}
    else:
        if response.status_code == 400:
            try:
                error = response.json()
            except ValueError:
                error = response.text
            name = rejected_parameter(400, error, body)
            if name is None:
                return response, {}
            del body[name]
            meta = {"omitted_parameter": name}
        elif retry_stalls and retryable_status(response.status_code):
            meta = {"went_back_after": f"HTTP {response.status_code}"}
        else:
            return response, {}
    logging.getLogger(__name__).info("Retrying background completion: %s", meta)
    return await send(), meta


class OpenRouterBackgroundProvider:
    """Resolve one Memory model per job and record every completion."""

    error_type = MemoryModelError

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        spend_service: SpendService,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 45.0,
        client: httpx.AsyncClient | None = None,
        policy: CuratorPolicy | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Memory model provider requires an API key")
        self._api_key = api_key
        base_url = base_url.rstrip("/")
        self._provider = "openrouter" if base_url == "https://openrouter.ai/api/v1" else "openai"
        self._spend_service = spend_service
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None
        self._policy = policy
        self._static_model = configured_model(model, base_url)
        self._catalog = OpenRouterCatalogClient(api_key, base_url=base_url, http_client=client)
        self._run_models: dict[tuple[str, str], str] = {}

    @property
    def configured_model(self):
        return self._static_model.partition(":")[2]

    async def resolve_model(self, principal_id: str, run_uid: str) -> str:
        key = (principal_id, run_uid)
        cached = self._run_models.get(key)
        if cached is None:
            selected = self._static_model
            if self._policy is not None:
                policy = await self._policy.read(principal_id)
                if policy.startswith("pinned:"):
                    selected = policy.removeprefix("pinned:")
                elif self._provider == "openrouter":
                    resolver = ModelPolicyResolver(
                        policy=policy,
                        static_model=selected,
                        static_context_tokens=1_000_000,
                        catalog=self._catalog,
                    )
                    selected = (await resolver.resolve(run_uid)).model
            cached = (
                _openrouter_model(selected)
                if self._provider == "openrouter"
                else selected.removeprefix("openai:")
            )
            self._run_models[key] = cached
        return cached

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        run_uid: str,
        machine_id: str,
        principal_id: str,
        finding: HealthFinding | None = None,
        job=None,
    ) -> str:
        role = "curator verdict" if finding else "extractor"
        try:
            response, retry = await post_completion(
                self._client,
                self._endpoint,
                self._api_key,
                self._catalog,
                {
                    "model": model,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                },
                timeout=self._timeout,
            )
        except httpx.RequestError as exc:
            raise self.error_type(f"{role} request failed") from exc
        if response.status_code < 200 or response.status_code >= 300:
            if finding is None and response.status_code in {400, 401, 403, 404, 422}:
                if response.status_code == 404 and "no endpoints" in response.text.casefold():
                    raise NoModelEndpoint()
                raise ExtractorRefused()
            raise self.error_type(f"{role} provider returned HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise self.error_type(f"{role} response was malformed") from exc
        await self._receipt(
            payload,
            response=response,
            run_uid=run_uid,
            machine_id=machine_id,
            principal_id=principal_id,
            finding=finding,
            model=model,
            retry=retry,
            job=job,
        )
        try:
            choice = payload["choices"][0]
            if job and choice.get("finish_reason") not in (None, "stop"):
                raise RepairFailed("The model did not finish the draft.")
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("content is not text")
        except (KeyError, IndexError, TypeError) as exc:
            raise self.error_type(f"{role} response was malformed") from exc
        return content

    async def _receipt(
        self,
        payload: object,
        *,
        response: httpx.Response,
        run_uid: str,
        machine_id: str,
        principal_id: str,
        finding: HealthFinding | None,
        model: str,
        retry: dict[str, str],
        job=None,
    ) -> None:
        data = payload if isinstance(payload, dict) else {}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        raw_cost = usage.get("cost")
        try:
            cost = None if raw_cost is None else Decimal(str(raw_cost))
        except InvalidOperation:
            cost = None
        event_uid = mint_ulid()
        event = SpendEventInput(
            event_uid=event_uid,
            ts=datetime.now(UTC),
            product_type="llm.request",
            quantity_type="request",
            unit_of_measure="request",
            quantity=Decimal(1),
            cost_usd=cost,
            basis="measured" if cost is not None else "estimated",
            behavior="variable",
            purpose=job.purpose if job else ("curation" if finding else "extraction"),
            thread_id=job.body.thread_id if job else None,
            principal_id=principal_id,
            machine_id=machine_id,
            origin_agent="maintenance" if finding else "extractor",
            run_id=run_uid,
            model=str(data.get("model") or model),
            provider=self._provider,
            ref=response.headers.get("x-request-id")
            or (f"curator:{run_uid}:{finding.ordinal}" if finding else f"extractor:{event_uid}"),
            meta={
                **retry,
                **({"finding_kind": finding.kind} if finding else {}),
                "prompt_tokens": _json_int(usage.get("prompt_tokens")),
                "completion_tokens": _json_int(usage.get("completion_tokens")),
            },
        )
        await self._spend_service.append([event])
        if job is not None:
            job.input_tokens += event.meta["prompt_tokens"] or 0
            job.output_tokens += event.meta["completion_tokens"] or 0
            if omitted := retry.get("omitted_parameter"):
                job.omitted_parameters.add(omitted)

    def finish(self, principal_id: str, run_uid: str) -> None:
        self._run_models.pop((principal_id, run_uid), None)

    async def aclose(self) -> None:
        await self._catalog.aclose()
        if self._owns_client:
            await self._client.aclose()


class OpenRouterCuratorProvider(OpenRouterBackgroundProvider):
    """One structured verdict per deterministic finding."""

    error_type = CuratorProviderError

    async def verdict(
        self,
        finding: HealthFinding,
        report: PalaceHealthReport,
        *,
        run_uid: str,
        machine_id: str,
    ) -> CuratorVerdictDraft:
        prompt = _verdict_prompt(finding, report)
        model = await self.resolve_model(report.principal_id, run_uid)
        messages = [
            {
                "role": "system",
                "content": (memory_wording("curator.review")),
            },
            {"role": "user", "content": prompt},
        ]
        # v2.133 / M4IN: a verdict missing what its action needs goes back once with the
        # rule it broke (gpt-4.1-mini merged without label, body and keywords).
        for attempt in (0, 1):
            content = await self.complete(
                messages,
                model=model,
                run_uid=run_uid,
                machine_id=machine_id,
                principal_id=report.principal_id,
                finding=finding,
            )
            try:
                return CuratorVerdictDraft.model_validate_json(_strip_fence(content))
            except ValueError as exc:
                error = (
                    "; ".join(
                        f"{'.'.join(map(str, item['loc'])) or 'verdict'}: {item['msg']}"
                        for item in exc.errors()
                    )
                    if isinstance(exc, ValidationError)
                    else str(exc)
                )
                if attempt == 1:
                    raise CuratorProviderError(
                        f"curator verdict response was malformed: {error}"
                        + edited_prompt_hint("curator.review", "curator.action", "curator.retry")
                    ) from exc
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": memory_wording("curator.retry")
                        + error
                        + ". Return the complete JSON verdict.",
                    },
                ]
        raise CuratorProviderError("curator verdict response was malformed")


def _verdict_prompt(finding: HealthFinding, report: PalaceHealthReport) -> str:
    allowed = {
        "duplicate": ["keep", "merge", "contradict", "supersede"],
        "contradiction": ["keep", "contradict", "supersede"],
        "stale": ["keep", "supersede", "retire"],
        "slop": ["keep", "retire", "split"],
        "keyword": ["keep", "keyword_repair"],
    }[finding.kind]
    return json.dumps(
        {
            "health_report": {
                "format": report.format,
                "version": report.version,
                "corpus_revision": report.corpus_revision,
                "active_units": report.active_units,
            },
            "finding": finding.model_dump(mode="json"),
            "allowed_actions": allowed,
            "schema": CuratorVerdictDraft.model_json_schema(),
            "surgeon_order": ["keep", "edge", "edit", "merge", "rewrite"],
            "constraints": memory_wording("curator.action").splitlines(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def background_provider_routing(endpoint: str) -> dict[str, object]:
    """A-086: require the reply format and exclude known 4-bit hosts, retaining unknown."""
    if not endpoint.startswith("https://openrouter.ai/api/v1/"):
        return {}
    return {
        "provider": {
            "require_parameters": True,
            "quantizations": ["int8", "fp6", "fp8", "mxfp8", "fp16", "bf16", "fp32", "unknown"],
        }
    }


def _openrouter_model(model: str) -> str:
    provider, separator, name = model.partition(":")
    if separator and provider == "openrouter":
        return name
    return f"{provider}/{name}" if separator else model


def _strip_fence(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            stripped = stripped[first_newline + 1 : -3].strip()
    return stripped


def _json_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


__all__ = [
    "CuratorProviderError",
    "CuratorVerdictProvider",
    "OpenRouterCuratorProvider",
    "UnavailableCuratorProvider",
]
