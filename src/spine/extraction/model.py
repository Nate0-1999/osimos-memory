"""One structured job on the owner's Extractor policy."""

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from uuid import UUID

from pydantic import Field, ValidationError

from spine.agent_prompts import edited_prompt_hint, memory_wording, read_prompts, use_prompt_words
from spine.contracts import ContractModel
from spine.curation.provider import MemoryModelError, NoModelEndpoint, _strip_fence
from spine.embeddings import embedding_thread
from spine.extraction.facts import RepairFailed
from spine.ids import mint_ulid


class FactInput(ContractModel):
    principal_id: str = Field(min_length=1)
    machine_id: str = Field(min_length=1)
    thread_id: UUID | None = None
    label_max: int = Field(default=64, gt=0)
    memory_max_tokens: int = Field(default=128, gt=0)
    run_request_limit: int = Field(default=40, gt=0)
    run_total_tokens_limit: int = Field(default=500_000, gt=0)


class FactBudgetExceeded(MemoryModelError):
    def __init__(self, limit):
        self.limit = limit
        super().__init__(
            "The memory draft reached its token budget."
            if limit == "tokens"
            else "The memory draft reached its model budget."
        )


@dataclass
class ModelRun:
    provider: object
    model: str
    run_uid: str
    body: FactInput
    purpose: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    omitted_parameters: set[str] = field(default_factory=set)

    @property
    def tokens(self):
        return self.input_tokens + self.output_tokens

    async def complete(self, key, prompt, schema, *, attempts=2, request_ceiling=None):
        messages = [
            {"role": "system", "content": memory_wording(key)},
            {
                "role": "user",
                "content": prompt
                + "\nReturn JSON matching "
                + json.dumps(schema.model_json_schema()),
            },
        ]
        for attempt in range(attempts):
            try:
                content = await self.request(messages)
            except NoModelEndpoint:
                if request_ceiling is not None and self.requests >= request_ceiling:
                    raise RepairFailed("The divider used its request budget.") from None
                if self.model == self.provider.configured_model:
                    raise
                self.model = self.provider.configured_model
                content = await self.request(messages)
            try:
                return schema.model_validate_json(_strip_fence(content))
            except ValidationError as exc:
                if attempt + 1 == attempts:
                    raise RepairFailed(
                        "Extractor returned invalid structured facts." + edited_prompt_hint(key)
                    ) from exc
                messages.extend(
                    [
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": memory_wording("extract.json") + str(exc)},
                    ]
                )

    async def request(self, messages):
        if self.tokens >= self.body.run_total_tokens_limit:
            raise FactBudgetExceeded("tokens")
        if self.requests >= self.body.run_request_limit:
            raise FactBudgetExceeded("requests")
        self.requests += 1
        content = await self.provider.complete(
            messages,
            model=self.model,
            run_uid=self.run_uid,
            machine_id=self.body.machine_id,
            principal_id=self.body.principal_id,
            job=self,
        )
        if self.tokens > self.body.run_total_tokens_limit:
            raise FactBudgetExceeded("tokens")
        return content


@asynccontextmanager
async def fact_job(extractor, body, purpose):
    if extractor.provider is None:
        raise MemoryModelError("Memory extraction needs SPINE_OPENAI_API_KEY.")
    uid = mint_ulid()
    provider = extractor.provider
    model = await provider.resolve_model(body.principal_id, uid)
    token = embedding_thread.set(body.thread_id)
    try:
        async with extractor.sessions() as session:
            edits = await read_prompts(session, body.principal_id)
        with use_prompt_words(edits):
            yield ModelRun(provider, model, uid, body, purpose)
    finally:
        embedding_thread.reset(token)
        provider.finish(body.principal_id, uid)
