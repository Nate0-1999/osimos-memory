"""Conversation extraction and shared atomic-fact rules."""

import re
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

from spine._shared.summary import COMPACTION_SUMMARY_PROMPT as COMPACTION_SUMMARY_PROMPT
from spine.tokens import cl100k_token_count

EXTRACTION_INSTRUCTION = (
    "Compact the supplied conversation in ONE pass, following the supplied summary strategy. "
    "Still-live context for the current work goes in working_summary and open_loops. In "
    "candidates, keep the things an agent continuing this problem in the future would want "
    "to know: write each as a self-contained fact sentence that names its own subject and "
    "gets at the problem and its solution concisely. Shorten a single fact to at most 128 "
    "cl100k_base tokens by removing repetition, keeping its meaning and qualifiers. Split "
    "only when it contains multiple independent facts that each stand alone. "
    "Give each independent fact its own candidate, even when "
    "several would fit together under the cap. Keep what the user stated, decided or "
    "corrected unless it "
    "only mattered for the moment. Leave out step-by-step progress and common knowledge. "
    "Never write a secret, credential, token, password or key into any field, not even to "
    "say that one was shared. Keep useful agent-found facts. Give "
    "each candidate a label of at most 64 characters and 2-5 distinct lowercase keywords. "
    "Every transcript message has an id; list in each "
    "candidate's source_message_ids the ids of the messages its fact was drawn from."
)

VERDICT_INSTRUCTION = (
    "Compare one extracted candidate with machine-fetched corpus neighbors. "
    "Propose exactly one verdict: new, already_known, merge, supersede, or contradict. "
    "First check whether any neighbor already contains the candidate's fact. "
    "If so, use already_known and cite that neighbor's ID. This includes a rephrase "
    "or just one clause of a memory containing several facts: extracting one clause "
    "does not add information. Words like 'settled' do not make a fact new. "
    "Otherwise, use new with no targets for an independent fact. Shared subject "
    "words do not make different attributes the same fact. Merge only when the "
    "candidate adds information absent from the existing fact; "
    "supersede or contradict only when "
    "both statements give incompatible values for the same attribute. "
    "All target IDs must be selected from the supplied neighbors. "
    "Return structured data only."
)


REMEMBER_DRAFT_INSTRUCTION = (
    "Generate one short label and 2-5 lowercase searchable keywords for the "
    "supplied memory. Identify whether it contains multiple distinct durable facts; set "
    "multiple_facts true only for independent facts, never merely because the text is long. "
    "A single rule can list several dates, alternatives or exceptions; these are values of "
    "the same rule, not separate facts. For example, a service being closed on two holidays "
    "is one closure schedule. Different subjects or independently stated properties are "
    "separate facts. "
    "Keywords must be distinct nouns or terms. Return only "
    "the requested structured result with no commentary."
)
REMEMBER_SPLIT_INSTRUCTION = (
    "First check how many independent durable facts the complete /remember source contains. "
    "For ONE fact, SHORTEN it to ONE candidate by removing repetition while keeping its "
    "meaning and every qualifier. Reuse the source's wording for dates, frequencies, "
    "quantities, conditions and exceptions; never reinterpret them (fortnightly does not "
    "mean the second Saturday of each month). A recurring duty's schedule, responsible person, "
    "steps "
    "and exceptions belong together; restatements and 'nothing else is claimed' add no facts. "
    "SPLIT only when the source contains multiple independently changeable facts, in source "
    "order. Write each as a "
    "self-contained fact sentence that names its own subject and keeps every claim and "
    "qualifier. Length alone never justifies splitting a single fact. "
    "Directions about remembering, saving or splitting are "
    "instructions for this operation, never facts. Give each candidate a short retrieval "
    "label (prefer 2-5 words and under 40 characters; 64 Unicode code points at most), 2-5 "
    "distinct lowercase searchable keywords, and a body within the supplied cl100k_base "
    "token limit. The application keeps the exact source; return only the candidates."
)
REMEMBER_SPLIT_GUIDANCE = (
    "Nothing was saved: the memory draft could not be completed. "
    "Your text is still in the composer; try again."
)
SEED_SPLIT_INSTRUCTION = (
    "Semantically split the complete Markdown document into durable atomic memories. Preserve "
    "a stated correction as one change: keep its old and replacement values together, with "
    "the update relationship intact, rather than separating them into historical and current "
    "claims. The reviewer must see what changed. Preserve "
    "every durable claim without summarizing or mechanical token chopping. Every child must "
    "stand alone with no unresolved references, contain one claim, use at most 128 cl100k_base "
    "tokens, and include its own short label, kind, and 2-5 distinct lowercase searchable "
    "keywords. Return one to 64 children in source order and structured data only."
)


class RememberDraft(BaseModel):
    """One tools-free model completion for a `/remember` write."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: StrictStr
    keywords: list[StrictStr]
    multiple_facts: StrictBool = False


class RememberSplitCandidate(BaseModel):
    """One atomic fact proposed for a multi-fact or oversized `/remember`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # WALL Palace writes / A-049: every split child must fit the atomic save contract.
    label: StrictStr = Field(
        min_length=1,
        max_length=64,
        description=(
            "A short retrieval handle, preferably 2-5 words and under 40 characters; one "
            "nonblank line with 64 Unicode code points as the hard maximum."
        ),
    )
    body: StrictStr = Field(
        description="One self-contained fact within the supplied token limit, keeping its "
        "meaning and qualifiers; a source fact within the limit is copied verbatim."
    )
    # WALL Palace writes / A-049: each split child keeps the required retrieval keywords.
    keywords: list[StrictStr] = Field(min_length=2, max_length=5)


class RememberSplitDraft(BaseModel):
    """The source-ordered facts of a multi-fact or oversized `/remember`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidates: list[RememberSplitCandidate]


class ExtractionCandidateDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    # WALL Palace writes / C.4: model retries must enforce the stored label limit.
    label: StrictStr = Field(min_length=1, max_length=64)
    body: StrictStr = Field(
        description="Exactly one independently editable fact. Two properties of the same "
        "subject are separate candidates: changing one must not require editing the other."
    )
    kind: Literal["fact", "preference", "procedure", "project_note", "persona"]
    # WALL Palace writes / ADR-022: extracted candidates retain the memory keyword contract.
    keywords: list[StrictStr] = Field(min_length=2, max_length=5)
    # SD-072: the messages a fact came from decide the folder its memory is born in.
    source_message_ids: list[StrictStr] = Field(
        default_factory=list,
        description="The ids of the transcript messages this fact was drawn from.",
    )


class ExtractionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    working_summary: StrictStr
    open_loops: list[StrictStr]
    # v2.133: no count cap; the curator, not the extractor, limits the Palace's growth.
    candidates: list[ExtractionCandidateDraft]


class SeedSplitDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidates: list[ExtractionCandidateDraft]


class ExtractionVerdictDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    verdict: Literal["new", "already_known", "merge", "supersede", "contradict"]
    target_ids: list[UUID] = Field(
        description="For already_known, cite the existing memory containing the fact. "
        "For merge/supersede/contradict, cite affected neighbors. Only new has no targets."
    )


TOO_LONG = "this memory is too long; shorten one claim, split only independent claims"
# v2.133: a fact opening on a bare pronoun leans on context it does not carry.
_BARE_PRONOUNS = frozenset(
    {"it", "its", "they", "them", "their", "theirs", "he", "him", "his", "she", "her", "hers"}
)
_LIST_ITEM = re.compile(r"(?m)^\s*(?:[-*\u2022]|\d+[.)])\s")
# v2.133 "secrets left out": the credential shapes a fact must never carry to the Palace.
_SECRET = re.compile(
    r"\b(?:(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_\w{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
)
LEAVE_SECRET_OUT = "this memory contains a secret; leave the secret out"


def redact_secrets(body: str) -> str:
    return _SECRET.sub("[secret left out]", body)


def fact_problems(body: str, memory_max_tokens: int) -> list[str]:
    """v2.133 THE CHECK BEFORE THE PALACE: fits the cap, names its own subject, one claim."""

    problems = []
    if cl100k_token_count(body) > memory_max_tokens:
        problems.append(TOO_LONG)
    opener = re.match(r"\W*(\w+)", body)
    if opener is None or opener.group(1).lower() in _BARE_PRONOUNS:
        problems.append(
            "this memory does not name its own subject; begin it with the thing it is about"
        )
    if len(_LIST_ITEM.findall(body)) > 1:
        problems.append("this memory lists several claims; give each claim its own memory")
    if _SECRET.search(body):
        problems.append(LEAVE_SECRET_OUT)
    return problems


def _within_cap(body: str, memory_max_tokens: int) -> str:
    """The form saved when three repairs still leave a fact over the cap: its longest
    whole-word opening that fits, ended at a sentence where one closes past halfway."""

    if cl100k_token_count(body) <= memory_max_tokens:
        return body
    words = body.split()
    low, high = 1, len(words)
    while low < high:
        middle = (low + high + 1) // 2
        if cl100k_token_count(" ".join(words[:middle]) + "\u2026") <= memory_max_tokens:
            low = middle
        else:
            high = middle - 1
    opening = " ".join(words[:low])
    sentence_end = max(opening.rfind(". "), opening.rfind("; "))
    if sentence_end > len(opening) // 2:
        return opening[: sentence_end + 1]
    return opening + "\u2026"


def _with_sources(piece: Any, parent: Any) -> Any:
    """A repaired piece keeps the messages its parent fact was drawn from."""

    if getattr(piece, "source_message_ids", None) == [] and getattr(
        parent, "source_message_ids", None
    ):
        return piece.model_copy(update={"source_message_ids": list(parent.source_message_ids)})
    return piece


class RepairFailed(ValueError):
    """A model returned unusable replacements for a fact."""


FACT_REPAIR = (
    ". First check whether this is one claim or several. For one "
    "claim, SHORTEN it to one memory, keeping its meaning and qualifiers "
    "and removing repetition. Reuse the original wording of schedules, "
    "quantities, conditions and exceptions. SPLIT only for multiple "
    "independently changeable claims; a duty's schedule, steps and "
    "exceptions stay together. Return the "
    "memories that replace it, each standing alone:\n"
)


async def checked_facts(facts, limit, repair, instruction=FACT_REPAIR):
    checked: list[Any] = []
    for fact in facts:
        pieces = [fact]
        for _ in range(3):
            if not any(fact_problems(piece.body, limit) for piece in pieces):
                break
            repaired: list[Any] = []
            for piece in pieces:
                problems = fact_problems(piece.body, limit)
                if not problems:
                    repaired.append(piece)
                    continue
                try:
                    replacements = await repair(
                        "; ".join(problems).capitalize()
                        + instruction
                        + piece.model_dump_json(exclude={"source_message_ids"}),
                    )
                except RepairFailed:
                    repaired.append(piece)
                    continue
                replacements = [_with_sources(item, piece) for item in replacements]
                # A fact that was only a secret is withdrawn; any other is never dropped.
                if replacements or LEAVE_SECRET_OUT not in problems:
                    repaired.extend(replacements or [piece])
            pieces = repaired
        checked.extend(
            piece.model_copy(
                update={"body": _within_cap(redact_secrets(piece.body.strip()), limit)}
            )
            for piece in pieces
        )
    return checked


def verdict_prompt(candidate, neighbors):
    return f"Candidate: {candidate.model_dump_json()}\nNeighbors: {neighbors!r}"


def checked_verdict(output, neighbors):
    output = output.model_copy(update={"target_ids": list(dict.fromkeys(output.target_ids))})
    allowed = {UUID(item["memory_id"]) for item in neighbors}
    if any(target not in allowed for target in output.target_ids) or (
        output.verdict == "new"
    ) == bool(output.target_ids):
        # WALL Palace writes / ADR-022: affect only fetched candidates. INCIDENT M3EX-22:
        # an unusable verdict is the owner's new card, never a failed archive.
        return ExtractionVerdictDraft(verdict="new", target_ids=[])
    return output
