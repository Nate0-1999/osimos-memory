"""A shipped prompt and its editable prose. Protocol and run data belong to the caller."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256

from pydantic import BaseModel, Field


class PromptEdit(BaseModel):
    text: str | None
    base_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Prompt:
    id: str
    agent: str
    name: str
    template: str
    # start/stop delimit the editable passage in the original literal.
    start: str = ""
    stop: str = ""
    locked: tuple[str, ...] = ()
    fixed: bool = False
    required: tuple[str, ...] = ()
    context: str = ""
    extra_guidance: bool = False

    @property
    def digest(self):
        return sha256(self.template.encode("utf-8")).hexdigest()

    def parts(self):
        if self.extra_guidance:
            return "", "", self.template
        start = self.template.index(self.start)
        end = self.template.index(self.stop, start) if self.stop else len(self.template)
        passage = self.template[start:end]
        for clause in self.locked:
            passage = passage.replace(clause, "", 1)
        return self.template[:start], passage, self.template[end:]

    def validate(self, text):
        if self.fixed:
            raise ValueError(f"{self.name} is fixed.")
        if text is None:
            return
        if not text.strip():
            raise ValueError(f"{self.name} cannot be blank.")
        if len(text) > 16_384:
            raise ValueError(f"{self.name} must be at most 16,384 characters.")
        for slot in self.required:
            if slot not in text:
                raise ValueError(f"{self.name} must contain {slot}.")

    def render(self, edits: Mapping):
        entry = edits.get(self.id)
        if self.fixed or entry is None:
            return self.template
        before, original, after = self.parts()
        value = entry["text"]
        if value == original:
            return self.template
        if self.locked:
            value = " ".join([value.rstrip(), *(s.strip() for s in self.locked)])
        if self.extra_guidance:
            return value.rstrip() + "\n" + self.template
        # Callers can append a validation error or prepend a workflow outside this template.
        passage = self.template[len(before) : len(self.template) - len(after)]
        if passage[:1].isspace() and not value[:1].isspace():
            value = passage[: len(passage) - len(passage.lstrip())] + value
        if passage[-1:].isspace() and not value[-1:].isspace():
            value += passage[len(passage.rstrip()) :]
        return before + value + after

    def describe(self, edits):
        before, original, after = self.parts()
        entry = edits.get(self.id)
        changes = []
        if entry:
            saved, shipped = (
                re.findall(r"\s+|[^\s]+", s) for s in (self.render(edits), self.template)
            )
            for tag, a, b, c, d in SequenceMatcher(None, saved, shipped).get_opcodes():
                if tag in {"delete", "replace"}:
                    changes.append(["removed", "".join(saved[a:b])])
                if tag in {"insert", "replace"}:
                    changes.append(["added", "".join(shipped[c:d])])
                if tag == "equal":
                    changes.append(["same", "".join(saved[a:b])])
        return {
            "diff": changes,
            "required": self.required,
            "template": self.template,
            "id": self.id,
            "agent": self.agent,
            "name": self.name,
            "editable": not self.fixed,
            "default": original,
            "text": entry["text"] if entry else original,
            "base_hash": self.digest,
            "edited": entry is not None,
            "newer_default": bool(entry and entry["base_hash"] != self.digest),
            "fixed_text": "\n".join(
                part for part in (before, *self.locked, after, self.context) if part
            ),
        }
