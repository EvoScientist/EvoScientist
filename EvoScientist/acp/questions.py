"""``ask_user`` questions as an ACP form, and the form's answer as the resume."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from acp.schema import ElicitationSchema, ElicitationStringPropertySchema

# The free-text choice; worded so no supplied choice can be it.
OTHER = "Other (type below)"
CANCELLED: dict[str, Any] = {"status": "cancelled"}


def _key(index: int) -> str:
    return f"q{index + 1}"


def _other_key(index: int) -> str:
    return f"q{index + 1}_other"


def _choices(question: Mapping[str, Any]) -> list[str]:
    return [
        str(c.get("value", c) if isinstance(c, Mapping) else c)
        for c in question.get("choices") or []
    ]


def _required(question: Mapping[str, Any]) -> bool:
    return question.get("required", True) is not False


def _multiple_choice(question: Mapping[str, Any]) -> bool:
    return question.get("type", "text") == "multiple_choice"


def questions_text(event: Mapping[str, Any]) -> str:
    """The questions as a message, for an editor without forms."""
    lines = ["The agent has questions. Answer them in your next message:", ""]
    for i, question in enumerate(event.get("questions") or [], 1):
        line = f"{i}. {question.get('question', '')}"
        if choices := _choices(question):
            line += f" ({' / '.join(choices)})"
        lines.append(line)
    return "\n".join(lines)


def form_schema(questions: list[Mapping[str, Any]]) -> ElicitationSchema:
    """One field per question. A multiple-choice question lists its choices
    and "Other", then a text field for the "Other" answer."""
    properties: dict[str, ElicitationStringPropertySchema] = {}
    required: list[str] = []
    for i, question in enumerate(questions):
        title = str(question.get("question") or f"Question {i + 1}")
        if _multiple_choice(question):
            properties[_key(i)] = ElicitationStringPropertySchema(
                type="string", title=title, enum=[*_choices(question), OTHER]
            )
            properties[_other_key(i)] = ElicitationStringPropertySchema(
                type="string",
                title="Your answer, if you picked Other",
            )
        else:
            properties[_key(i)] = ElicitationStringPropertySchema(
                type="string", title=title
            )
        if _required(question):
            required.append(_key(i))
    return ElicitationSchema(type="object", properties=properties, required=required)


def form_answers(
    questions: list[Mapping[str, Any]], content: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The ``ask_user`` resume for a submitted form: one answer per question,
    or cancelled when a required one is empty."""
    content = content or {}
    answers: list[str] = []
    for i, question in enumerate(questions):
        answer = str(content.get(_key(i)) or "").strip()
        if _multiple_choice(question) and answer == OTHER:
            answer = str(content.get(_other_key(i)) or "").strip()
        if not answer and _required(question):
            return dict(CANCELLED)
        answers.append(answer)
    return {"answers": answers, "status": "answered"}
