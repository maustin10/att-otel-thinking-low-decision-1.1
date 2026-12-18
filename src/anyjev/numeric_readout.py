"""Prefix-free bracketed numeric prompts for the experimental v0.5 readout.

The rendered prompt ends inside an assistant message with ``Best answer: [``.
Candidate ``k`` is then the known teacher-forced suffix ``k]``.  Keeping the
state/question boundary explicit lets a backend reuse one long state KV cache
while it evaluates runtime-defined questions and their candidate suffixes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from anyjev.question import Question
from anyjev.readout import SPLIT_SENTINEL

DEFAULT_NUMERIC_SYSTEM = (
    "You are a decision function. You will be given a state, one question, "
    "and numbered options. Select the single best option."
)


@dataclass(frozen=True)
class NumericPromptSpec:
    system: str
    user: str
    split: int
    assistant_prefill: str = "Best answer: ["


def candidate_suffixes(count: int) -> list[str]:
    """Return the prefix-free answer suffixes appended after the opening bracket."""

    if count < 2:
        raise ValueError("numeric readout needs at least two candidates")
    return [f"{index}]" for index in range(1, count + 1)]


def build_numeric_prompt(
    state_text: str,
    question: Question,
    permutation: Sequence[int],
    system: str = DEFAULT_NUMERIC_SYSTEM,
) -> NumericPromptSpec:
    """Build the LLM2Jev-style prompt for one displayed option ordering."""

    if sorted(int(index) for index in permutation) != list(range(question.k)):
        raise ValueError("permutation must contain every option index exactly once")
    state_prefix = "\n".join(["State:", state_text if state_text else "(empty)", ""]) + "\n"
    suffix = [f"Question: {question.text}", "Options:"]
    for position, option_index in enumerate(permutation, 1):
        suffix.append(f"[{position}] {question.options[int(option_index)]}")
    suffix.append("Select one option. Answer only with its bracketed numeric identifier.")
    return NumericPromptSpec(
        system=system,
        user=state_prefix + "\n".join(suffix),
        split=len(state_prefix),
    )


def _render(tokenizer, spec: NumericPromptSpec) -> str:
    messages = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
        {"role": "assistant", "content": spec.assistant_prefill},
    ]
    if not getattr(tokenizer, "chat_template", None):
        return f"{spec.system}\n\n{spec.user}\n{spec.assistant_prefill}"
    kwargs = {"tokenize": False, "continue_final_message": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def render_numeric_chat(tokenizer, spec: NumericPromptSpec) -> str:
    """Render a prompt whose final characters are the assistant answer prefix."""

    rendered = _render(tokenizer, spec)
    if not rendered.endswith(spec.assistant_prefill):
        raise ValueError("chat template did not preserve the numeric assistant prefill")
    return rendered


def render_numeric_chat_parts(tokenizer, spec: NumericPromptSpec) -> tuple[str, str]:
    """Return ``(shared_state_prefix, question_and_answer_prefix)`` exactly."""

    marked = NumericPromptSpec(
        system=spec.system,
        user=spec.user[: spec.split] + SPLIT_SENTINEL + spec.user[spec.split :],
        split=spec.split,
        assistant_prefill=spec.assistant_prefill,
    )
    rendered = _render(tokenizer, marked)
    if rendered.count(SPLIT_SENTINEL) != 1:
        whole = render_numeric_chat(tokenizer, spec)
        return whole, ""
    prefix, suffix = rendered.split(SPLIT_SENTINEL)
    if not suffix.endswith(spec.assistant_prefill):
        raise ValueError("numeric prompt suffix lost the assistant prefill")
    return prefix, suffix
