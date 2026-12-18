"""General instruction prefixes/suffixes applied to every question.

A DSPy-style search over *task-agnostic* instructions. The registry below is
deliberately written from general classification principles BEFORE looking at
which JevBench items fail -- an instruction reverse-engineered from the 29
failures would be benchmark fitting, which is exactly what we are trying to
avoid.

IMPORTANT STRUCTURAL CONSTRAINT. The engine reads answer-token probabilities and
emits ZERO output tokens. Instructions that ask the model to reason, deliberate,
or "think step by step" are therefore structurally inert here -- there is no
generation in which reasoning could occur. Only instructions that shift the
prior over the answer tokens can do anything at all. Candidates are chosen with
that in mind.

Selected via ASKATT_GENERAL_INSTRUCTION (a registry key, or `raw:<text>`) and
ASKATT_INSTRUCTION_MODE ("prefix" or "suffix"). Default is "none", so shipped
behaviour is unchanged.
"""
from __future__ import annotations

import os

#: Task-agnostic instruction candidates. Keys are stable arm names.
INSTRUCTIONS: dict[str, str] = {
    # Control. Must be byte-identical to shipped behaviour.
    "none": "",

    # --- evidence discipline -------------------------------------------------
    # Classic extractive-QA grounding. Targets hallucinated premises, a failure
    # mode of every zero-shot classifier, not of JevBench specifically.
    "evidence_only": (
        "Decide using only facts stated explicitly in the text above. "
        "Do not rely on world knowledge or assumptions beyond it."
    ),

    # --- careful option comparison ------------------------------------------
    # Forces each option to be weighed rather than the first plausible one
    # taken. General multiple-choice principle.
    "compare_all": (
        "Consider every allowed answer against the evidence before deciding."
    ),

    # Near-tie discrimination. General: applies whenever options are similar.
    "discriminate": (
        "When two answers look similar, decide by the specific detail that "
        "distinguishes them."
    ),

    # --- linguistic structure -----------------------------------------------
    # Negation/exception handling is a documented weakness of LLM classifiers
    # across tasks (sentiment, NLI, policy).
    "negation_aware": (
        "Attend to negations, exceptions and qualifiers such as 'not', "
        "'unless', 'except' and 'only if'."
    ),

    # --- quantitative precision ---------------------------------------------
    # General for any task with numbers or dates.
    "numeric_care": (
        "Compare quantities, dates and amounts exactly rather than "
        "approximately."
    ),

    # --- position-bias mitigation via prompt (vs via rotation) ---------------
    # Tests whether stating the invariance achieves what rotation achieves
    # mechanically. A genuinely interesting comparison.
    "order_irrelevant": (
        "The order in which the allowed answers are listed carries no "
        "information."
    ),

    # --- literalism / question fidelity -------------------------------------
    # Targets answering an adjacent question instead of the asked one.
    "answer_asked": (
        "Answer exactly the question asked, not a related or broader question."
    ),

    # --- evidential vs plausible -------------------------------------------
    # Targets fluency/plausibility bias, a general LLM classifier failure.
    "evidence_over_plausible": (
        "Choose the answer best supported by the evidence, not the one that "
        "sounds most plausible."
    ),

    # --- combinations of the above ------------------------------------------
    "evidence_plus_compare": (
        "Decide using only facts stated explicitly in the text above. "
        "Consider every allowed answer against the evidence before deciding."
    ),
    "full_stack": (
        "Decide using only facts stated explicitly in the text above. "
        "Attend to negations, exceptions and qualifiers. Compare quantities "
        "and dates exactly. Consider every allowed answer before deciding."
    ),
}


def resolve(name: str | None) -> str:
    """Resolve a registry key (or `raw:<text>`) to instruction text."""
    if not name:
        return ""
    name = name.strip()
    if name.startswith("raw:"):
        return name[4:].strip()
    if name not in INSTRUCTIONS:
        raise ValueError(
            f"unknown ASKATT_GENERAL_INSTRUCTION {name!r}; "
            f"known: {sorted(INSTRUCTIONS)}"
        )
    return INSTRUCTIONS[name]


def apply_general_instruction(
    instructions: str,
    *,
    name: str | None = None,
    mode: str | None = None,
) -> str:
    """Prepend/append a general instruction to one question's instructions.

    Reads ASKATT_GENERAL_INSTRUCTION / ASKATT_INSTRUCTION_MODE when the
    arguments are omitted. Returns `instructions` unchanged when no general
    instruction is configured, so the default path is byte-identical.
    """
    if name is None:
        name = os.environ.get("ASKATT_GENERAL_INSTRUCTION", "none")
    text = resolve(name)
    if not text:
        return instructions

    if mode is None:
        mode = os.environ.get("ASKATT_INSTRUCTION_MODE", "prefix")
    mode = mode.strip().lower()
    if mode == "prefix":
        return f"{text}\n{instructions}"
    if mode == "suffix":
        return f"{instructions}\n{text}"
    raise ValueError("ASKATT_INSTRUCTION_MODE must be 'prefix' or 'suffix'")
