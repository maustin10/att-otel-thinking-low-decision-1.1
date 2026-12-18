"""Translate the TypeSafe/Jev wire format to AnyJev typed questions."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from typing import Any

from .engine import DecisionEngine, EngineDecision, EngineQuestion
from .instructions import apply_general_instruction as _apply_general_instruction

MAX_QUESTIONS = 64
MAX_CHOICE_OPTIONS = 26
MAX_SCORE_LEVELS = 10
MAX_NUMERIC_OPTIONS = 999
MAX_STATE_CHARS = 100_000
MAX_INSTRUCTION_CHARS = 20_000
MAX_ID_CHARS = 200


class RequestValidationError(ValueError):
    """Raised when a request does not satisfy the supported System One shape."""


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _confidence(probabilities: Iterable[float]) -> float:
    values = list(probabilities)
    if not values:
        return 0.0
    return max(values)


def _rounded_distribution(labels: list[str], probabilities: list[float]) -> dict[str, float]:
    if len(labels) != len(probabilities):
        raise RuntimeError("Decision probability count does not match the option count")
    total = sum(probabilities)
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError("Decision probabilities do not form a positive finite distribution")
    normalized = [max(0.0, float(value)) / total for value in probabilities]
    distribution = {
        label: round(value, 12) for label, value in zip(labels, normalized, strict=True)
    }
    winner = labels[max(range(len(normalized)), key=normalized.__getitem__)]
    distribution[winner] = round(
        distribution[winner] + (1.0 - sum(distribution.values())), 12
    )
    return distribution


class AskATTSystem1Service:
    """Jev-compatible service backed by frozen Gemma 4 + AskATT."""

    def __init__(self, engine: DecisionEngine) -> None:
        self.engine = engine

    def _validate_and_compile(
        self, payload: dict[str, Any], *, numeric_readout: bool = False
    ) -> tuple[str, list[EngineQuestion], dict[str, dict[str, Any]]]:
        if not isinstance(payload, dict):
            raise RequestValidationError("Request body must be a JSON object")
        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            raise RequestValidationError("model must be a non-empty string")
        if "state" not in payload:
            raise RequestValidationError("Missing required field: state")
        if not isinstance(payload["state"], (str, dict, list)):
            raise RequestValidationError("state must be a string, object, or array")
        state_value = payload["state"]
        state = _as_text(state_value)
        canonical_state = json.dumps(state_value, ensure_ascii=False, sort_keys=True)
        state_chars = len(canonical_state)
        state_words = len(canonical_state.split())
        if len(state) > MAX_STATE_CHARS:
            raise RequestValidationError(
                f"state exceeds the {MAX_STATE_CHARS}-character compatibility limit"
            )
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise RequestValidationError("questions must be a non-empty object")
        if len(questions) > MAX_QUESTIONS:
            raise RequestValidationError(
                f"questions contains {len(questions)} entries; maximum is {MAX_QUESTIONS}"
            )

        compiled: list[EngineQuestion] = []
        validated: dict[str, dict[str, Any]] = {}
        for question_id, question in questions.items():
            if not isinstance(question_id, str) or not question_id:
                raise RequestValidationError("Every question id must be a non-empty string")
            if len(question_id) > MAX_ID_CHARS:
                raise RequestValidationError(
                    f"question id {question_id!r} exceeds {MAX_ID_CHARS} characters"
                )
            if not isinstance(question, dict):
                raise RequestValidationError(f"question {question_id!r} must be an object")
            kind = question.get("type")
            if kind not in {"noul", "choice", "score"}:
                raise RequestValidationError(
                    f"question {question_id!r}: supported types are noul, choice, and score"
                )
            instructions_value = question.get("instructions")
            if not isinstance(instructions_value, (str, dict, list)):
                raise RequestValidationError(
                    f"question {question_id!r}: instructions must be text, an object, or an array"
                )
            instructions = _as_text(instructions_value)
            instructions = _apply_general_instruction(instructions)
            instruction_chars = len(
                json.dumps(instructions_value, ensure_ascii=False, sort_keys=True)
            )
            if len(instructions) > MAX_INSTRUCTION_CHARS:
                raise RequestValidationError(
                    f"question {question_id!r}: instructions exceed {MAX_INSTRUCTION_CHARS} characters"
                )
            criteria = question.get("criteria")
            text = instructions
            if criteria is not None:
                text += "\nAllowed answers and rubric: " + json.dumps(
                    criteria, ensure_ascii=False
                )

            if kind == "noul":
                if criteria is not None and not isinstance(criteria, dict):
                    raise RequestValidationError(
                        f"question {question_id!r}: Noul criteria must be an object"
                    )
                options = ("Yes", "No")
            elif kind == "choice":
                if not isinstance(criteria, dict) or len(criteria) < 2:
                    raise RequestValidationError(
                        f"question {question_id!r}: Choice criteria must contain at least two options"
                    )
                option_limit = MAX_NUMERIC_OPTIONS if numeric_readout else MAX_CHOICE_OPTIONS
                if len(criteria) > option_limit:
                    raise RequestValidationError(
                        f"question {question_id!r}: Choice accepts at most {option_limit} options"
                    )
                if any(not isinstance(option, str) or not option for option in criteria):
                    raise RequestValidationError(
                        f"question {question_id!r}: option ids must be non-empty strings"
                    )
                options = tuple(criteria)
            else:
                level_limit = MAX_NUMERIC_OPTIONS if numeric_readout else MAX_SCORE_LEVELS
                if not isinstance(criteria, list) or not 2 <= len(criteria) <= level_limit:
                    raise RequestValidationError(
                        f"question {question_id!r}: Score criteria must contain 2 to {level_limit} levels"
                    )
                if any(not isinstance(level, (str, dict, list)) for level in criteria):
                    raise RequestValidationError(
                        f"question {question_id!r}: Score levels must be text, objects, or arrays"
                    )
                options = tuple(_as_text(level) for level in criteria)
            compiled.append(
                EngineQuestion(
                    question_id,
                    kind,
                    text,
                    options,
                    state_chars=state_chars,
                    state_words=state_words,
                    instruction_chars=instruction_chars,
                    option_descriptions=(
                        tuple(_as_text(criteria[option]) for option in options)
                        if kind == "choice"
                        else tuple(options)
                    ),
                )
            )
            validated[question_id] = question
        return state, compiled, validated

    def evaluate(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        model_value = payload.get("model") if isinstance(payload, dict) else None
        requested_model = model_value.strip().lower() if isinstance(model_value, str) else ""
        version = next(
            (
                candidate
                for candidate in ("0.8", "0.7", "0.6", "0.5", "0.4", "0.3", "0.2", "0.1")
                if requested_model.endswith(f"v{candidate}")
            ),
            "0.3",
        )
        state, questions, originals = self._validate_and_compile(
            payload, numeric_readout=version == "0.5"
        )
        decisions, metadata = self.engine.decide(state, questions, version=version)
        by_id = {decision.question_id: decision for decision in decisions}
        if set(by_id) != set(originals):
            raise RuntimeError("Decision engine returned a different question set")

        answers: dict[str, dict[str, Any]] = {}
        for question in questions:
            decision: EngineDecision = by_id[question.question_id]
            probabilities = list(decision.probabilities)
            if question.kind == "noul":
                answers[question.question_id] = {
                    "type": "noul",
                    "noul": round(probabilities[0], 12),
                    "level": decision.level,
                }
                continue
            if question.kind == "choice":
                labels = list(question.options)
                distribution = _rounded_distribution(labels, probabilities)
                winner = max(labels, key=distribution.__getitem__)
                answers[question.question_id] = {
                    "type": "choice",
                    "choice": winner,
                    "probabilities": distribution,
                    "confidence": round(_confidence(distribution.values()), 12),
                    "level": decision.level,
                }
                continue
            labels = [str(index) for index in range(len(question.options))]
            distribution = _rounded_distribution(labels, probabilities)
            expected = sum(index * distribution[str(index)] for index in range(len(labels)))
            answers[question.question_id] = {
                "type": "score",
                "score": round(expected, 12),
                "legend": originals[question.question_id]["criteria"],
                "probabilities": distribution,
                "confidence": round(_confidence(distribution.values()), 12),
                "level": decision.level,
            }

        response = {
            "model": self.engine.model_name,
            "answers": answers,
            "usage": {
                "input_tokens": metadata["input_tokens"],
                "output_tokens": metadata["output_tokens"],
            },
            "askatt": {
                "version": version,
                "backend": metadata["backend"],
                "level": metadata["level"],
                "prior": metadata["prior"],
                "shared_prefix": metadata["shared_prefix"],
                "prefill_input_tokens": metadata["prefill_input_tokens"],
                "prompt_evaluations": metadata["prompt_evaluations"],
                "adaptive_noul": metadata.get("adaptive_noul", False),
                "adaptive_noul_margin": metadata.get("adaptive_noul_margin"),
                "max_permutations": metadata.get("max_permutations"),
                "shift_order": metadata.get("shift_order"),
                "general_instruction": os.environ.get(
                    "ASKATT_GENERAL_INSTRUCTION", "none"
                ),
                "instruction_mode": os.environ.get(
                    "ASKATT_INSTRUCTION_MODE", "prefix"
                ),
                "auto_suffix_batching": metadata.get("auto_suffix_batching", False),
                "readout": metadata.get("readout", "anyjev_labels"),
                "otel_arm": metadata.get("otel_arm", "A0"),
                "evidence_verification_questions": metadata.get(
                    "evidence_verification_questions", 0
                ),
                "branch_cache_budget_bytes": metadata.get(
                    "branch_cache_budget_bytes"
                ),
                "anyjev_stats": metadata.get("anyjev_stats", {}),
                "backend_profile": metadata.get("backend_profile", {}),
                "cascade": metadata.get("cascade"),
            },
        }
        return response, metadata
