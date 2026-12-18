"""Portable runtime for the frozen generic cascade utility router."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

QUESTION_TYPES = ("noul", "choice", "score")
V1_BASE_FEATURES = (
    "log1p_option_count",
    "log1p_state_chars",
    "log1p_state_words",
    "log1p_instruction_chars",
    "student_max_probability",
    "student_second_probability",
    "student_top_two_margin",
    "student_normalized_entropy",
)
V2_DIAGNOSTIC_FEATURES = (
    "log_answer_mass",
    "log1p_permutations",
    "student_diagnostic_order_flip_raw",
    "student_diagnostic_order_flip_l0",
    "student_diagnostic_raw_l0_tvd",
    "student_diagnostic_raw_max_probability",
    "student_diagnostic_raw_top_two_margin",
    "student_diagnostic_permutation_std_mean",
    "student_diagnostic_permutation_std_max",
)


def feature_names(version: str = "v1") -> list[str]:
    if version not in {"v1", "v2"}:
        raise ValueError("Router feature version must be v1 or v2")
    names = [f"question_type={kind}" for kind in QUESTION_TYPES]
    names.extend(V1_BASE_FEATURES)
    if version == "v2":
        names.extend(V2_DIAGNOSTIC_FEATURES)
    for kind in QUESTION_TYPES:
        names.extend(
            [
                f"question_type={kind}*student_top_two_margin",
                f"question_type={kind}*student_normalized_entropy",
                f"question_type={kind}*student_max_probability",
            ]
        )
    return names


def feature_value_map(row: dict[str, Any]) -> dict[str, float]:
    type_flags = [float(row["question_type"] == kind) for kind in QUESTION_TYPES]
    values = {
        **{f"question_type={kind}": flag for kind, flag in zip(QUESTION_TYPES, type_flags, strict=True)},
        "log1p_option_count": math.log1p(float(row["option_count"])),
        "log1p_state_chars": math.log1p(float(row["state_chars"])),
        "log1p_state_words": math.log1p(float(row["state_words"])),
        "log1p_instruction_chars": math.log1p(float(row["instruction_chars"])),
        "student_max_probability": float(row["student_max_probability"]),
        "student_second_probability": float(row["student_second_probability"]),
        "student_top_two_margin": float(row["student_top_two_margin"]),
        "student_normalized_entropy": float(row["student_normalized_entropy"]),
        "log_answer_mass": math.log(
            max(float(row.get("student_diagnostic_answer_mass", 1.0)), 1e-12)
        ),
        "log1p_permutations": math.log1p(
            float(row.get("student_diagnostic_permutations", 1.0))
        ),
    }
    for name in V2_DIAGNOSTIC_FEATURES[2:]:
        values[name] = float(row.get(name, 0.0))
    for kind, flag in zip(QUESTION_TYPES, type_flags, strict=True):
        values[f"question_type={kind}*student_top_two_margin"] = flag * float(
            row["student_top_two_margin"]
        )
        values[f"question_type={kind}*student_normalized_entropy"] = flag * float(
            row["student_normalized_entropy"]
        )
        values[f"question_type={kind}*student_max_probability"] = flag * float(
            row["student_max_probability"]
        )
    return values


def feature_vector(row: dict[str, Any], schema: list[str] | tuple[str, ...] | None = None) -> list[float]:
    selected = list(schema) if schema is not None else feature_names("v1")
    values = feature_value_map(row)
    return [values[name] for name in selected]


def runtime_feature_row(
    *,
    question_type: str,
    option_count: int,
    state_chars: int,
    state_words: int,
    instruction_chars: int,
    probabilities: Sequence[float],
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, float | int | str]:
    """Build the online feature row using the frozen training-table semantics."""

    if question_type not in QUESTION_TYPES:
        raise ValueError(f"Unsupported router question type: {question_type}")
    values = [max(0.0, float(value)) for value in probabilities]
    total = sum(values)
    if not values or total <= 0 or not math.isfinite(total):
        raise ValueError("Router probabilities must have a positive finite sum")
    normalized = [value / total for value in values]
    ordered = sorted(normalized, reverse=True)
    entropy = -sum(value * math.log(value) for value in ordered if value > 0)
    normalized_entropy = entropy / math.log(len(ordered)) if len(ordered) > 1 else 0.0
    signals = diagnostics or {}
    max_probability = ordered[0]
    top_two_margin = ordered[0] - ordered[1] if len(ordered) > 1 else 1.0
    return {
        "question_type": question_type,
        "option_count": option_count,
        "state_chars": state_chars,
        "state_words": state_words,
        "instruction_chars": instruction_chars,
        "student_max_probability": max_probability,
        "student_second_probability": ordered[1] if len(ordered) > 1 else 0.0,
        "student_top_two_margin": top_two_margin,
        "student_normalized_entropy": normalized_entropy,
        "student_answer_mass": sum(ordered),
        "student_diagnostic_answer_mass": float(signals.get("answer_mass", 1.0)),
        "student_diagnostic_permutations": float(signals.get("permutations", 1.0)),
        "student_diagnostic_order_flip_raw": float(signals.get("order_flip_raw", 0.0)),
        "student_diagnostic_order_flip_l0": float(signals.get("order_flip_l0", 0.0)),
        "student_diagnostic_raw_l0_tvd": float(signals.get("raw_l0_tvd", 0.0)),
        "student_diagnostic_raw_max_probability": float(
            signals.get("raw_max_probability", max_probability)
        ),
        "student_diagnostic_raw_top_two_margin": float(
            signals.get("raw_top_two_margin", top_two_margin)
        ),
        "student_diagnostic_permutation_std_mean": float(
            signals.get("permutation_std_mean", 0.0)
        ),
        "student_diagnostic_permutation_std_max": float(
            signals.get("permutation_std_max", 0.0)
        ),
    }


@dataclass(frozen=True)
class FrozenUtilityRouter:
    name: str
    feature_schema: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    intercept: float
    coefficients: tuple[float, ...]
    threshold: float

    @classmethod
    def from_path(cls, path: Path) -> FrozenUtilityRouter:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != "askatt-generic-utility-router-v1":
            raise ValueError("Unsupported router artifact schema")
        schema = tuple(payload["feature_names"])
        supported = set(feature_names("v2"))
        unknown = set(schema) - supported
        if unknown:
            raise ValueError(f"Router feature schema has unsupported features: {sorted(unknown)}")
        preprocessing = payload["preprocessing"]
        model = payload["model"]
        router = cls(
            name=str(payload["router_name"]),
            feature_schema=schema,
            means=tuple(float(value) for value in preprocessing["means"]),
            scales=tuple(float(value) for value in preprocessing["scales"]),
            intercept=float(model["intercept"]),
            coefficients=tuple(float(value) for value in model["coefficients"]),
            threshold=float(model["threshold"]),
        )
        width = len(schema)
        if not (len(router.means) == len(router.scales) == len(router.coefficients) == width):
            raise ValueError("Router artifact vectors do not match its feature schema")
        if any(scale <= 0 or not math.isfinite(scale) for scale in router.scales):
            raise ValueError("Router artifact contains an invalid feature scale")
        return router

    def score(self, row: dict[str, Any]) -> float:
        values = feature_vector(row, self.feature_schema)
        standardized = [
            (value - mean) / scale
            for value, mean, scale in zip(values, self.means, self.scales, strict=True)
        ]
        return self.intercept + sum(
            coefficient * value
            for coefficient, value in zip(self.coefficients, standardized, strict=True)
        )

    def should_fallback(self, row: dict[str, Any]) -> bool:
        return self.score(row) > self.threshold
