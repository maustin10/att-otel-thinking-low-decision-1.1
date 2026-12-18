"""Training-free bracketed numeric decision readout used by AskATT v0.5."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from anyjev.calibrate.permute import cyclic_shifts, flip_rate_across_perms, marginalize
from anyjev.calibrate.stopping import log_margin
from anyjev.numeric_readout import (
    DEFAULT_NUMERIC_SYSTEM,
    build_numeric_prompt,
    candidate_suffixes,
    render_numeric_chat_parts,
)
from anyjev.question import Question
from anyjev.result import Decision, DecisionSet
from anyjev.state import render_state


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, dtype=np.float64)
    shifted = shifted - shifted.max()
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


class NumericSuffixDecider:
    """Score known ``1]``/``2]``/... suffixes from shared prompt KV state.

    The class deliberately implements the frozen L0 inference subset used by
    the v0.5 experiment.  It retains v0.3's cyclic option marginalization and
    adaptive reverse ordering for Noul questions, but changes the answer
    interface from single-token labels to bracketed numeric sequences.
    """

    def __init__(
        self,
        backend,
        *,
        level: str = "L0",
        prior: str = "none",
        shared_prefix: str | bool = True,
        max_permutations: int | None = None,
        combine: str = "logmean",
        canonical_order: bool = False,
        adaptive_noul: bool = True,
        adaptive_noul_margin: float = 4.0,
        system: str = DEFAULT_NUMERIC_SYSTEM,
        **_: Any,
    ) -> None:
        if level not in {"raw", "L0"}:
            raise ValueError("numeric suffix readout currently supports raw or L0")
        if prior != "none":
            raise ValueError("numeric suffix readout currently requires prior='none'")
        if shared_prefix is False:
            raise ValueError("numeric suffix readout requires shared_prefix")
        if not hasattr(backend, "score_numeric_shared"):
            raise ValueError("backend does not implement score_numeric_shared")
        if adaptive_noul_margin < 0:
            raise ValueError("adaptive_noul_margin must be non-negative")
        self.backend = backend
        self.level = level
        self.prior = prior
        self.shared_prefix = shared_prefix
        self.max_permutations = max_permutations
        self.combine = combine
        self.canonical_order = canonical_order
        self.adaptive_noul = adaptive_noul
        self.adaptive_noul_margin = float(adaptive_noul_margin)
        self.system = system
        self.stats = {
            "backend_calls": 0,
            "shared_groups": 0,
            "shared_prompts": 0,
            "numeric_candidates": 0,
            "adaptive_items": 0,
            "adaptive_shifts_total": 0,
            "adaptive_noul_items": 0,
            "adaptive_noul_reversed": 0,
        }

    def _permutations(self, question: Question) -> list[list[int]]:
        if self.level == "raw" or question.ordered:
            return [list(range(question.k))]
        if question.kind == "noul":
            return [[0, 1], [1, 0]]
        shifts = cyclic_shifts(question.k, self.max_permutations)
        if not self.canonical_order:
            return shifts
        canonical = sorted(range(question.k), key=lambda index: (str(question.options[index]), index))
        return [[canonical[index] for index in permutation] for permutation in shifts]

    def _groups(self, state: str, rows: Sequence[tuple[int, Question, list[int]]]):
        groups = []
        for _, question, permutation in rows:
            prompt = build_numeric_prompt(state, question, permutation, self.system)
            prefix, suffix = render_numeric_chat_parts(self.backend.tokenizer, prompt)
            if not suffix:
                raise ValueError("chat template cannot expose a shared numeric state prefix")
            groups.append((prefix, suffix, candidate_suffixes(question.k)))
        return groups

    def _score_rows(
        self, state: str, rows: Sequence[tuple[int, Question, list[int]]]
    ) -> list[np.ndarray]:
        if not rows:
            return []
        groups = self._groups(state, rows)
        self.stats["backend_calls"] += 1
        self.stats["shared_groups"] += 1
        self.stats["shared_prompts"] += len(groups)
        self.stats["numeric_candidates"] += sum(len(group[2]) for group in groups)
        return [np.asarray(values, dtype=np.float64) for values in self.backend.score_numeric_shared(groups)]

    def decide(
        self,
        state: Any,
        questions: Sequence[Question],
        level: str | None = None,
        require: str | None = None,
    ) -> DecisionSet:
        requested_level = level or self.level
        if requested_level != self.level:
            raise ValueError("numeric decider level is fixed when constructed")
        state_text = render_state(state)
        rows: list[tuple[int, Question, list[int]]] = []
        plans: dict[int, list[list[int]]] = {}
        for question_index, question in enumerate(questions):
            permutations = self._permutations(question)
            plans[question_index] = permutations
            if self.adaptive_noul and requested_level == "L0" and question.kind == "noul":
                rows.append((question_index, question, permutations[0]))
            else:
                rows.extend((question_index, question, permutation) for permutation in permutations)

        first_scores = self._score_rows(state_text, rows)
        score_rows: dict[int, list[np.ndarray]] = {index: [] for index in range(len(questions))}
        used_permutations: dict[int, list[list[int]]] = {index: [] for index in range(len(questions))}
        reverse_rows: list[tuple[int, Question, list[int]]] = []
        adaptive_questions = 0
        for row, scores in zip(rows, first_scores, strict=True):
            question_index, question, permutation = row
            score_rows[question_index].append(scores)
            used_permutations[question_index].append(permutation)
            if self.adaptive_noul and requested_level == "L0" and question.kind == "noul":
                adaptive_questions += 1
                if log_margin(_softmax(scores)) < self.adaptive_noul_margin:
                    reverse_rows.append((question_index, question, plans[question_index][1]))

        reverse_scores = self._score_rows(state_text, reverse_rows)
        for row, scores in zip(reverse_rows, reverse_scores, strict=True):
            question_index, _, permutation = row
            score_rows[question_index].append(scores)
            used_permutations[question_index].append(permutation)

        reverse_indices = {row[0] for row in reverse_rows}
        decisions: list[Decision] = []
        for question_index, question in enumerate(questions):
            permutations = used_permutations[question_index]
            raw_matrix = np.stack([_softmax(scores) for scores in score_rows[question_index]])
            probabilities = marginalize(raw_matrix, permutations, self.combine)
            raw_probabilities = marginalize(raw_matrix[:1], permutations[:1])
            diagnostics = {
                "readout": "numeric_suffix",
                "answer_mass": 1.0,
                "raw_probs": raw_probabilities,
                "permutations": len(permutations),
                "perms": permutations,
                "p_pos_raw": raw_matrix,
                "shifts_used": len(permutations),
                "adaptive": question_index in reverse_indices or (
                    self.adaptive_noul and question.kind == "noul"
                ),
                "adaptive_noul": self.adaptive_noul and question.kind == "noul",
                "stop_threshold": self.adaptive_noul_margin,
                "stop_stat": "logit",
                "prior_method": "none",
                "prior_strength": 0.0,
                "prior": None,
                "cf_prior": None,
                "batch_prior": None,
                "order_flip_raw": flip_rate_across_perms(raw_matrix, permutations),
                "order_flip_l0": flip_rate_across_perms(raw_matrix, permutations),
                "l0_probs": probabilities,
                "candidate_suffixes": candidate_suffixes(question.k),
            }
            decisions.append(Decision(question, np.asarray(probabilities), requested_level, diagnostics))

        self.stats["adaptive_items"] += adaptive_questions
        self.stats["adaptive_shifts_total"] += adaptive_questions + len(reverse_rows)
        self.stats["adaptive_noul_items"] += adaptive_questions
        self.stats["adaptive_noul_reversed"] += len(reverse_rows)
        result = DecisionSet(decisions, requested_level)
        return result.require(require) if require else result
