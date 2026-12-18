"""Inference engines for AskATT_System1 v0.3 and the v0.4 cascade.

The production configuration is a small gateway using AnyJev's vLLM backend.
MLX and transformers backends remain available for local parity and offline runs.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .router import FrozenUtilityRouter, runtime_feature_row

#: v0.8 cyclic shifts marginalized per choice/score question.
#:
#: Chosen from the JevBench ablation in outputs/v03_reorder_ablation (n=231,
#: frozen gemma-4-26B-A4B-it-8bit). Rationale, in order of evidential strength:
#:
#:  1. Cost. K=2 averages 1,246 tokens/request vs 2,396 for K=full -- roughly
#:     half the suffix compute for accuracy that is statistically
#:     indistinguishable (87.45% vs 87.01%, a one-item difference on n=231,
#:     which is well inside sampling noise -- NOT evidence K=2 is more
#:     accurate).
#:  2. Structure. 32% of JevBench items are binary, and cyclic_shifts() caps
#:     at k, so K>2 is a guaranteed no-op on roughly a third of the suite.
#:  3. Benefit over no mitigation. K=2 vs K=1 fixed 4 items and broke 0,
#:     taking order-sensitive items from 0/6 to 4/6 correct. Zero regressions
#:     held across all three mitigated arms (693 paired comparisons).
#:
#: Measured on one checkpoint and one benchmark; position-bias magnitude varies
#: across model families, so re-run the ablation when adopting a new base model.
V08_MAX_PERMUTATIONS = 2
OTEL_ARMS = ("A0", "A4")
EVIDENCE_CLAIM_SECTIONS = (
    ("Source material:\n", "\n\nGenerated response:\n"),
    ("Table:\n", "\n\nStatement:\n"),
    ("Contract:\n", "\n\nHypothesis:\n"),
)


def _parse_max_permutations(raw: str | None) -> int | None:
    """Resolve ASKATT_MAX_PERMUTATIONS to a Decider max_permutations value.

    Unset, empty, 'full', or 'all' yields None, preserving the v0.7-and-earlier
    full-shift behavior. The v0.8 launcher explicitly sets K=2.
    """
    value = (raw or "").strip().lower()
    if not value or value in {"full", "all"}:
        return None
    try:
        parsed = int(value)
    except ValueError:
        raise ValueError(
            "ASKATT_MAX_PERMUTATIONS must be a positive integer or 'full'; "
            f"got {raw!r}"
        ) from None
    if parsed < 1:
        raise ValueError(
            "ASKATT_MAX_PERMUTATIONS must be >= 1, or 'full' to marginalize "
            f"every shift; got {raw!r}"
        )
    return parsed


@dataclass(frozen=True)
class EngineQuestion:
    question_id: str
    kind: str
    text: str
    options: tuple[str, ...]
    state_chars: int | None = None
    state_words: int | None = None
    instruction_chars: int | None = None
    option_descriptions: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _EvidencePlan:
    question: EngineQuestion
    verifier_ids: tuple[str, ...]


@dataclass(frozen=True)
class EngineDecision:
    question_id: str
    kind: str
    probabilities: tuple[float, ...]
    level: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _router_signal_diagnostics(decision: Any) -> dict[str, float]:
    """Reduce AnyJev's arrays to portable, model-agnostic router signals."""

    import numpy as np

    source = getattr(decision, "diagnostics", {}) or {}
    final = np.asarray(decision.probs, dtype=np.float64)
    raw = np.asarray(source.get("raw_probs", final), dtype=np.float64)
    raw_ordered = np.sort(raw)[::-1]
    signals = {
        "answer_mass": float(source.get("answer_mass", 1.0)),
        "permutations": float(source.get("permutations", 1)),
        "order_flip_raw": float(source.get("order_flip_raw", 0.0)),
        "order_flip_l0": float(source.get("order_flip_l0", 0.0)),
        "raw_l0_tvd": float(0.5 * np.abs(raw - final).sum()),
        "raw_max_probability": float(raw_ordered[0]),
        "raw_top_two_margin": float(
            raw_ordered[0] - raw_ordered[1] if len(raw_ordered) > 1 else 1.0
        ),
        "permutation_std_mean": 0.0,
        "permutation_std_max": 0.0,
    }
    p_pos = source.get("p_pos_raw")
    perms = source.get("perms")
    if p_pos is not None and perms:
        position_probs = np.asarray(p_pos, dtype=np.float64)
        aligned = np.zeros_like(position_probs)
        for perm_index, perm in enumerate(perms):
            for position, option_index in enumerate(perm):
                aligned[perm_index, int(option_index)] = position_probs[perm_index, position]
        deviations = aligned.std(axis=0)
        signals["permutation_std_mean"] = float(deviations.mean())
        signals["permutation_std_max"] = float(deviations.max())
    return signals


class DecisionEngine(Protocol):
    model_name: str
    backend_kind: str

    def decide(
        self,
        state: str,
        questions: Sequence[EngineQuestion],
        *,
        version: str = "0.3",
    ) -> tuple[list[EngineDecision], dict[str, Any]]:
        """Return decisions and request-scoped inference metadata."""

    def ready(self) -> tuple[bool, str]:
        """Return whether the configured model backend is ready."""


class _TrackingBackend:
    """Count logical prompt tokens without changing AnyJev's backend contract."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self.tokenizer = backend.tokenizer
        self.name = backend.name
        self.logical_input_tokens = 0
        self.prefill_input_tokens = 0
        self.prompt_evaluations = 0

    def reset_counters(self) -> None:
        self.logical_input_tokens = 0
        self.prefill_input_tokens = 0
        self.prompt_evaluations = 0

    def _tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def next_token_logprobs(self, prompts, token_ids):
        lengths = [self._tokens(prompt) for prompt in prompts]
        self.logical_input_tokens += sum(lengths)
        self.prefill_input_tokens += sum(lengths)
        self.prompt_evaluations += len(prompts)
        return self._backend.next_token_logprobs(prompts, token_ids)

    def __getattr__(self, name: str):
        if name == "score_numeric_shared":
            shared = self._backend.score_numeric_shared

            def tracked_numeric(groups):
                for prefix, question_suffix, candidates in groups:
                    prefix_tokens = self._tokens(prefix)
                    question_tokens = self._tokens(question_suffix)
                    candidate_tokens = [self._tokens(candidate) for candidate in candidates]
                    self.logical_input_tokens += sum(
                        self._tokens(prefix + question_suffix + candidate)
                        for candidate in candidates
                    )
                    self.prefill_input_tokens += (
                        prefix_tokens + question_tokens + sum(candidate_tokens)
                    )
                    self.prompt_evaluations += len(candidates)
                return shared(groups)

            return tracked_numeric
        if name == "score_shared":
            shared = self._backend.score_shared

            def tracked(groups, token_ids):
                for prefix, suffixes in groups:
                    prefix_tokens = self._tokens(prefix)
                    suffix_lengths = [self._tokens(suffix) for suffix in suffixes]
                    self.logical_input_tokens += sum(
                        self._tokens(prefix + suffix) for suffix in suffixes
                    )
                    self.prefill_input_tokens += prefix_tokens + sum(suffix_lengths)
                    self.prompt_evaluations += len(suffixes)
                return shared(groups, token_ids)

            return tracked
        return getattr(self._backend, name)


class AnyJevEngine:
    """Lazy Gemma 4 + AnyJev L0 decision engine.

    Local MLX/HF calls are serialized around their in-process model. vLLM calls
    get a request-local Decider and counter wrapper over one shared stateless
    HTTP backend, allowing concurrent gateway requests to reach vLLM's
    continuous batcher.
    """

    def __init__(
        self,
        *,
        backend_kind: str,
        model_name: str,
        model_path: str,
        level: str = "L0",
        prior: str = "none",
        shared_prefix: str | bool = "auto",
        adaptive_shifts: bool = False,
        max_permutations: int | None = None,
        shift_order: str = "adjacent",
        adaptive_noul: bool = True,
        adaptive_noul_margin: float = 4.0,
        phase3_branch_cache_budget_gb: float = 8.0,
        phase3_suffix_batch_size: int = 8,
        phase3_suffix_batch_cap: int = 16,
        v07_suffix_batch_cap: int = 24,
        v07_suffix_batch_strategy: str = "padding_aware",
        v07_max_padding_ratio: float = 0.20,
        vllm_url: str = "http://127.0.0.1:8081",
        vllm_api_key: str = "EMPTY",
        vllm_workers: int = 16,
        timeout_s: float = 180.0,
        device: str = "cuda",
        dtype: str = "bfloat16",
        revision: str | None = None,
        adapter_path: str | None = None,
        otel_arm: str = "A0",
    ) -> None:
        if backend_kind not in {"vllm", "mlx", "hf"}:
            raise ValueError("ASKATT_BACKEND must be vllm, mlx, or hf")
        self.backend_kind = backend_kind
        self.model_name = model_name
        self.model_path = model_path
        self.level = level
        self.prior = prior
        self.shared_prefix = shared_prefix
        self.adaptive_shifts = adaptive_shifts
        if max_permutations is not None and max_permutations < 1:
            raise ValueError("ASKATT_MAX_PERMUTATIONS must be >= 1 when set")
        self.max_permutations = max_permutations
        if shift_order not in ("adjacent", "spread"):
            raise ValueError("ASKATT_SHIFT_ORDER must be 'adjacent' or 'spread'")
        self.shift_order = shift_order
        # AnyJev rejects adaptive_noul unless level='L0' and prior='none', so
        # any experiment that sets a prior must be able to switch it off.
        self.adaptive_noul = adaptive_noul
        self.adaptive_noul_margin = adaptive_noul_margin
        if phase3_branch_cache_budget_gb <= 0:
            raise ValueError("ASKATT_PHASE3_BRANCH_CACHE_BUDGET_GB must be positive")
        self.phase3_branch_cache_budget_bytes = int(
            phase3_branch_cache_budget_gb * 1024**3
        )
        if phase3_suffix_batch_size < 1 or phase3_suffix_batch_cap < 1:
            raise ValueError("AskATT v0.3 suffix batch settings must be positive")
        self.phase3_suffix_batch_size = phase3_suffix_batch_size
        self.phase3_suffix_batch_cap = phase3_suffix_batch_cap
        if v07_suffix_batch_cap < 1:
            raise ValueError("ASKATT_V07_SUFFIX_BATCH_CAP must be positive")
        if v07_suffix_batch_strategy not in {"fixed", "padding_aware"}:
            raise ValueError(
                "ASKATT_V07_SUFFIX_BATCH_STRATEGY must be fixed or padding_aware"
            )
        if not 0.0 <= v07_max_padding_ratio <= 1.0:
            raise ValueError("ASKATT_V07_MAX_PADDING_RATIO must be between 0 and 1")
        self.v07_suffix_batch_cap = v07_suffix_batch_cap
        self.v07_suffix_batch_strategy = v07_suffix_batch_strategy
        self.v07_max_padding_ratio = v07_max_padding_ratio
        self.vllm_url = vllm_url.rstrip("/")
        self.vllm_api_key = vllm_api_key
        self.vllm_workers = vllm_workers
        self.timeout_s = timeout_s
        self.device = device
        self.dtype = dtype
        self.revision = revision
        self.adapter_path = adapter_path
        normalized_arm = otel_arm.strip().upper()
        if normalized_arm not in OTEL_ARMS:
            raise ValueError(f"OTEL_DECISION_ARM must be one of {OTEL_ARMS}")
        self.otel_arm = normalized_arm
        self._decider = None
        self._deciders: dict[str, Any] = {}
        self._backend: _TrackingBackend | None = None
        self._raw_backend = None
        self._load_seconds: float | None = None
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> AnyJevEngine:
        shared_value = os.environ.get("ASKATT_SHARED_PREFIX", "auto").strip().lower()
        shared_prefix: str | bool
        if shared_value == "auto":
            shared_prefix = "auto"
        elif shared_value in {"1", "true", "yes", "always"}:
            shared_prefix = True
        elif shared_value in {"0", "false", "no", "never"}:
            shared_prefix = False
        else:
            raise ValueError("ASKATT_SHARED_PREFIX must be auto, always, or never")
        return cls(
            backend_kind=os.environ.get("ASKATT_BACKEND", "vllm").strip().lower(),
            model_name=os.environ.get("ASKATT_MODEL_NAME", "askatt-system1-v0.3"),
            model_path=os.environ.get(
                "ASKATT_MODEL_PATH", "google/gemma-4-26B-A4B-it"
            ),
            level=os.environ.get("ASKATT_LEVEL", "L0"),
            prior=os.environ.get("ASKATT_PRIOR", "none"),
            shared_prefix=shared_prefix,
            adaptive_shifts=os.environ.get("ASKATT_ADAPTIVE_SHIFTS", "0") == "1",
            # Legacy launchers default to K=full; v0.8 explicitly exports K=2.
            max_permutations=_parse_max_permutations(
                os.environ.get("ASKATT_MAX_PERMUTATIONS")
            ),
            shift_order=os.environ.get("ASKATT_SHIFT_ORDER", "adjacent").strip().lower()
            or "adjacent",
            adaptive_noul=os.environ.get("ASKATT_ADAPTIVE_NOUL", "1") == "1",
            adaptive_noul_margin=float(
                os.environ.get("ASKATT_ADAPTIVE_NOUL_MARGIN", "4.0")
            ),
            phase3_branch_cache_budget_gb=float(
                os.environ.get("ASKATT_PHASE3_BRANCH_CACHE_BUDGET_GB", "8")
            ),
            phase3_suffix_batch_size=int(
                os.environ.get("ASKATT_PHASE3_SUFFIX_BATCH_SIZE", "8")
            ),
            phase3_suffix_batch_cap=int(
                os.environ.get("ASKATT_PHASE3_SUFFIX_BATCH_CAP", "16")
            ),
            v07_suffix_batch_cap=int(
                os.environ.get("ASKATT_V07_SUFFIX_BATCH_CAP", "24")
            ),
            v07_suffix_batch_strategy=os.environ.get(
                "ASKATT_V07_SUFFIX_BATCH_STRATEGY", "padding_aware"
            ).strip().lower(),
            v07_max_padding_ratio=float(
                os.environ.get("ASKATT_V07_MAX_PADDING_RATIO", "0.20")
            ),
            vllm_url=os.environ.get("ASKATT_VLLM_URL", "http://127.0.0.1:8081"),
            vllm_api_key=os.environ.get("ASKATT_VLLM_API_KEY", "EMPTY"),
            vllm_workers=int(os.environ.get("ASKATT_VLLM_WORKERS", "16")),
            timeout_s=float(os.environ.get("ASKATT_TIMEOUT_S", "180")),
            device=os.environ.get("ASKATT_DEVICE", "cuda"),
            dtype=os.environ.get("ASKATT_DTYPE", "bfloat16"),
            revision=os.environ.get("ASKATT_MODEL_REVISION") or None,
            adapter_path=os.environ.get("ASKATT_ADAPTER_PATH") or None,
            otel_arm=os.environ.get("OTEL_DECISION_ARM", "A0"),
        )

    @staticmethod
    def _split_evidence_claim(state: str) -> tuple[str, str] | None:
        for evidence_prefix, claim_separator in EVIDENCE_CLAIM_SECTIONS:
            if state.startswith(evidence_prefix) and claim_separator in state:
                evidence, claim = state[len(evidence_prefix) :].split(
                    claim_separator, 1
                )
                if evidence.strip() and claim.strip():
                    return evidence.strip(), claim.strip()
        return None

    @staticmethod
    def _expand_evidence_questions(
        questions: Sequence[EngineQuestion],
    ) -> tuple[list[EngineQuestion], dict[str, _EvidencePlan]]:
        expanded: list[EngineQuestion] = []
        plans: dict[str, _EvidencePlan] = {}
        for question_index, question in enumerate(questions):
            descriptions = question.option_descriptions or question.options
            verifier_ids = tuple(
                f"__otel_a4_verify_{question_index}_{option_index}"
                for option_index in range(len(question.options))
            )
            for verifier_id, option, description in zip(
                verifier_ids, question.options, descriptions, strict=True
            ):
                expanded.append(
                    EngineQuestion(
                        question_id=verifier_id,
                        kind="noul",
                        text=(
                            "Verify one candidate answer using only the supplied evidence "
                            "and claim.\n\n"
                            f"Original decision:\n{question.text}\n\n"
                            f"Candidate answer: {option} — {description}\n\n"
                            "Is this candidate answer justified?"
                        ),
                        options=("Yes", "No"),
                        state_chars=question.state_chars,
                        state_words=question.state_words,
                        instruction_chars=question.instruction_chars,
                        option_descriptions=("Justified", "Not justified"),
                    )
                )
            plans[question.question_id] = _EvidencePlan(question, verifier_ids)
        return expanded, plans

    @staticmethod
    def _collapse_evidence_decisions(
        result_by_id: dict[str, Any], plans: dict[str, _EvidencePlan]
    ) -> dict[str, EngineDecision]:
        decisions: dict[str, EngineDecision] = {}
        for question_id, plan in plans.items():
            supports = [
                max(float(result_by_id[verifier_id].probs[0]), 1e-12)
                for verifier_id in plan.verifier_ids
            ]
            total = sum(supports)
            decisions[question_id] = EngineDecision(
                question_id=question_id,
                kind=plan.question.kind,
                probabilities=tuple(value / total for value in supports),
                level="L0",
                diagnostics={
                    "evidence_claim_verification": True,
                    "candidate_verifiers": len(plan.verifier_ids),
                },
            )
        return decisions

    def _load(self) -> None:
        if self._decider is not None:
            return
        started = time.perf_counter()
        from anyjev import Decider

        if self.backend_kind == "vllm":
            from anyjev.backends.vllm import VLLMBackend

            backend = VLLMBackend(
                self.vllm_url,
                self.model_name,
                tokenizer_name=self.model_path,
                api_key=self.vllm_api_key,
                workers=self.vllm_workers,
                timeout=self.timeout_s,
            )
        elif self.backend_kind == "mlx":
            try:
                from anyjev.backends.mlx import MLXBackend
            except ImportError as error:
                raise RuntimeError(
                    "The installed AnyJev build has no MLX backend; install the "
                    "AskATT-pinned AnyJev source described in the README"
                ) from error
            backend = MLXBackend(
                self.model_path,
                suffix_batch_size=self.phase3_suffix_batch_size,
                branch_cache_budget_gb=(
                    self.phase3_branch_cache_budget_bytes / 1024**3
                ),
                restricted_projection=True,
                auto_suffix_batching=True,
                auto_suffix_batch_cap=self.phase3_suffix_batch_cap,
                adapter_path=self.adapter_path,
                suffix_batch_strategy="fixed",
                max_padding_ratio=1.0,
                request_local_plan_cache=False,
            )
        else:
            from anyjev.backends.hf import HFBackend

            backend = HFBackend(
                self.model_path,
                device=self.device,
                dtype=self.dtype,
                batch_size=int(os.environ.get("ASKATT_HF_BATCH_SIZE", "16")),
                revision=self.revision,
            )
        self._raw_backend = backend
        if self.backend_kind != "vllm":
            tracking = _TrackingBackend(backend)
            self._backend = tracking
            self._decider = self._new_decider(tracking, Decider, version="0.3")
            self._deciders["0.3"] = self._decider
        self._load_seconds = time.perf_counter() - started

    def _new_decider(self, backend, decider_class=None, *, version: str = "0.3"):
        if decider_class is None:
            from anyjev import Decider as decider_class

        if version not in {"0.1", "0.2", "0.3", "0.5", "0.6", "0.7", "0.8"}:
            raise ValueError(
                "AskATT version must be '0.1', '0.2', '0.3', '0.5', '0.6', '0.7', or '0.8'"
            )

        if version == "0.5":
            from anyjev import NumericSuffixDecider

            return NumericSuffixDecider(
                backend,
                level=self.level,
                prior=self.prior,
                shared_prefix=self.shared_prefix,
                adaptive_noul=True,
                adaptive_noul_margin=self.adaptive_noul_margin,
            )

        return decider_class(
            backend,
            level=self.level,
            prior=self.prior,
            shared_prefix=self.shared_prefix,
            adaptive_shifts=self.adaptive_shifts,
            max_permutations=self.max_permutations,
            shift_order=self.shift_order,
            adaptive_noul=(
                self.adaptive_noul and version in {"0.2", "0.3", "0.6", "0.7", "0.8"}
            ),
            adaptive_noul_margin=self.adaptive_noul_margin,
        )

    @staticmethod
    def _to_anyjev_question(spec: EngineQuestion, *, numeric: bool = False):
        from anyjev import Question

        if spec.kind == "noul":
            return Question.noul(spec.text, name=spec.question_id)
        if spec.kind == "score":
            if numeric and len(spec.options) > 10:
                return Question(
                    "score",
                    spec.text,
                    tuple(spec.options),
                    spec.question_id,
                    (0.0, float(len(spec.options) - 1)),
                    ordered=True,
                    centers=tuple(float(index) for index in range(len(spec.options))),
                )
            return Question.score(
                spec.text, levels=list(spec.options), name=spec.question_id
            )
        if numeric:
            if len(spec.options) < 2 or len(set(spec.options)) != len(spec.options):
                raise ValueError("numeric choice needs at least two unique options")
            return Question("choice", spec.text, tuple(spec.options), spec.question_id)
        return Question.choice(spec.text, list(spec.options), name=spec.question_id)

    def decide(
        self,
        state: str,
        questions: Sequence[EngineQuestion],
        *,
        version: str = "0.3",
    ) -> tuple[list[EngineDecision], dict[str, Any]]:
        if version not in {"0.1", "0.2", "0.3", "0.5", "0.6", "0.7", "0.8"}:
            raise ValueError(
                "AskATT version must be '0.1', '0.2', '0.3', '0.5', '0.6', '0.7', or '0.8'"
            )
        if version in {"0.5", "0.7", "0.8"} and self.backend_kind != "mlx":
            raise ValueError(f"AskATT v{version} experiments are currently available on MLX")
        if self.backend_kind == "vllm":
            with self._lock:
                self._load()
            assert self._raw_backend is not None
            tracking = _TrackingBackend(self._raw_backend)
            decider = self._new_decider(tracking, version=version)
            return self._run_decider(
                decider, tracking, state, questions, version=version
            )
        with self._lock:
            self._load()
            assert self._backend is not None
            decider = self._deciders.get(version)
            if decider is None:
                decider = self._new_decider(self._backend, version=version)
                self._deciders[version] = decider
            raw_backend = self._raw_backend
            original_auto = getattr(raw_backend, "auto_suffix_batching", None)
            original_budget = getattr(raw_backend, "branch_cache_budget_bytes", None)
            original_cap = getattr(raw_backend, "auto_suffix_batch_cap", None)
            original_strategy = getattr(raw_backend, "suffix_batch_strategy", None)
            original_padding = getattr(raw_backend, "max_padding_ratio", None)
            original_local_plans = getattr(raw_backend, "request_local_plan_cache", None)
            if original_auto is not None:
                raw_backend.auto_suffix_batching = version in {"0.3", "0.5", "0.6", "0.7", "0.8"}
            if version in {"0.3", "0.5", "0.6", "0.7", "0.8"} and original_budget is not None:
                raw_backend.branch_cache_budget_bytes = (
                    self.phase3_branch_cache_budget_bytes
                )
            if version in {"0.7", "0.8"}:
                if original_cap is not None:
                    raw_backend.auto_suffix_batch_cap = self.v07_suffix_batch_cap
                if original_strategy is not None:
                    raw_backend.suffix_batch_strategy = self.v07_suffix_batch_strategy
                if original_padding is not None:
                    raw_backend.max_padding_ratio = self.v07_max_padding_ratio
                if original_local_plans is not None:
                    raw_backend.request_local_plan_cache = True
            else:
                if original_cap is not None:
                    raw_backend.auto_suffix_batch_cap = self.phase3_suffix_batch_cap
                if original_strategy is not None:
                    raw_backend.suffix_batch_strategy = "fixed"
                if original_padding is not None:
                    raw_backend.max_padding_ratio = 1.0
                if original_local_plans is not None:
                    raw_backend.request_local_plan_cache = False
            try:
                return self._run_decider(
                    decider,
                    self._backend,
                    state,
                    questions,
                    reuse_decider=True,
                    version=version,
                )
            finally:
                if original_auto is not None:
                    raw_backend.auto_suffix_batching = original_auto
                if original_budget is not None:
                    raw_backend.branch_cache_budget_bytes = original_budget
                if original_cap is not None:
                    raw_backend.auto_suffix_batch_cap = original_cap
                if original_strategy is not None:
                    raw_backend.suffix_batch_strategy = original_strategy
                if original_padding is not None:
                    raw_backend.max_padding_ratio = original_padding
                if original_local_plans is not None:
                    raw_backend.request_local_plan_cache = original_local_plans

    def _run_decider(
        self,
        decider,
        tracking: _TrackingBackend,
        state: str,
        questions: Sequence[EngineQuestion],
        *,
        reuse_decider: bool = False,
        version: str = "0.3",
    ) -> tuple[list[EngineDecision], dict[str, Any]]:
        tracking.reset_counters()
        stats_before = dict(decider.stats) if reuse_decider else {}
        if self.otel_arm == "A4" and self.backend_kind != "mlx":
            raise ValueError("OTel Decision A4 is currently available on MLX")
        evidence_questions = (
            list(questions)
            if self.otel_arm == "A4" and self._split_evidence_claim(state) is not None
            else []
        )
        evidence_ids = {question.question_id for question in evidence_questions}
        ordinary_questions = [
            question for question in questions if question.question_id not in evidence_ids
        ]
        evidence_scoring_questions, evidence_plans = self._expand_evidence_questions(
            evidence_questions
        )
        scoring_questions = [*ordinary_questions, *evidence_scoring_questions]
        typed = [
            self._to_anyjev_question(question, numeric=version == "0.5")
            for question in scoring_questions
        ]
        request_backend = getattr(tracking, "_backend", tracking)
        begin_request = getattr(request_backend, "begin_request", None)
        end_request = getattr(request_backend, "end_request", None)
        if callable(begin_request):
            begin_request()
        started = time.perf_counter()
        try:
            result = decider.decide(state, typed)
        finally:
            if callable(end_request):
                end_request()
        elapsed = time.perf_counter() - started
        direct_decisions = [
            EngineDecision(
                question_id=decision.question.id,
                kind=decision.question.kind,
                probabilities=tuple(float(value) for value in decision.probs),
                level=decision.level,
                diagnostics=_router_signal_diagnostics(decision),
            )
            for decision in result
            if decision.question.id not in {
                verifier_id
                for plan in evidence_plans.values()
                for verifier_id in plan.verifier_ids
            }
        ]
        result_by_id = {decision.question.id: decision for decision in result}
        by_question_id = {
            decision.question_id: decision for decision in direct_decisions
        }
        by_question_id.update(
            self._collapse_evidence_decisions(result_by_id, evidence_plans)
        )
        decisions = [by_question_id[question.question_id] for question in questions]
        stats_delta = {
            key: int(decider.stats.get(key, 0) - stats_before.get(key, 0))
            for key in decider.stats
        }
        profiles = getattr(request_backend, "profile_history", [])
        additive_profile_keys = (
            "tokenization_s",
            "transcript_prefill_s",
            "question_prefill_s",
            "prefill_s",
            "suffix_scoring_s",
            "total_s",
            "numeric_candidates",
            "numeric_candidate_waves",
            "numeric_length_buckets",
            "suffix_waves",
            "useful_suffix_tokens",
            "padded_suffix_tokens",
        )
        backend_profile = {
            "scoring_waves": len(profiles),
            "effective_suffix_batch_size": max(
                (
                    int(profile.get("effective_suffix_batch_size", 0))
                    for profile in profiles
                ),
                default=0,
            ),
            "shared_suffixes": sum(
                int(profile.get("shared_suffixes", 0)) for profile in profiles
            ),
            **{
                key: sum(float(profile.get(key, 0.0)) for profile in profiles)
                for key in additive_profile_keys
                if any(key in profile for profile in profiles)
            },
        }
        padded = backend_profile.get("padded_suffix_tokens", 0.0)
        useful = backend_profile.get("useful_suffix_tokens", 0.0)
        backend_profile.update(
            {
                "padding_ratio": ((padded - useful) / padded if padded else 0.0),
                "suffix_batch_strategy": (
                    profiles[-1].get("suffix_batch_strategy", "fixed")
                    if profiles
                    else "fixed"
                ),
                "request_local_plan_cache": bool(
                    profiles[-1].get("request_local_plan_cache", False)
                    if profiles
                    else False
                ),
                "cache_branching": (
                    profiles[-1].get("cache_branching") if profiles else None
                ),
            }
        )
        metadata = {
            "backend": self.backend_kind,
            "level": self.level,
            "prior": self.prior,
            "shared_prefix": self.shared_prefix,
            "adaptive_shifts": self.adaptive_shifts,
            "version": version,
            "adaptive_noul": self.adaptive_noul
            and version in {"0.2", "0.3", "0.5", "0.6", "0.7", "0.8"},
            "adaptive_noul_margin": self.adaptive_noul_margin,
            "max_permutations": self.max_permutations,
            "shift_order": self.shift_order,
            "auto_suffix_batching": version in {"0.3", "0.5", "0.6", "0.7", "0.8"},
            "readout": "numeric_suffix" if version == "0.5" else "anyjev_labels",
            "otel_arm": self.otel_arm,
            "evidence_verification_questions": len(evidence_questions),
            "branch_cache_budget_bytes": (
                self.phase3_branch_cache_budget_bytes
                if version in {"0.3", "0.5", "0.6", "0.7", "0.8"}
                else None
            ),
            "input_tokens": tracking.logical_input_tokens,
            "prefill_input_tokens": tracking.prefill_input_tokens,
            "output_tokens": 0,
            "prompt_evaluations": tracking.prompt_evaluations,
            "inference_seconds": elapsed,
            "load_seconds": self._load_seconds,
            "anyjev_stats": stats_delta,
            "backend_profile": backend_profile,
        }
        return decisions, metadata

    def ready(self) -> tuple[bool, str]:
        if self.backend_kind == "vllm":
            try:
                with self._lock:
                    self._load()
                request = urllib.request.Request(
                    f"{self.vllm_url}/v1/models",
                    headers={"Authorization": f"Bearer {self.vllm_api_key}"},
                )
                with urllib.request.urlopen(request, timeout=min(self.timeout_s, 10.0)) as response:
                    payload = json.load(response)
                model_ids = {
                    str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict)
                }
                if self.model_name not in model_ids:
                    return False, f"vLLM is reachable but does not serve {self.model_name}"
                return True, "vLLM model is ready"
            except Exception as error:  # noqa: BLE001 - readiness reports dependency failures
                return False, f"{type(error).__name__}: {error}"
        try:
            with self._lock:
                self._load()
            return True, f"{self.backend_kind} model is loaded"
        except Exception as error:  # noqa: BLE001 - readiness reports model-load failures
            return False, f"{type(error).__name__}: {error}"


def _decision_margin(decision: EngineDecision) -> float:
    """Return a question-type-agnostic top-one versus top-two probability margin."""

    ordered = sorted((float(value) for value in decision.probabilities), reverse=True)
    if len(ordered) < 2:
        return 1.0
    return ordered[0] - ordered[1]


class CascadeEngine:
    """AskATT v0.4: small dynamic student with one bundled teacher fallback.

    The two models cannot share hidden KV tensors. Each child still shares its
    own state KV cache across all questions it receives. When fallback is
    required, every uncertain question is sent to the teacher in one call so
    the teacher performs one state prefill, not one prefill per question.
    """

    backend_kind = "cascade"

    def __init__(
        self,
        student: DecisionEngine,
        teacher: DecisionEngine,
        *,
        model_name: str = "askatt-system1-v0.4",
        fallback_margin: float = 0.50,
        include_router_diagnostics: bool = False,
        router: FrozenUtilityRouter | None = None,
    ) -> None:
        if not 0.0 <= fallback_margin <= 1.0:
            raise ValueError("ASKATT_V04_FALLBACK_MARGIN must be between 0 and 1")
        self.student = student
        self.teacher = teacher
        self.model_name = model_name
        self.fallback_margin = fallback_margin
        self.include_router_diagnostics = include_router_diagnostics
        self.router = router

    @classmethod
    def from_env(cls) -> CascadeEngine:
        shared_value = os.environ.get("ASKATT_SHARED_PREFIX", "always").strip().lower()
        if shared_value == "auto":
            shared_prefix: str | bool = "auto"
        elif shared_value in {"1", "true", "yes", "always"}:
            shared_prefix = True
        elif shared_value in {"0", "false", "no", "never"}:
            shared_prefix = False
        else:
            raise ValueError("ASKATT_SHARED_PREFIX must be auto, always, or never")

        common = {
            "level": os.environ.get("ASKATT_LEVEL", "L0"),
            "prior": os.environ.get("ASKATT_PRIOR", "none"),
            "shared_prefix": shared_prefix,
            "adaptive_shifts": os.environ.get("ASKATT_ADAPTIVE_SHIFTS", "0") == "1",
            "adaptive_noul_margin": float(
                os.environ.get("ASKATT_ADAPTIVE_NOUL_MARGIN", "4.0")
            ),
            "timeout_s": float(os.environ.get("ASKATT_TIMEOUT_S", "180")),
            "device": os.environ.get("ASKATT_DEVICE", "cuda"),
            "dtype": os.environ.get("ASKATT_DTYPE", "bfloat16"),
        }
        default_backend = os.environ.get("ASKATT_BACKEND", "mlx").strip().lower()
        student = AnyJevEngine(
            backend_kind=os.environ.get(
                "ASKATT_V04_STUDENT_BACKEND", default_backend
            ).strip().lower(),
            model_name=os.environ.get(
                "ASKATT_V04_STUDENT_NAME", "google/gemma-4-E4B-it"
            ),
            model_path=os.environ.get(
                "ASKATT_V04_STUDENT_MODEL_PATH",
                "models/gemma-4-E4B-it-8bit",
            ),
            phase3_branch_cache_budget_gb=float(
                os.environ.get("ASKATT_V04_STUDENT_BRANCH_CACHE_BUDGET_GB", "4")
            ),
            phase3_suffix_batch_size=int(
                os.environ.get("ASKATT_PHASE3_SUFFIX_BATCH_SIZE", "8")
            ),
            phase3_suffix_batch_cap=int(
                os.environ.get("ASKATT_PHASE3_SUFFIX_BATCH_CAP", "16")
            ),
            vllm_url=os.environ.get(
                "ASKATT_V04_STUDENT_VLLM_URL", "http://127.0.0.1:8081"
            ),
            vllm_api_key=os.environ.get("ASKATT_VLLM_API_KEY", "EMPTY"),
            vllm_workers=int(os.environ.get("ASKATT_VLLM_WORKERS", "16")),
            **common,
        )
        teacher = AnyJevEngine(
            backend_kind=os.environ.get(
                "ASKATT_V04_TEACHER_BACKEND", default_backend
            ).strip().lower(),
            model_name=os.environ.get(
                "ASKATT_V04_TEACHER_NAME", "google/gemma-4-26B-A4B-it"
            ),
            model_path=os.environ.get(
                "ASKATT_V04_TEACHER_MODEL_PATH",
                os.environ.get(
                    "ASKATT_MODEL_PATH", "models/gemma-4-26B-A4B-it-8bit"
                ),
            ),
            phase3_branch_cache_budget_gb=float(
                os.environ.get("ASKATT_PHASE3_BRANCH_CACHE_BUDGET_GB", "8")
            ),
            phase3_suffix_batch_size=int(
                os.environ.get("ASKATT_PHASE3_SUFFIX_BATCH_SIZE", "8")
            ),
            phase3_suffix_batch_cap=int(
                os.environ.get("ASKATT_PHASE3_SUFFIX_BATCH_CAP", "16")
            ),
            vllm_url=os.environ.get(
                "ASKATT_V04_TEACHER_VLLM_URL", "http://127.0.0.1:8082"
            ),
            vllm_api_key=os.environ.get("ASKATT_VLLM_API_KEY", "EMPTY"),
            vllm_workers=int(os.environ.get("ASKATT_VLLM_WORKERS", "16")),
            **common,
        )
        router_path = os.environ.get("ASKATT_V04_ROUTER_PATH", "").strip()
        return cls(
            student,
            teacher,
            model_name=os.environ.get("ASKATT_MODEL_NAME", "askatt-system1-v0.4"),
            fallback_margin=float(
                os.environ.get("ASKATT_V04_FALLBACK_MARGIN", "0.50")
            ),
            include_router_diagnostics=(
                os.environ.get("ASKATT_V04_INCLUDE_ROUTER_DIAGNOSTICS", "0") == "1"
            ),
            router=(FrozenUtilityRouter.from_path(Path(router_path)) if router_path else None),
        )

    def decide(
        self,
        state: str,
        questions: Sequence[EngineQuestion],
        *,
        version: str = "0.4",
    ) -> tuple[list[EngineDecision], dict[str, Any]]:
        if version != "0.4":
            raise ValueError("The cascade engine only serves AskATT version '0.4'")

        started = time.perf_counter()
        student_decisions, student_metadata = self.student.decide(
            state, questions, version="0.3"
        )
        student_by_id = {decision.question_id: decision for decision in student_decisions}
        margins = {
            question.question_id: _decision_margin(student_by_id[question.question_id])
            for question in questions
        }
        router_scores: dict[str, float] = {}
        router_features: dict[str, dict[str, Any]] = {}
        fallback_reasons: dict[str, str] = {}
        fallback_questions: list[EngineQuestion] = []
        canonical_state = json.dumps(state, ensure_ascii=False, sort_keys=True)
        for question in questions:
            question_id = question.question_id
            if self.router is None:
                if margins[question_id] < self.fallback_margin:
                    fallback_questions.append(question)
                    fallback_reasons[question_id] = "margin_below_threshold"
                continue
            decision = student_by_id[question_id]
            row = runtime_feature_row(
                question_type=question.kind,
                option_count=len(question.options),
                state_chars=(
                    question.state_chars
                    if question.state_chars is not None
                    else len(canonical_state)
                ),
                state_words=(
                    question.state_words
                    if question.state_words is not None
                    else len(canonical_state.split())
                ),
                instruction_chars=(
                    question.instruction_chars
                    if question.instruction_chars is not None
                    else len(json.dumps(question.text, ensure_ascii=False, sort_keys=True))
                ),
                probabilities=decision.probabilities,
                diagnostics=decision.diagnostics,
            )
            score = self.router.score(row)
            router_scores[question_id] = score
            router_features[question_id] = row
            if score > self.router.threshold:
                fallback_questions.append(question)
                fallback_reasons[question_id] = "router_score_above_threshold"

        teacher_metadata: dict[str, Any] | None = None
        teacher_by_id: dict[str, EngineDecision] = {}
        if fallback_questions:
            teacher_decisions, teacher_metadata = self.teacher.decide(
                state, fallback_questions, version="0.3"
            )
            teacher_by_id = {
                decision.question_id: decision for decision in teacher_decisions
            }

        decisions = [
            teacher_by_id.get(question.question_id, student_by_id[question.question_id])
            for question in questions
        ]
        elapsed = time.perf_counter() - started

        def total(key: str) -> int:
            return int(student_metadata.get(key, 0)) + int(
                teacher_metadata.get(key, 0) if teacher_metadata else 0
            )

        fallback_ids = [question.question_id for question in fallback_questions]
        cascade = {
            "student_model": self.student.model_name,
            "teacher_model": self.teacher.model_name,
            "fallback_margin": self.fallback_margin,
            "questions": len(questions),
            "fallback_questions": len(fallback_questions),
            "fallback_question_rate": (
                len(fallback_questions) / len(questions) if questions else 0.0
            ),
            "teacher_invoked": bool(fallback_questions),
            "fallback_question_ids": fallback_ids,
            "student_margins": margins,
            "routing_policy": "frozen_utility_router" if self.router else "margin",
            "router_name": self.router.name if self.router else None,
            "router_threshold": self.router.threshold if self.router else None,
            "router_scores": router_scores,
            "fallback_reasons": fallback_reasons,
            "student_inference_seconds": student_metadata.get("inference_seconds", 0.0),
            "teacher_inference_seconds": (
                teacher_metadata.get("inference_seconds", 0.0)
                if teacher_metadata
                else 0.0
            ),
            "student_load_seconds": student_metadata.get("load_seconds"),
            "teacher_load_seconds": (
                teacher_metadata.get("load_seconds") if teacher_metadata else None
            ),
        }
        if self.include_router_diagnostics:
            def diagnostics(decisions: Sequence[EngineDecision]) -> dict[str, Any]:
                return {
                    decision.question_id: {
                        "kind": decision.kind,
                        "probabilities": list(decision.probabilities),
                        "level": decision.level,
                        "diagnostics": decision.diagnostics,
                    }
                    for decision in decisions
                }

            cascade["router_diagnostics"] = {
                "student": diagnostics(student_decisions),
                "teacher": diagnostics(list(teacher_by_id.values())),
                "features": router_features,
            }
        metadata = {
            "backend": self.backend_kind,
            "level": student_metadata.get("level", "L0"),
            "prior": student_metadata.get("prior", "none"),
            "shared_prefix": student_metadata.get("shared_prefix", True),
            "adaptive_shifts": student_metadata.get("adaptive_shifts", False),
            "version": "0.4",
            "adaptive_noul": True,
            "adaptive_noul_margin": student_metadata.get("adaptive_noul_margin"),
            "auto_suffix_batching": True,
            "branch_cache_budget_bytes": None,
            "input_tokens": total("input_tokens"),
            "prefill_input_tokens": total("prefill_input_tokens"),
            "output_tokens": total("output_tokens"),
            "prompt_evaluations": total("prompt_evaluations"),
            "inference_seconds": elapsed,
            "load_seconds": {
                "student": student_metadata.get("load_seconds"),
                "teacher": teacher_metadata.get("load_seconds") if teacher_metadata else None,
            },
            "anyjev_stats": {
                "student": student_metadata.get("anyjev_stats", {}),
                "teacher": teacher_metadata.get("anyjev_stats", {})
                if teacher_metadata
                else {},
            },
            "backend_profile": {
                "student": student_metadata.get("backend_profile", {}),
                "teacher": teacher_metadata.get("backend_profile", {})
                if teacher_metadata
                else {},
            },
            "cascade": cascade,
        }
        return decisions, metadata

    def ready(self) -> tuple[bool, str]:
        student_ready, student_detail = self.student.ready()
        if not student_ready:
            return False, f"student: {student_detail}"
        teacher_ready, teacher_detail = self.teacher.ready()
        if not teacher_ready:
            return False, f"teacher: {teacher_detail}"
        return True, f"student: {student_detail}; teacher: {teacher_detail}"


def engine_from_env() -> DecisionEngine:
    """Build the configured v0.3 single-model or v0.4 cascade engine."""

    model_name = os.environ.get("ASKATT_MODEL_NAME", "askatt-system1-v0.3")
    if model_name.strip().lower().endswith("v0.4") or os.environ.get(
        "ASKATT_ENABLE_V04", "0"
    ) == "1":
        return CascadeEngine.from_env()
    return AnyJevEngine.from_env()


class DeterministicTestEngine:
    """Dependency-free engine for HTTP and schema tests."""

    model_name = "askatt-system1-v0.3-test"
    backend_kind = "test"

    def decide(
        self,
        state: str,
        questions: Sequence[EngineQuestion],
        *,
        version: str = "0.3",
    ) -> tuple[list[EngineDecision], dict[str, Any]]:
        del state
        decisions = []
        for question in questions:
            weights = [float(len(question.options) - index) for index in range(len(question.options))]
            total = sum(weights)
            decisions.append(
                EngineDecision(
                    question.question_id,
                    question.kind,
                    tuple(value / total for value in weights),
                    "L0",
                )
            )
        return decisions, {
            "backend": "test",
            "level": "L0",
            "prior": "none",
            "shared_prefix": True,
            "adaptive_shifts": False,
            "version": version,
            "adaptive_noul": version in {"0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8"},
            "adaptive_noul_margin": 4.0,
            "max_permutations": V08_MAX_PERMUTATIONS if version == "0.8" else None,
            "shift_order": "adjacent",
            "auto_suffix_batching": version in {"0.3", "0.4", "0.5", "0.6", "0.7", "0.8"},
            "readout": "numeric_suffix" if version == "0.5" else "anyjev_labels",
            "branch_cache_budget_bytes": 12 * 1024**3 if version in {"0.3", "0.4", "0.5", "0.6", "0.7", "0.8"} else None,
            "input_tokens": 10,
            "prefill_input_tokens": 10,
            "output_tokens": 0,
            "prompt_evaluations": sum(len(q.options) for q in questions),
            "inference_seconds": 0.001,
            "load_seconds": 0.0,
            "anyjev_stats": {},
            "cascade": {
                "teacher_invoked": False,
                "fallback_questions": 0,
                "questions": len(questions),
            }
            if version == "0.4"
            else None,
        }

    def ready(self) -> tuple[bool, str]:
        return True, "test engine is ready"
