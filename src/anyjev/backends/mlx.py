"""MLX-LM backend for Apple Silicon.

The backend deliberately implements only AnyJev's minimal decision contract: run
one prefill and return restricted next-token log-probabilities. It never samples
or decodes tokens. Quantization is a property of the MLX checkpoint being loaded,
so a converted 8-bit model can be used without changing AnyJev's readout.
"""

from __future__ import annotations

import copy
import os
import time
from typing import List, Optional, Sequence

import numpy as np


class MLXBackend:
    """Score answer-token logits with an ``mlx-lm`` model, one prompt at a time.

    Long prompts are prefetched into an MLX KV cache in bounded chunks.  The
    vocabulary projection is therefore retained only for the final prompt
    token instead of for every token in a long document.
    """

    def __init__(
        self,
        model_name: str,
        revision: Optional[str] = None,
        lazy: bool = False,
        prefill_step_size: int = 2048,
        suffix_batch_size: int = 8,
        branch_cache_budget_gb: float = 8.0,
        restricted_projection: bool = True,
        auto_suffix_batching: bool = False,
        auto_suffix_batch_cap: int = 16,
        adapter_path: Optional[str] = None,
        suffix_batch_strategy: str = "fixed",
        max_padding_ratio: float = 1.0,
        request_local_plan_cache: bool = False,
    ):
        from mlx_lm import load

        if prefill_step_size < 1:
            raise ValueError("prefill_step_size must be positive")
        if suffix_batch_size < 1:
            raise ValueError("suffix_batch_size must be positive")
        if branch_cache_budget_gb <= 0:
            raise ValueError("branch_cache_budget_gb must be positive")
        self.name = model_name
        self.revision = revision
        self.prefill_step_size = int(prefill_step_size)
        self.suffix_batch_size = int(os.environ.get("ANYJEV_MLX_SUFFIX_BATCH_SIZE", suffix_batch_size))
        self.auto_suffix_batching = (
            os.environ.get(
                "ANYJEV_MLX_AUTO_SUFFIX_BATCHING",
                "1" if auto_suffix_batching else "0",
            )
            == "1"
        )
        self.auto_suffix_batch_cap = int(
            os.environ.get(
                "ANYJEV_MLX_AUTO_SUFFIX_BATCH_CAP", auto_suffix_batch_cap
            )
        )
        self.branch_cache_budget_bytes = int(
            float(os.environ.get("ANYJEV_MLX_BRANCH_CACHE_BUDGET_GB", branch_cache_budget_gb)) * 1024**3
        )
        self.restricted_projection = (
            os.environ.get(
                "ANYJEV_MLX_RESTRICTED_PROJECTION",
                "1" if restricted_projection else "0",
            )
            == "1"
        )
        self.suffix_batch_strategy = suffix_batch_strategy
        self.max_padding_ratio = float(max_padding_ratio)
        self.request_local_plan_cache = bool(request_local_plan_cache)
        if self.suffix_batch_size < 1:
            raise ValueError("resolved suffix_batch_size must be positive")
        if self.auto_suffix_batch_cap < 1:
            raise ValueError("resolved auto_suffix_batch_cap must be positive")
        if self.branch_cache_budget_bytes <= 0:
            raise ValueError("resolved branch_cache_budget_gb must be positive")
        if self.suffix_batch_strategy not in {"fixed", "padding_aware"}:
            raise ValueError("suffix_batch_strategy must be fixed or padding_aware")
        if not 0.0 <= self.max_padding_ratio <= 1.0:
            raise ValueError("max_padding_ratio must be between 0 and 1")
        self.shared_fallbacks = 0
        self.shared_singletons = True
        self._suffix_token_cache = {}
        self._boundary_cache = {}
        self._request_prefix_caches = None
        self.profile_history = []
        self.last_profile = {}
        self.adapter_path = adapter_path
        self.model, self.tokenizer = load(
            model_name,
            revision=revision,
            lazy=lazy,
            adapter_path=adapter_path,
        )
        if hasattr(self.model, "eval"):
            self.model.eval()

    def begin_request(self):
        """Keep transcript prefixes reusable across adaptive scoring waves."""
        if self.request_local_plan_cache:
            self._suffix_token_cache.clear()
            self._boundary_cache.clear()
        self._request_prefix_caches = {}
        self.profile_history = []

    def end_request(self):
        """Release request-local KV state after all questions are complete."""
        self._request_prefix_caches = None
        if self.request_local_plan_cache:
            self._suffix_token_cache.clear()
            self._boundary_cache.clear()
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    @staticmethod
    def _copy_tree(value, mx):
        if isinstance(value, tuple):
            return tuple(MLXBackend._copy_tree(item, mx) for item in value)
        if isinstance(value, list):
            return [MLXBackend._copy_tree(item, mx) for item in value]
        if isinstance(value, dict):
            return {key: MLXBackend._copy_tree(item, mx) for key, item in value.items()}
        return mx.asarray(value, copy=True)

    def _prefill_cache(self, ids, prompt_cache) -> None:
        import mlx.core as mx

        offset = 0
        while offset < len(ids):
            size = min(self.prefill_step_size, len(ids) - offset)
            self.model(mx.array([ids[offset : offset + size]]), cache=prompt_cache)
            mx.eval([entry.state for entry in prompt_cache])
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            offset += size

    def _last_logits(self, ids, prompt_cache=None):
        import mlx.core as mx

        # mlx-lm models expose make_cache(). Tiny third-party or test models
        # may not; retain the simple full-forward compatibility path for them.
        if prompt_cache is None and (not hasattr(self.model, "make_cache") or len(ids) == 1):
            logits = self.model(mx.array([ids]))
            logits = getattr(logits, "logits", logits)
            return logits[0, -1, :]

        if prompt_cache is None:
            from mlx_lm.models.cache import make_prompt_cache

            prompt_cache = make_prompt_cache(self.model)
        offset = 0
        # Leave exactly one token for the final call.  Intermediate logits are
        # lazy and discarded; evaluating only cache state avoids materialising
        # [prompt_length, vocabulary_size] for long transcripts.
        while len(ids) - offset > 1:
            size = min(self.prefill_step_size, len(ids) - offset - 1)
            self.model(mx.array([ids[offset : offset + size]]), cache=prompt_cache)
            mx.eval([entry.state for entry in prompt_cache])
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            offset += size
        logits = self.model(mx.array([[ids[-1]]]), cache=prompt_cache)
        logits = getattr(logits, "logits", logits)
        return logits[0, -1, :]

    def _restricted_head(self):
        """Return Gemma's hidden model and tied embedding, when available."""
        if not self.restricted_projection:
            return None
        language_model = getattr(self.model, "language_model", self.model)
        hidden_model = getattr(language_model, "model", None)
        embedding = getattr(hidden_model, "embed_tokens", None)
        if hidden_model is None or embedding is None or not getattr(language_model, "tie_word_embeddings", False):
            return None
        return language_model, hidden_model, embedding

    @staticmethod
    def _selected_logprobs(hidden, wanted, head, mx):
        language_model, _, embedding = head
        label_vectors = embedding(mx.array(list(wanted)))
        selected = hidden @ label_vectors.T
        cap = getattr(language_model, "final_logit_softcapping", None)
        if cap is not None:
            selected = mx.tanh(selected / cap) * cap
        return selected - mx.logsumexp(selected, axis=-1, keepdims=True)

    def _last_hidden(self, ids, prompt_cache, head):
        import mlx.core as mx

        _, hidden_model, _ = head
        offset = 0
        while len(ids) - offset > 1:
            size = min(self.prefill_step_size, len(ids) - offset - 1)
            hidden_model(mx.array([ids[offset : offset + size]]), cache=prompt_cache)
            mx.eval([entry.state for entry in prompt_cache])
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            offset += size
        hidden = hidden_model(mx.array([[ids[-1]]]), cache=prompt_cache)
        return hidden[0, -1, :]

    def _restricted_logprobs(self, ids, wanted, prompt_cache=None) -> np.ndarray:
        import mlx.core as mx

        head = self._restricted_head()
        if head is not None and prompt_cache is not None:
            hidden = self._last_hidden(ids, prompt_cache, head)
            selected = self._selected_logprobs(hidden, wanted, head, mx)
            mx.eval(selected)
            return np.asarray(selected.tolist(), dtype=np.float64)
        last = self._last_logits(ids, prompt_cache=prompt_cache)
        selected = last[mx.array(list(wanted))] - mx.logsumexp(last)
        mx.eval(selected)
        return np.asarray(selected.tolist(), dtype=np.float64)

    def _encode_suffix(self, text):
        ids = self._suffix_token_cache.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(self._suffix_token_cache) >= 4096:
                self._suffix_token_cache.clear()
            self._suffix_token_cache[text] = ids
        return ids

    def _boundary_is_exact(self, prefix, prefix_ids, suffix, suffix_ids):
        key = (prefix[-128:], suffix)
        exact = self._boundary_cache.get(key)
        if exact is None:
            exact = (
                bool(prefix_ids)
                and bool(suffix_ids)
                and (self.tokenizer.encode(prefix + suffix, add_special_tokens=False) == prefix_ids + suffix_ids)
            )
            if len(self._boundary_cache) >= 4096:
                self._boundary_cache.clear()
            self._boundary_cache[key] = exact
        return exact

    @staticmethod
    def _cache_nbytes(prompt_cache):
        """Return the realized cache size, or ``None`` for an unknown cache."""
        total = 0
        for entry in prompt_cache:
            try:
                total += int(entry.nbytes)
            except (AttributeError, NotImplementedError, TypeError, ValueError):
                return None
        return total

    @staticmethod
    def _supports_cache_batching(prompt_cache):
        return bool(prompt_cache) and all(callable(getattr(type(entry), "merge", None)) for entry in prompt_cache)

    def _effective_suffix_batch_size(self, prompt_cache, count):
        prefix_bytes = self._cache_nbytes(prompt_cache)
        # Full-vocabulary projection for every suffix position would erase the
        # memory and latency wins from batching. Unsupported model families use
        # the exact sequential compatibility path instead.
        if self._restricted_head() is None or not self._supports_cache_batching(prompt_cache) or prefix_bytes is None:
            return 1
        memory_limit = self.branch_cache_budget_bytes // prefix_bytes if prefix_bytes else count
        configured_limit = (
            self.auto_suffix_batch_cap
            if self.auto_suffix_batching
            else self.suffix_batch_size
        )
        return max(1, min(configured_limit, count, int(memory_limit)))

    @staticmethod
    def plan_suffix_waves(
        lengths: Sequence[int],
        batch_size: int,
        *,
        strategy: str = "fixed",
        max_padding_ratio: float = 1.0,
    ) -> List[List[int]]:
        """Plan deterministic request-local suffix waves.

        ``fixed`` preserves the v0.6 schedule: suffixes are length-sorted and
        chunked, except the sequential compatibility path retains input order.
        ``padding_aware`` additionally closes a wave before its padded-token
        fraction would exceed ``max_padding_ratio``. Every suffix is planned
        exactly once; no question identity or prior request is consulted.
        """

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if strategy not in {"fixed", "padding_aware"}:
            raise ValueError("strategy must be fixed or padding_aware")
        if not 0.0 <= max_padding_ratio <= 1.0:
            raise ValueError("max_padding_ratio must be between 0 and 1")
        if any(length < 1 for length in lengths):
            raise ValueError("suffix lengths must be positive")
        if not lengths:
            return []
        if batch_size == 1:
            return [[index] for index in range(len(lengths))]

        order = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
        if strategy == "fixed":
            return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]

        waves: List[List[int]] = []
        wave: List[int] = []
        useful = 0
        for index in order:
            candidate = wave + [index]
            candidate_useful = useful + lengths[index]
            padded = lengths[index] * len(candidate)
            padding_ratio = (padded - candidate_useful) / padded
            if wave and (len(candidate) > batch_size or padding_ratio > max_padding_ratio):
                waves.append(wave)
                wave = [index]
                useful = lengths[index]
            else:
                wave = candidate
                useful = candidate_useful
        if wave:
            waves.append(wave)
        return waves

    @staticmethod
    def _cache_from_state(entry, state, meta):
        factory = getattr(type(entry), "from_state", None)
        if callable(factory):
            return factory(state, meta)
        clone = copy.copy(entry)
        clone.state = state
        clone.meta_state = meta
        return clone

    @staticmethod
    def _cache_views(prompt_cache, count, *, copy_arrays=False):
        import mlx.core as mx

        states = [entry.state for entry in prompt_cache]
        metadata = [copy.deepcopy(entry.meta_state) for entry in prompt_cache]
        return [
            [
                MLXBackend._cache_from_state(
                    entry,
                    MLXBackend._copy_tree(state, mx) if copy_arrays else state,
                    copy.deepcopy(meta),
                )
                for entry, state, meta in zip(prompt_cache, states, metadata)
            ]
            for _ in range(count)
        ]

    def _suffix_restricted_logprobs(self, ids, wanted, prompt_cache):
        """Score one complete suffix without modifying the prefix snapshot."""
        import mlx.core as mx

        head = self._restricted_head()
        if head is None:
            # The compatibility path advances its cache one token at a time,
            # so it needs independent arrays rather than lightweight views.
            cache = self._cache_views(prompt_cache, 1, copy_arrays=True)[0]
            return self._restricted_logprobs(ids, wanted, prompt_cache=cache)

        # A multi-token cache update concatenates into new arrays, leaving the
        # shared prefix arrays untouched. A one-token update is in-place and
        # therefore receives an actual copy.
        cache = self._cache_views(prompt_cache, 1, copy_arrays=len(ids) == 1)[0]
        _, hidden_model, _ = head
        hidden = hidden_model(mx.array([ids]), cache=cache)[0, -1, :]
        selected = self._selected_logprobs(hidden, wanted, head, mx)
        mx.eval(selected)
        return np.asarray(selected.tolist(), dtype=np.float64)

    def _batch_restricted_logprobs(self, suffix_ids, wanted, prompt_cache):
        import mlx.core as mx
        from mlx_lm.generate import _merge_caches

        lengths = [len(ids) for ids in suffix_ids]
        width = max(lengths)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        pad_id = 0 if pad_id is None else int(pad_id)
        tokens = mx.array([ids + [pad_id] * (width - len(ids)) for ids in suffix_ids])
        batch_cache = _merge_caches(self._cache_views(prompt_cache, len(suffix_ids)))
        positions = mx.array([length - 1 for length in lengths])
        rows = mx.arange(len(suffix_ids))
        head = self._restricted_head()
        if head is not None:
            _, hidden_model, _ = head
            hidden = hidden_model(tokens, cache=batch_cache)[rows, positions, :]
            selected = self._selected_logprobs(hidden, wanted, head, mx)
        else:
            logits = self.model(tokens, cache=batch_cache)[rows, positions, :]
            selected = logits[:, mx.array(list(wanted))] - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(selected)
        return [np.asarray(row, dtype=np.float64) for row in selected.tolist()]

    def _score_suffixes(self, suffix_ids, wanted, prompt_cache):
        batch_size = self._effective_suffix_batch_size(prompt_cache, len(suffix_ids))
        if batch_size == 1:
            values = [self._suffix_restricted_logprobs(ids, wanted, prompt_cache) for ids in suffix_ids]
            useful = sum(len(ids) for ids in suffix_ids)
            return values, batch_size, {
                "suffix_waves": len(suffix_ids),
                "useful_suffix_tokens": useful,
                "padded_suffix_tokens": useful,
                "padding_ratio": 0.0,
            }

        values = [None] * len(suffix_ids)
        lengths = [len(ids) for ids in suffix_ids]
        waves = self.plan_suffix_waves(
            lengths,
            batch_size,
            strategy=self.suffix_batch_strategy,
            max_padding_ratio=self.max_padding_ratio,
        )
        padded_tokens = 0
        useful_tokens = sum(lengths)
        for indices in waves:
            padded_tokens += max(lengths[index] for index in indices) * len(indices)
            rows = self._batch_restricted_logprobs([suffix_ids[index] for index in indices], wanted, prompt_cache)
            for index, row in zip(indices, rows):
                values[index] = row
            # `_batch_restricted_logprobs` has now released its merged branch
            # cache. Drop MLX's unused allocation cache before constructing the
            # next wave; active model weights and the transcript KV snapshot
            # remain live.
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        return values, batch_size, {
            "suffix_waves": len(waves),
            "useful_suffix_tokens": useful_tokens,
            "padded_suffix_tokens": padded_tokens,
            "padding_ratio": (
                (padded_tokens - useful_tokens) / padded_tokens if padded_tokens else 0.0
            ),
        }

    @staticmethod
    def _model_logits(output):
        """Normalize mlx-lm model return shapes to the logits array."""

        return getattr(output, "logits", output)

    def _numeric_candidate_scores(self, root_logits, candidate_ids, prompt_cache):
        """Accumulate full-vocabulary log probabilities for known suffixes.

        Candidates are bucketed by exact token length.  Every bucket is then
        evaluated in memory-bounded waves from lightweight views of the same
        question-prefix cache.  The first candidate token is read from the one
        shared root distribution; only the remaining tokens require branch
        forwards.
        """

        import mlx.core as mx
        from mlx_lm.generate import _merge_caches

        if any(not ids for ids in candidate_ids):
            raise ValueError("numeric candidate suffixes must tokenize to at least one token")
        root_log_normalizer = mx.logsumexp(root_logits)
        root_values = [root_logits[int(ids[0])] - root_log_normalizer for ids in candidate_ids]
        scores = [None] * len(candidate_ids)
        buckets = {}
        for index, ids in enumerate(candidate_ids):
            buckets.setdefault(len(ids), []).append(index)

        effective_sizes = []
        waves = 0
        for length, indices in sorted(buckets.items()):
            if length == 1:
                mx.eval([root_values[index] for index in indices])
                for index in indices:
                    scores[index] = float(root_values[index].item())
                continue
            batch_size = self._effective_suffix_batch_size(prompt_cache, len(indices))
            effective_sizes.append(batch_size)
            for start in range(0, len(indices), batch_size):
                wave = indices[start : start + batch_size]
                # Equal-length bucketing makes this a rectangular teacher-forced
                # batch without padding, so no candidate sees artificial tokens.
                input_ids = [candidate_ids[index][:-1] for index in wave]
                targets = [candidate_ids[index][1:] for index in wave]
                batch_cache = _merge_caches(self._cache_views(prompt_cache, len(wave)))
                logits = self._model_logits(self.model(mx.array(input_ids), cache=batch_cache))
                tail_scores = []
                positions = mx.arange(length - 1)
                for row, target_ids in enumerate(targets):
                    row_logits = logits[row]
                    chosen = row_logits[positions, mx.array(target_ids)]
                    tail_scores.append(mx.sum(chosen - mx.logsumexp(row_logits, axis=-1)))
                combined = [root_values[index] + tail for index, tail in zip(wave, tail_scores)]
                mx.eval(combined)
                for index, value in zip(wave, combined):
                    scores[index] = float(value.item())
                waves += 1
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
        return np.asarray(scores, dtype=np.float64), effective_sizes, waves, len(buckets)

    def next_token_logprobs(
        self,
        prompts: Sequence[str],
        token_ids: Sequence[Sequence[int]],
    ) -> List[np.ndarray]:
        """Return full-vocabulary-normalized log probabilities for requested tokens."""
        if len(prompts) != len(token_ids):
            raise ValueError("prompts and token_ids must have the same length")
        out: List[np.ndarray] = []
        for prompt, wanted in zip(prompts, token_ids):
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if not ids:
                raise ValueError("cannot score an empty token sequence")
            out.append(self._restricted_logprobs(ids, wanted))
        return out

    def score_shared(self, groups, token_ids) -> List[List[np.ndarray]]:
        """Score suffixes from one cached transcript prefill.

        Groups with the same textual prefix share one evaluated cache snapshot,
        even when their requested label-token order differs (the two L0
        Yes/No phrasings). A tokenization boundary mismatch falls back to the
        ordinary full-prompt path instead of changing the model input.
        """
        from mlx_lm.models.cache import make_prompt_cache

        started = time.perf_counter()
        results: List[List[Optional[np.ndarray]]] = [[None] * len(suffixes) for _, suffixes in groups]
        plans = []
        fallback = []
        for group_index, (prefix, suffixes) in enumerate(groups):
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
            suffix_ids = [self._encode_suffix(suffix) for suffix in suffixes]
            exact = all(
                self._boundary_is_exact(prefix, prefix_ids, suffix, ids) for suffix, ids in zip(suffixes, suffix_ids)
            )
            if exact:
                plans.append((group_index, prefix, prefix_ids, suffix_ids))
            else:
                self.shared_fallbacks += 1
                fallback.extend((group_index, i, prefix + suffix) for i, suffix in enumerate(suffixes))
        tokenization_seconds = time.perf_counter() - started

        fallback_started = time.perf_counter()
        if fallback:
            values = self.next_token_logprobs(
                [text for _, _, text in fallback],
                [token_ids[group_index] for group_index, _, _ in fallback],
            )
            for (group_index, suffix_index, _), value in zip(fallback, values):
                results[group_index][suffix_index] = value
        fallback_seconds = time.perf_counter() - fallback_started

        snapshots = self._request_prefix_caches
        if snapshots is None:
            snapshots = {}
        prefill_seconds = 0.0
        suffix_seconds = 0.0
        effective_batch_sizes = []
        packing_profiles = []
        for group_index, prefix, prefix_ids, suffix_ids in plans:
            if prefix not in snapshots:
                cache = make_prompt_cache(self.model)
                prefill_started = time.perf_counter()
                self._prefill_cache(prefix_ids, cache)
                prefill_seconds += time.perf_counter() - prefill_started
                snapshots[prefix] = cache
            cache = snapshots[prefix]
            suffix_started = time.perf_counter()
            values, effective_batch_size, packing = self._score_suffixes(
                suffix_ids, token_ids[group_index], cache
            )
            suffix_seconds += time.perf_counter() - suffix_started
            effective_batch_sizes.append(effective_batch_size)
            packing_profiles.append(packing)
            for suffix_index, value in enumerate(values):
                results[group_index][suffix_index] = value
        self.last_profile = {
            "tokenization_s": tokenization_seconds,
            "prefill_s": prefill_seconds,
            "suffix_scoring_s": suffix_seconds,
            "fallback_s": fallback_seconds,
            "total_s": time.perf_counter() - started,
            "shared_suffixes": sum(len(ids) for _, _, _, ids in plans),
            "fallback_suffixes": len(fallback),
            "configured_suffix_batch_size": self.suffix_batch_size,
            "auto_suffix_batching": self.auto_suffix_batching,
            "auto_suffix_batch_cap": self.auto_suffix_batch_cap,
            "effective_suffix_batch_size": (min(effective_batch_sizes) if effective_batch_sizes else 0),
            "suffix_batch_strategy": self.suffix_batch_strategy,
            "max_padding_ratio": self.max_padding_ratio,
            "request_local_plan_cache": self.request_local_plan_cache,
            "cache_branching": "request_local_copy_on_write",
            "suffix_waves": sum(item["suffix_waves"] for item in packing_profiles),
            "useful_suffix_tokens": sum(
                item["useful_suffix_tokens"] for item in packing_profiles
            ),
            "padded_suffix_tokens": sum(
                item["padded_suffix_tokens"] for item in packing_profiles
            ),
            "padding_ratio": (
                sum(item["padded_suffix_tokens"] for item in packing_profiles)
                - sum(item["useful_suffix_tokens"] for item in packing_profiles)
            )
            / max(1, sum(item["padded_suffix_tokens"] for item in packing_profiles)),
            "restricted_projection": self._restricted_head() is not None,
            "projection_normalization": (
                "requested_labels" if self._restricted_head() is not None else "full_vocabulary"
            ),
            "prefix_cache_bytes": max(
                (self._cache_nbytes(cache) or 0 for cache in snapshots.values()),
                default=0,
            ),
            "suffix_token_cache_entries": len(self._suffix_token_cache),
        }
        self.profile_history.append(dict(self.last_profile))
        return results  # type: ignore[return-value]

    def score_numeric_shared(self, groups) -> List[np.ndarray]:
        """Score bracketed numeric answer suffixes from shared state KV.

        Each input group is ``(state_prefix, question_suffix, candidates)``.
        The state is prefetched once per request, the question suffix is
        evaluated once, and equal-token-length candidates are teacher-forced
        in parallel from that question snapshot.
        """

        from mlx_lm.models.cache import make_prompt_cache

        started = time.perf_counter()
        encoded = []
        for prefix, question_suffix, candidates in groups:
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
            question_ids = self._encode_suffix(question_suffix)
            candidate_ids = [self._encode_suffix(candidate) for candidate in candidates]
            if not self._boundary_is_exact(prefix, prefix_ids, question_suffix, question_ids):
                raise ValueError("numeric state/question tokenization boundary is not exact")
            prompt = prefix + question_suffix
            prompt_ids = prefix_ids + question_ids
            if any(
                self.tokenizer.encode(prompt + candidate, add_special_tokens=False)
                != prompt_ids + ids
                for candidate, ids in zip(candidates, candidate_ids)
            ):
                raise ValueError("numeric prompt/candidate tokenization boundary is not exact")
            encoded.append((prefix, prefix_ids, question_ids, candidate_ids))
        tokenization_seconds = time.perf_counter() - started

        snapshots = self._request_prefix_caches
        if snapshots is None:
            snapshots = {}
        transcript_prefill_seconds = 0.0
        question_prefill_seconds = 0.0
        candidate_seconds = 0.0
        effective_sizes = []
        candidate_waves = 0
        length_buckets = 0
        results = []
        for prefix, prefix_ids, question_ids, candidate_ids in encoded:
            if prefix not in snapshots:
                transcript_cache = make_prompt_cache(self.model)
                prefill_started = time.perf_counter()
                self._prefill_cache(prefix_ids, transcript_cache)
                transcript_prefill_seconds += time.perf_counter() - prefill_started
                snapshots[prefix] = transcript_cache
            transcript_cache = snapshots[prefix]
            # Appending a multi-token question allocates new cache storage, so
            # the request's transcript snapshot remains reusable by later
            # runtime questions.
            question_cache = self._cache_views(transcript_cache, 1)[0]
            question_started = time.perf_counter()
            root_logits = self._last_logits(question_ids, prompt_cache=question_cache)
            question_prefill_seconds += time.perf_counter() - question_started

            candidate_started = time.perf_counter()
            values, sizes, waves, buckets = self._numeric_candidate_scores(
                root_logits, candidate_ids, question_cache
            )
            candidate_seconds += time.perf_counter() - candidate_started
            effective_sizes.extend(sizes)
            candidate_waves += waves
            length_buckets += buckets
            results.append(values)

        total_seconds = time.perf_counter() - started
        self.last_profile = {
            "readout": "numeric_suffix",
            "tokenization_s": tokenization_seconds,
            "transcript_prefill_s": transcript_prefill_seconds,
            "question_prefill_s": question_prefill_seconds,
            "prefill_s": transcript_prefill_seconds + question_prefill_seconds,
            "suffix_scoring_s": candidate_seconds,
            "fallback_s": 0.0,
            "total_s": total_seconds,
            "shared_suffixes": len(groups),
            "fallback_suffixes": 0,
            "numeric_candidates": sum(len(group[2]) for group in groups),
            "numeric_candidate_waves": candidate_waves,
            "numeric_length_buckets": length_buckets,
            "configured_suffix_batch_size": self.suffix_batch_size,
            "auto_suffix_batching": self.auto_suffix_batching,
            "auto_suffix_batch_cap": self.auto_suffix_batch_cap,
            "effective_suffix_batch_size": min(effective_sizes) if effective_sizes else 0,
            "restricted_projection": False,
            "projection_normalization": "full_vocabulary",
            "prefix_cache_bytes": max(
                (self._cache_nbytes(cache) or 0 for cache in snapshots.values()), default=0
            ),
            "suffix_token_cache_entries": len(self._suffix_token_cache),
        }
        self.profile_history.append(dict(self.last_profile))
        return results
