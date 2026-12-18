"""Sprint 3: Same-KV Selective Deliberation (System X + StartLux AutoThink pattern)
on immutable Gemma 4 26B-A4B + v06/adapter-300.

Key design properties:
  1. Single-KV-cache System X execution: prefills the state ONCE using Gemma 4's
     `<|think|>` system header.
       - Fast System 1 pass (0 generated tokens): appends `<|channel>thought\n<channel|>`
         and scores legal-option logits at exact A0 speed across K=2 cyclic shifts.
       - Deliberative System 2 pass (selective): clones the ALREADY-WARM state KV cache
         (zero second prefill!), feeds the question suffix with an open
         `<|channel>thought\n` channel, decodes native Gemma 4 reasoning up to
         `max_think_tokens` (stopping immediately at `<channel|>`), and extracts
         the exact restricted L0 legal-option probability distribution right after
         `<channel|>` — 100% strict schema validity, zero brittle text parsing.
  2. Free uncertainty / disagreement diagnostics from the fast pass (`fast_margin`,
     `fast_top1_p`, `order_flip`, `perm_tvd`, `state_tokens`) drive selective
     escalation so easy/routine items never pay deliberation latency.
  3. Supports clean ablations:
       - `mode="a0_std"` (exact archived A0 baseline)
       - `mode="think_hdr_fast"` (0-token fast pass with `<|think|>` system header)
       - `mode="same_kv_selective"` (fast pass + selective Same-KV native deliberation)
       - `mode="same_kv_always"` (always run Same-KV native deliberation)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np

from anyjev.calibrate.permute import cyclic_shifts, flip_rate_across_perms, marginalize
from anyjev.readout import (
    DEFAULT_SYSTEM,
    SPLIT_SENTINEL,
    PromptSpec,
    build_prompt,
    label_ids_for_perm,
    resolve_labels,
)
from .engine import AnyJevEngine
from .service import AskATTSystem1Service, _confidence, _rounded_distribution
from .sprint1 import apply_temperature


THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_CLOSE = "<channel|>"
THOUGHT_EMPTY = THOUGHT_OPEN + THOUGHT_CLOSE


def _softmax_np(logits: Sequence[float]) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - float(np.max(arr))
    ex = np.exp(arr)
    return ex / float(np.sum(ex))


def render_chat_parts_thinking(
    tokenizer,
    spec: PromptSpec,
    *,
    open_thought: bool = False,
) -> tuple[str, str]:
    """Render Gemma 4 chat template with `enable_thinking=True` split at state boundary.

    Returns `(prefix, suffix)` where `prefix` is IDENTICAL between `open_thought=False`
    (fast 0-token pass ending in `<|channel>thought\\n<channel|>`) and `open_thought=True`
    (Same-KV deliberative pass ending in `<|channel>thought\\n`).
    """
    tail = THOUGHT_OPEN if open_thought else THOUGHT_EMPTY

    def _apply(user_text: str) -> str:
        messages = [
            {"role": "system", "content": spec.system},
            {"role": "user", "content": user_text},
        ]
        rendered = tokenizer.apply_chat_template(
            messages, enable_thinking=True, tokenize=False, add_generation_prompt=True
        )
        # Some templates don't append `<|channel>thought\n`; normalize cleanly.
        if rendered.endswith(THOUGHT_EMPTY):
            rendered = rendered[: -len(THOUGHT_EMPTY)]
        elif rendered.endswith(THOUGHT_OPEN):
            rendered = rendered[: -len(THOUGHT_OPEN)]
        return rendered + tail

    if spec.split < 0:
        return _apply(spec.user), ""
    marked = _apply(spec.user[: spec.split] + SPLIT_SENTINEL + spec.user[spec.split :])
    if marked.count(SPLIT_SENTINEL) != 1:
        return _apply(spec.user), ""
    prefix, suffix = marked.split(SPLIT_SENTINEL)
    return prefix, suffix


def fast_pass_diagnostics(
    p_canon_per_perm: Sequence[Sequence[float]],
    merged_probs: Sequence[float],
) -> dict[str, float]:
    """Compute free uncertainty & permutation-disagreement signals from the fast pass."""
    p = np.asarray(merged_probs, dtype=np.float64)
    p = np.clip(p, 1e-30, 1.0)
    p = p / float(np.sum(p))
    order = np.sort(p)[::-1]
    top1 = float(order[0])
    top2 = float(order[1]) if order.size > 1 else 1e-30
    log_margin = float(math.log(max(top1, 1e-30) / max(top2, 1e-30)))
    entropy = float(-np.sum(p * np.log(p)) / math.log(max(int(p.size), 2)))

    perm_arr = [np.asarray(row, dtype=np.float64) for row in p_canon_per_perm]
    if len(perm_arr) >= 2:
        tvds = [
            0.5 * float(np.sum(np.abs(perm_arr[i] - perm_arr[j])))
            for i in range(len(perm_arr))
            for j in range(i + 1, len(perm_arr))
        ]
        perm_tvd = float(max(tvds))
        winners = {int(np.argmax(row)) for row in perm_arr}
        order_flip = 1.0 if len(winners) > 1 else 0.0
    else:
        perm_tvd = 0.0
        order_flip = 0.0

    return {
        "fast_top1_p": top1,
        "fast_log_margin": log_margin,
        "fast_norm_entropy": entropy,
        "perm_tvd": perm_tvd,
        "order_flip": order_flip,
    }


def blend_distributions(
    fast_probs: Sequence[float],
    delib_probs: Sequence[float],
    delib_weight: float,
) -> list[float]:
    """Log-linear blend of fast and deliberative probabilities; weight=1.0 is pure deliberative."""
    if not (0.0 <= delib_weight <= 1.0):
        raise ValueError("delib_weight must be in [0, 1]")
    pf = np.clip(np.asarray(fast_probs, dtype=np.float64), 1e-30, 1.0)
    pf /= float(np.sum(pf))
    pd = np.clip(np.asarray(delib_probs, dtype=np.float64), 1e-30, 1.0)
    pd /= float(np.sum(pd))
    if delib_weight == 0.0:
        return pf.tolist()
    if delib_weight == 1.0:
        return pd.tolist()
    log_b = (1.0 - delib_weight) * np.log(pf) + delib_weight * np.log(pd)
    log_b -= float(np.max(log_b))
    out = np.exp(log_b)
    return (out / float(np.sum(out))).tolist()


@dataclass(frozen=True)
class Sprint3Config:
    """Configuration for Sprint 3 Same-KV Selective Deliberation."""

    mode: str = "same_kv_selective"  # "a0_std" | "think_hdr_fast" | "same_kv_selective" | "same_kv_always"
    max_think_tokens: int = 512
    # Escalation trigger thresholds (for mode="same_kv_selective"):
    # Escalates if ANY active condition holds:
    #   - fast_log_margin < margin_threshold
    #   - trigger_on_order_flip and order_flip > 0
    #   - perm_tvd > perm_tvd_threshold
    #   - min_state_tokens > 0 and state_tokens >= min_state_tokens and fast_log_margin < long_margin_threshold
    margin_threshold: float = 4.5
    trigger_on_order_flip: bool = True
    perm_tvd_threshold: float = 0.08
    min_state_tokens: int = 0
    long_margin_threshold: float = 8.0
    # Fusion & post-deliberation behavior:
    delib_blend_weight: float = 1.0
    only_use_delib_if_closed: bool = False
    truncated_blend_weight: float | None = None
    concise_thinking_instruction: str | None = None
    think_adapter_path: str | None = None
    model_path: str | None = None
    # DEER dynamic early-exit L0 convergence probe (disabled when deer_probe_interval <= 0):
    deer_probe_interval: int = 0
    deer_min_tokens: int = 128
    deer_conf_threshold: float = 0.99
    deer_patience: int = 2
    deer_instant_conf: float = 0.999
    # Optional learned A0 error-detector logistic gate (pure NumPy, JSON-serializable):
    gate_model: dict[str, Any] | None = None
    gate_threshold: float = 0.5
    # Optional Option-E lossless speculative decoding (MLX draft_model, e.g. small Google Gemma 4):
    draft_model_path: str | None = None
    num_draft_tokens: int = 4
    use_lora_during_thinking: bool = True
    delib_temperature: float = 1.0
    fast_temperature: float = 1.0
    max_permutations: int = 2
    adaptive_noul: bool = True
    adaptive_noul_margin: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "max_think_tokens": self.max_think_tokens,
            "margin_threshold": self.margin_threshold,
            "trigger_on_order_flip": self.trigger_on_order_flip,
            "perm_tvd_threshold": self.perm_tvd_threshold,
            "min_state_tokens": self.min_state_tokens,
            "long_margin_threshold": self.long_margin_threshold,
            "delib_blend_weight": self.delib_blend_weight,
            "only_use_delib_if_closed": self.only_use_delib_if_closed,
            "truncated_blend_weight": self.truncated_blend_weight,
            "concise_thinking_instruction": self.concise_thinking_instruction,
            "think_adapter_path": self.think_adapter_path,
            "model_path": self.model_path,
            "deer_probe_interval": self.deer_probe_interval,
            "deer_min_tokens": self.deer_min_tokens,
            "deer_conf_threshold": self.deer_conf_threshold,
            "deer_patience": self.deer_patience,
            "deer_instant_conf": self.deer_instant_conf,
            "gate_model": self.gate_model,
            "gate_threshold": self.gate_threshold,
            "draft_model_path": self.draft_model_path,
            "num_draft_tokens": self.num_draft_tokens,
            "use_lora_during_thinking": self.use_lora_during_thinking,
            "delib_temperature": self.delib_temperature,
            "fast_temperature": self.fast_temperature,
            "max_permutations": self.max_permutations,
            "adaptive_noul": self.adaptive_noul,
            "adaptive_noul_margin": self.adaptive_noul_margin,
        }


THINKING_EFFORT_ALIASES: dict[str, str] = {
    "off": "off",
    "none": "off",
    "a": "off",
    "low": "low",
    "b": "low",
    "fast": "low",
    "high_18pct": "high_18pct",
    "fast_high": "high_18pct",
    "c": "high_18pct",
    "high": "high",
    "d": "high",
    "high_spec": "high_spec",
    "e": "high_spec",
}


def resolve_thinking_effort(
    effort: str,
    *,
    system1_root: Any = None,
    model_path: str | None = None,
    draft_model_path: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Sprint3Config:
    """Resolve an AT&T OTeL Thinking Decision effort preset (`off` | `low` | `high_18pct` | `high` | `high_spec`).

    Loads the exact SHA-256 frozen JSON configs from disk when present so every preset
    uses the verified non-JevBench-selected adapters and learned gate weights.
    """
    import json as _json
    from pathlib import Path as _Path

    norm = THINKING_EFFORT_ALIASES.get(str(effort).strip().lower())
    if norm is None:
        raise ValueError(f"Unsupported thinking_effort: {effort!r}. Expected one of {sorted(set(THINKING_EFFORT_ALIASES.values()))}")

    root = _Path(system1_root) if system1_root is not None else _Path(__file__).resolve().parents[2]
    data: dict[str, Any]

    if norm == "off":
        data = Sprint3Config(mode="a0_std").to_dict()
    elif norm == "low":
        p = root / "outputs/sprint4-dev/frozen_sprint4c_v2_acc.json"
        if p.exists():
            data = _json.loads(p.read_text(encoding="utf-8"))
        else:
            data = Sprint3Config(
                mode="a0_selective_think",
                max_think_tokens=768,
                deer_probe_interval=96,
                deer_min_tokens=96,
                truncated_blend_weight=0.5,
                gate_threshold=0.4,
            ).to_dict()
    elif norm == "high_18pct":
        p_gate = root / "outputs/sprint4-dev/frozen_sprint4c_v2_acc.json"
        gate_model = _json.loads(p_gate.read_text(encoding="utf-8")).get("gate_model") if p_gate.exists() else None
        p_hi = root / "outputs/sprint35-dev/frozen_sprint35_config.json"
        data = _json.loads(p_hi.read_text(encoding="utf-8")) if p_hi.exists() else Sprint3Config(mode="a0_selective_think").to_dict()
        data.update(
            {
                "mode": "a0_selective_think",
                "max_think_tokens": 1536,
                "deer_probe_interval": 0,
                "truncated_blend_weight": 0.5,
                "gate_model": gate_model,
                "gate_threshold": 0.68,
                "perm_tvd_threshold": 2.0,
            }
        )
    elif norm in {"high", "high_spec"}:
        p = root / "outputs/sprint35-dev/frozen_sprint35_config.json"
        if p.exists():
            data = _json.loads(p.read_text(encoding="utf-8"))
        else:
            data = Sprint3Config(
                mode="a0_selective_think",
                max_think_tokens=1536,
                margin_threshold=9.8,
                perm_tvd_threshold=0.05,
                truncated_blend_weight=0.5,
            ).to_dict()
        if norm == "high_spec":
            data["draft_model_path"] = draft_model_path or data.get("draft_model_path")
            data["num_draft_tokens"] = int(data.get("num_draft_tokens") or 4)
    else:
        raise ValueError(norm)

    if model_path is not None:
        data["model_path"] = str(model_path)
    if draft_model_path is not None:
        data["draft_model_path"] = str(draft_model_path)
    if overrides:
        valid_keys = set(Sprint3Config().to_dict().keys())
        for k, v in overrides.items():
            if k in valid_keys and v is not None:
                data[k] = v
    return Sprint3Config(**data)


def resolve_request_config(
    payload: dict[str, Any],
    default_config: Sprint3Config,
    *,
    system1_root: Any = None,
) -> Sprint3Config:
    """Resolve per-request `thinking_effort` / `max_think_tokens` / `gate_threshold` overrides."""
    if not isinstance(payload, dict):
        return default_config
    effort = payload.get("thinking_effort")
    if effort is None and isinstance(payload.get("model"), str):
        ml = payload["model"].strip().lower()
        for suffix, eff in (
            ("-high-18pct", "high_18pct"),
            ("-high-spec", "high_spec"),
            ("-high", "high"),
            ("-low", "low"),
            ("-off", "off"),
        ):
            if ml.endswith(suffix):
                effort = eff
                break
    overrides: dict[str, Any] = {}
    if payload.get("max_think_tokens") is not None:
        overrides["max_think_tokens"] = int(payload["max_think_tokens"])
    if payload.get("gate_threshold") is not None:
        overrides["gate_threshold"] = float(payload["gate_threshold"])
    if payload.get("draft_model_path") is not None:
        overrides["draft_model_path"] = str(payload["draft_model_path"])

    if effort is not None:
        return resolve_thinking_effort(
            str(effort),
            system1_root=system1_root,
            model_path=default_config.model_path,
            draft_model_path=overrides.get("draft_model_path", default_config.draft_model_path),
            overrides=overrides,
        )
    if overrides:
        merged = default_config.to_dict()
        merged.update(overrides)
        return Sprint3Config(**merged)
    return default_config


GATE_FEATURE_NAMES: tuple[str, ...] = (
    "fast_log_margin",
    "fast_norm_entropy",
    "order_flip",
    "perm_tvd",
    "perm_std_max",
    "answer_mass",
    "log_state_tokens",
    "n_options",
    "is_noul",
    "is_score",
)


def extract_gate_features(
    diag: dict[str, float],
    state_tokens: int,
    n_options: int = 2,
    qtype: str = "choice",
) -> dict[str, float]:
    """Extract portable, zero-extra-cost A0 features for the learned error-detector gate."""
    return {
        "fast_log_margin": float(diag.get("fast_log_margin", 0.0)),
        "fast_norm_entropy": float(diag.get("fast_norm_entropy", 0.0)),
        "order_flip": float(diag.get("order_flip", 0.0)),
        "perm_tvd": float(diag.get("perm_tvd", 0.0)),
        "perm_std_max": float(diag.get("perm_std_max", 0.0)),
        "answer_mass": float(diag.get("answer_mass", 1.0)),
        "log_state_tokens": float(math.log1p(max(0, int(state_tokens)))),
        "n_options": float(max(2, int(n_options))),
        "is_noul": 1.0 if qtype == "noul" else 0.0,
        "is_score": 1.0 if qtype == "score" else 0.0,
    }


def score_learned_gate(
    features: dict[str, float],
    gate_model: dict[str, Any],
) -> float:
    """Evaluate a serialized standardized logistic regression model -> P(A0 error)."""
    names = gate_model["feature_names"]
    means = gate_model["means"]
    stds = gate_model["stds"]
    weights = gate_model["weights"]
    z = float(gate_model["intercept"])
    for name, mu, sd, w in zip(names, means, stds, weights):
        x = float(features.get(name, 0.0))
        z += float(w) * ((x - float(mu)) / max(float(sd), 1e-8))
    if z >= 0.0:
        return float(1.0 / (1.0 + math.exp(-z)))
    ez = math.exp(z)
    return float(ez / (1.0 + ez))


class _DeerTracker:
    """Track consecutive L0 convergence probes during DEER early-exit deliberation."""

    def __init__(
        self,
        *,
        min_tokens: int = 128,
        conf_threshold: float = 0.99,
        patience: int = 2,
        instant_conf: float = 0.999,
    ) -> None:
        self.min_tokens = max(1, int(min_tokens))
        self.conf_threshold = float(conf_threshold)
        self.patience = max(1, int(patience))
        self.instant_conf = float(instant_conf)
        self._last_winner: int | None = None
        self._streak: int = 0

    def update(self, n_tokens: int, probs: Sequence[float]) -> bool:
        if n_tokens < self.min_tokens:
            return False
        arr = np.asarray(probs, dtype=np.float64)
        winner = int(np.argmax(arr))
        top1 = float(arr[winner])
        if self.instant_conf < 1.0 and top1 >= self.instant_conf:
            return True
        if top1 >= self.conf_threshold:
            if winner == self._last_winner:
                self._streak += 1
            else:
                self._last_winner = winner
                self._streak = 1
            return self._streak >= self.patience
        self._last_winner = None
        self._streak = 0
        return False


def effective_delib_weight(closed: bool, cfg: Sprint3Config) -> float | None:
    """Return the blend weight for a deliberative pass, or None to keep fast A0."""
    if closed:
        return cfg.delib_blend_weight
    if cfg.truncated_blend_weight is not None:
        return None if cfg.truncated_blend_weight <= 0.0 else cfg.truncated_blend_weight
    if cfg.only_use_delib_if_closed:
        return None
    return cfg.delib_blend_weight


def should_escalate(
    diag: dict[str, float],
    state_tokens: int,
    cfg: Sprint3Config,
    *,
    n_options: int = 2,
    qtype: str = "choice",
) -> tuple[bool, str | None]:
    """Decide whether a question escalates to native Gemma 4 deliberation."""
    if cfg.mode in {"a0_std", "think_hdr_fast"}:
        return False, None
    if cfg.mode == "same_kv_always":
        return True, "always"
    if cfg.mode not in {"same_kv_selective", "a0_selective_think"}:
        raise ValueError(f"unsupported Sprint3 mode: {cfg.mode!r}")

    if cfg.gate_model is not None:
        feats = extract_gate_features(diag, state_tokens, n_options=n_options, qtype=qtype)
        p_err = score_learned_gate(feats, cfg.gate_model)
        if p_err >= cfg.gate_threshold:
            return True, f"learned_gate:{p_err:.3f}"
        if cfg.trigger_on_order_flip and diag.get("order_flip", 0.0) > 0.0:
            return True, f"order_flip:{diag['order_flip']:.2f}"
        return False, None

    if diag["fast_log_margin"] < cfg.margin_threshold:
        return True, f"low_margin:{diag['fast_log_margin']:.3f}"
    if cfg.trigger_on_order_flip and diag["order_flip"] > 0.0:
        return True, f"order_flip:{diag['order_flip']:.2f}"
    if diag["perm_tvd"] > cfg.perm_tvd_threshold:
        return True, f"perm_tvd:{diag['perm_tvd']:.3f}"
    if (
        cfg.min_state_tokens > 0
        and state_tokens >= cfg.min_state_tokens
        and diag["fast_log_margin"] < cfg.long_margin_threshold
    ):
        return True, f"long_state_margin:{state_tokens}:{diag['fast_log_margin']:.3f}"
    return False, None


class Sprint3Service:
    """True Same-KV Selective Deliberation service wrapping AskATTSystem1Service + MLX Gemma 4."""

    def __init__(
        self,
        service: AskATTSystem1Service,
        config: Sprint3Config | None = None,
    ) -> None:
        self.service = service
        self.config = config or Sprint3Config()
        self._lora_modules: list[tuple[str, Any, float]] | None = None
        self._base_lora_snapshot: dict[str, tuple[Any, Any, float]] | None = None
        self._think_adapter_cache: dict[str, dict[str, tuple[Any, Any, float]]] = {}
        self._draft_model_cache: dict[str, Any] = {}

    def _load_draft_model(self, draft_model_path: str):
        from pathlib import Path
        from mlx_lm import load as mlx_load

        resolved = str(Path(draft_model_path).resolve())
        if resolved not in self._draft_model_cache:
            draft_model, _ = mlx_load(resolved)
            draft_model.eval()
            self._draft_model_cache[resolved] = draft_model
        return self._draft_model_cache[resolved]

    def _collect_lora_modules(self, model) -> list[tuple[str, Any, float]]:
        if self._lora_modules is None:
            mods = []
            for name, mod in model.named_modules():
                if hasattr(mod, "lora_a") and hasattr(mod, "lora_b") and hasattr(mod, "scale"):
                    mods.append((name, mod, float(mod.scale)))
            self._lora_modules = mods
        return self._lora_modules

    def _ensure_base_lora_snapshot(self, model) -> dict[str, tuple[Any, Any, float]]:
        if self._base_lora_snapshot is None:
            import mlx.core as mx

            snap = {
                name: (mx.array(mod.lora_a), mx.array(mod.lora_b), orig_scale)
                for name, mod, orig_scale in self._collect_lora_modules(model)
            }
            mx.eval([x for pair in snap.values() for x in pair[:2]])
            self._base_lora_snapshot = snap
        return self._base_lora_snapshot

    def _load_think_adapter_snapshot(self, model, adapter_path: str) -> dict[str, tuple[Any, Any, float]]:
        from pathlib import Path
        import json as _json
        import mlx.core as mx

        resolved = str(Path(adapter_path).resolve())
        if resolved not in self._think_adapter_cache:
            self._ensure_base_lora_snapshot(model)
            ad_dir = Path(resolved)
            weights_file = ad_dir / "adapters.safetensors"
            if not weights_file.exists():
                raise FileNotFoundError(f"think_adapter_path missing adapters.safetensors: {ad_dir}")
            raw = mx.load(str(weights_file))
            cfg_file = ad_dir / "adapter_config.json"
            scale_override = None
            if cfg_file.exists():
                acfg = _json.loads(cfg_file.read_text(encoding="utf-8"))
                scale_override = acfg.get("lora_parameters", {}).get("scale")
            snap: dict[str, tuple[Any, Any, float]] = {}
            for name, _, orig_scale in self._collect_lora_modules(model):
                ka = f"{name}.lora_a"
                kb = f"{name}.lora_b"
                if ka not in raw or kb not in raw:
                    raise KeyError(f"think adapter missing LoRA weights for module {name!r}")
                snap[name] = (
                    raw[ka],
                    raw[kb],
                    float(scale_override) if scale_override is not None else orig_scale,
                )
            mx.eval([x for pair in snap.values() for x in pair[:2]])
            self._think_adapter_cache[resolved] = snap
        return self._think_adapter_cache[resolved]

    def _apply_lora_snapshot(self, model, snap: dict[str, tuple[Any, Any, float]]) -> None:
        for name, mod, _ in self._collect_lora_modules(model):
            a, b, sc = snap[name]
            mod.lora_a = a
            mod.lora_b = b
            mod.scale = sc

    def _set_lora_enabled(self, model, enabled: bool) -> None:
        for _, mod, orig_scale in self._collect_lora_modules(model):
            mod.scale = orig_scale if enabled else 0.0

    @staticmethod
    def _score_closing_ids(backend, branch_cache, closing_ids: list[int], wanted_token_ids: list[int]) -> np.ndarray:
        """Feed `closing_ids` into `branch_cache` and extract exact restricted L0 logprobs."""
        import mlx.core as mx
        from anyjev.backends.mlx import MLXBackend

        head = backend._restricted_head()
        if head is not None:
            _, hidden_model, _ = head
            hidden = hidden_model(mx.array([closing_ids], dtype=mx.int32), cache=branch_cache)[0, -1, :]
            sel = MLXBackend._selected_logprobs(hidden, wanted_token_ids, head, mx)
            mx.eval(sel)
            return np.asarray(sel.tolist(), dtype=np.float64)
        final_logits = backend.model(mx.array([closing_ids], dtype=mx.int32), cache=branch_cache)[0, -1, :]
        mx.eval(final_logits)
        sel = final_logits[mx.array(list(wanted_token_ids), dtype=mx.int32)].astype(mx.float32)
        sel = sel - mx.logsumexp(sel)
        return np.asarray(sel.tolist(), dtype=np.float64)

    @staticmethod
    def _deliberate_from_prefix_cache(
        backend,
        prefix_cache,
        suffix_ids: list[int],
        wanted_token_ids: list[int],
        *,
        max_think_tokens: int,
        clone_cache: bool = True,
        deer_probe_interval: int = 0,
        deer_min_tokens: int = 128,
        deer_conf_threshold: float = 0.99,
        deer_patience: int = 2,
        deer_instant_conf: float = 0.999,
        draft_model: Any = None,
        num_draft_tokens: int = 4,
        full_prompt_ids: list[int] | None = None,
    ) -> tuple[np.ndarray, int, bool, str]:
        """Advance a warm prefix KV cache through native Gemma 4 thought tokens up to
        `<channel|>`, and return restricted L0 legal-option logprobs (position order).

        Supports:
          - Pipelined `mlx_lm.generate.generate_step`
          - Optional lossless Option-E `speculative_generate_step` when `draft_model` is provided
          - Optional zero-copy DEER L0 convergence probing (`trim_prompt_cache` in ~25 ms)
        """
        import mlx.core as mx
        from mlx_lm.generate import generate_step, speculative_generate_step
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
        from anyjev.backends.mlx import MLXBackend

        tok = backend.tokenizer
        model = backend.model
        channel_end_id = int(tok.convert_tokens_to_ids(THOUGHT_CLOSE))
        eos_ids = set(getattr(tok, "eos_token_ids", None) or {1, 106, 50})
        closing_ids = tok.encode("\n", add_special_tokens=False) + [channel_end_id]

        branch_cache = (
            MLXBackend._cache_views(prefix_cache, 1, copy_arrays=True)[0]
            if clone_cache
            else prefix_cache
        )
        gen_ids: list[int] = []
        closed = False
        ans_logprobs = None

        # Option E: Lossless speculative decoding (when draft_model is provided & DEER is off)
        if draft_model is not None and deer_probe_interval <= 0 and full_prompt_ids is not None:
            m_cache = make_prompt_cache(model)
            d_cache = make_prompt_cache(draft_model)
            if can_trim_prompt_cache(m_cache) and can_trim_prompt_cache(d_cache):
                spec_cache = m_cache + d_cache
                gen = speculative_generate_step(
                    mx.array(full_prompt_ids, dtype=mx.int32),
                    model,
                    draft_model,
                    num_draft_tokens=max(1, int(num_draft_tokens)),
                    max_tokens=max_think_tokens + 1,
                    sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
                    prompt_cache=spec_cache,
                )
                for tok_id, _, _ in gen:
                    nxt = int(tok_id)
                    if nxt == channel_end_id:
                        closed = True
                        try:
                            _, ans_logprobs, _ = next(gen)
                        except StopIteration:
                            ans_logprobs = None
                        break
                    if nxt in eos_ids or len(gen_ids) >= max_think_tokens:
                        break
                    gen_ids.append(nxt)
                branch_cache = m_cache
                if ans_logprobs is not None:
                    mx.eval(ans_logprobs)
                    sel = ans_logprobs[mx.array(list(wanted_token_ids), dtype=mx.int32)].astype(mx.float32)
                    sel = sel - mx.logsumexp(sel)
                    logprobs = np.asarray(sel.tolist(), dtype=np.float64)
                    thought_preview = tok.decode(gen_ids[:80]) if gen_ids else ""
                    return logprobs, len(gen_ids), closed, thought_preview
                logprobs = Sprint3Service._score_closing_ids(backend, branch_cache, closing_ids, wanted_token_ids)
                thought_preview = tok.decode(gen_ids[:80]) if gen_ids else ""
                return logprobs, len(gen_ids), closed, thought_preview

        if deer_probe_interval <= 0:
            gen = generate_step(
                mx.array(suffix_ids, dtype=mx.int32),
                model,
                max_tokens=max_think_tokens + 1,
                sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
                prompt_cache=branch_cache,
            )
            for tok_id, _ in gen:
                nxt = int(tok_id)
                if nxt == channel_end_id:
                    closed = True
                    try:
                        _, ans_logprobs = next(gen)
                    except StopIteration:
                        ans_logprobs = None
                    break
                if nxt in eos_ids or len(gen_ids) >= max_think_tokens:
                    break
                gen_ids.append(nxt)
        else:
            # Chunked DEER generation: generate up to `deer_probe_interval` tokens per chunk,
            # probe `\n<channel|>` via zero-copy trim_prompt_cache, and exit early on convergence!
            tracker = _DeerTracker(
                min_tokens=deer_min_tokens,
                conf_threshold=deer_conf_threshold,
                patience=deer_patience,
                instant_conf=deer_instant_conf,
            )
            cur_input = list(suffix_ids)
            while len(gen_ids) < max_think_tokens:
                remaining = max_think_tokens - len(gen_ids)
                chunk_budget = min(deer_probe_interval, remaining)
                # Note: generate_step prefetches 1 extra token when continuing, so request
                # chunk_budget tokens cleanly (no lookahead leak when stopping at chunk_budget!).
                chunk_toks: list[int] = []
                hit_end = False
                gen = generate_step(
                    mx.array(cur_input, dtype=mx.int32),
                    model,
                    max_tokens=chunk_budget + 1,
                    sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
                    prompt_cache=branch_cache,
                )
                for tok_id, _ in gen:
                    nxt = int(tok_id)
                    if nxt == channel_end_id:
                        closed = True
                        hit_end = True
                        try:
                            _, ans_logprobs = next(gen)
                        except StopIteration:
                            ans_logprobs = None
                        break
                    if nxt in eos_ids:
                        hit_end = True
                        break
                    chunk_toks.append(nxt)
                    gen_ids.append(nxt)
                    if len(chunk_toks) >= chunk_budget:
                        break

                if hit_end or len(gen_ids) >= max_think_tokens:
                    break

                # Note: generate_step's lookahead already fed `chunk_toks[-1]` into `branch_cache`!
                # Wait: because `chunk_toks[-1]` is already in `branch_cache`, the next chunk would
                # normally start from the token predicted AFTER `chunk_toks[-1]`. To keep exact token
                # continuity after trimming our probe, trim 1 token (`chunk_toks[-1]`) only if we
                # aren't probing, OR simpler: peek `\n<channel|>` on top of `branch_cache` (which holds
                # all `gen_ids`), then trim `len(closing_ids)` AND pass `[chunk_toks[-1]]`? Wait:
                # `chunk_toks[-1]` IS already in `branch_cache`, so trimming `len(closing_ids) + 1`
                # and setting `cur_input = [chunk_toks[-1]]` is 100% exact!
                if len(gen_ids) >= deer_min_tokens:
                    if can_trim_prompt_cache(branch_cache):
                        probe_lp = Sprint3Service._score_closing_ids(
                            backend, branch_cache, closing_ids, wanted_token_ids
                        )
                        probe_probs = _softmax_np(probe_lp)
                        if tracker.update(len(gen_ids), probe_probs):
                            thought_preview = tok.decode(gen_ids[:80]) if gen_ids else ""
                            return probe_lp, len(gen_ids), True, thought_preview
                        trim_prompt_cache(branch_cache, len(closing_ids) + 1)
                        cur_input = [chunk_toks[-1]]
                    else:
                        # Past RotatingKVCache window (>= 1024): clone for lossless probe
                        probe_cache = MLXBackend._cache_views(branch_cache, 1, copy_arrays=True)[0]
                        probe_lp = Sprint3Service._score_closing_ids(
                            backend, probe_cache, closing_ids, wanted_token_ids
                        )
                        probe_probs = _softmax_np(probe_lp)
                        if tracker.update(len(gen_ids), probe_probs):
                            thought_preview = tok.decode(gen_ids[:80]) if gen_ids else ""
                            return probe_lp, len(gen_ids), True, thought_preview
                        # Pull the next token cleanly from the generator's already-prefetched step
                        try:
                            nxt_tok, _ = next(gen)
                            nxt_i = int(nxt_tok)
                            if nxt_i == channel_end_id:
                                closed = True
                                break
                            if nxt_i in eos_ids:
                                break
                            gen_ids.append(nxt_i)
                            cur_input = [nxt_i]
                        except StopIteration:
                            break
                else:
                    if can_trim_prompt_cache(branch_cache):
                        trim_prompt_cache(branch_cache, 1)
                        cur_input = [chunk_toks[-1]]
                    else:
                        try:
                            nxt_tok, _ = next(gen)
                            nxt_i = int(nxt_tok)
                            if nxt_i == channel_end_id:
                                closed = True
                                break
                            if nxt_i in eos_ids:
                                break
                            gen_ids.append(nxt_i)
                            cur_input = [nxt_i]
                        except StopIteration:
                            break

        if ans_logprobs is not None:
            mx.eval(ans_logprobs)
            sel = ans_logprobs[mx.array(list(wanted_token_ids), dtype=mx.int32)].astype(mx.float32)
            sel = sel - mx.logsumexp(sel)
            logprobs = np.asarray(sel.tolist(), dtype=np.float64)
            thought_preview = tok.decode(gen_ids[:80]) if gen_ids else ""
            return logprobs, len(gen_ids), closed, thought_preview

        logprobs = Sprint3Service._score_closing_ids(backend, branch_cache, closing_ids, wanted_token_ids)
        thought_preview = tok.decode(gen_ids[:80]) if gen_ids else ""
        return logprobs, len(gen_ids), closed, thought_preview

    def evaluate(
        self,
        payload: dict[str, Any],
        config: Sprint3Config | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = config if config is not None else resolve_request_config(payload, self.config)
        if cfg.mode == "a0_std":
            resp, meta = self.service.evaluate(payload)
            meta["sprint3"] = {
                "mode": "a0_std",
                "escalated_questions": [],
                "details": {},
            }
            return resp, meta

        if cfg.mode == "a0_selective_think":
            return self._evaluate_a0_selective_think(payload, cfg)

        engine = self.service.engine
        if not isinstance(engine, AnyJevEngine) or engine.backend_kind != "mlx":
            raise ValueError("Sprint3Service requires a local MLX AnyJevEngine")

        state, questions, originals = self.service._validate_and_compile(payload, numeric_readout=False)

        with engine._lock:
            engine._load()
            backend = engine._raw_backend
            assert backend is not None
            tok = backend.tokenizer
            from mlx_lm.models.cache import make_prompt_cache
            import mlx.core as mx

            started = time.perf_counter()
            self._set_lora_enabled(backend.model, True)

            # Build all typed questions and prefill the shared state prefix ONCE!
            typed = [engine._to_anyjev_question(q, numeric=False) for q in questions]
            # First prefix determines the shared `<bos><|turn>system\n<|think|>\n...State:\n<STATE>\n\n` cache.
            prefix_caches: dict[str, tuple[Any, list[int]]] = {}
            answers: dict[str, dict[str, Any]] = {}
            escalated_ids: list[str] = []
            details: dict[str, Any] = {}
            total_think_tokens = 0
            prefill_tokens_total = 0

            try:
                for q_spec, jq in zip(questions, typed):
                    labels, label_ids = resolve_labels(tok, jq)
                    all_perms = [[0, 1], [1, 0]] if jq.kind == "noul" else cyclic_shifts(jq.k)
                    perms = all_perms[: max(1, min(cfg.max_permutations, len(all_perms)))]

                    # Prepare fast-pass prompts (0 generated tokens) sharing the `<|think|>` prefix.
                    fast_specs = [build_prompt(state, jq, p, DEFAULT_SYSTEM, labels) for p in perms]
                    fast_parts = [render_chat_parts_thinking(tok, sp, open_thought=False) for sp in fast_specs]
                    prefix_text = fast_parts[0][0]
                    if prefix_text not in prefix_caches:
                        p_ids = tok.encode(prefix_text, add_special_tokens=False)
                        p_cache = make_prompt_cache(backend.model)
                        backend._prefill_cache(p_ids, p_cache)
                        prefix_caches[prefix_text] = (p_cache, p_ids)
                        prefill_tokens_total += len(p_ids)
                    prefix_cache, prefix_ids = prefix_caches[prefix_text]

                    # Adaptive Noul on fast pass: score perm 0 first; only score perm 1 if uncertain.
                    p_pos_rows: list[np.ndarray] = []
                    used_perms: list[list[int]] = []
                    for p_idx, (perm, (pre, suf)) in enumerate(zip(perms, fast_parts)):
                        assert pre == prefix_text
                        suf_ids = backend._encode_suffix(suf)
                        wanted = label_ids_for_perm(jq, label_ids, perm)
                        lp = backend._suffix_restricted_logprobs(suf_ids, wanted, prefix_cache)
                        p_pos = _softmax_np(lp)
                        p_pos_rows.append(p_pos)
                        used_perms.append(perm)
                        if (
                            jq.kind == "noul"
                            and cfg.adaptive_noul
                            and p_idx == 0
                            and len(perms) > 1
                        ):
                            top_s = np.sort(p_pos)[::-1]
                            lm = math.log(max(float(top_s[0]), 1e-30) / max(float(top_s[1]), 1e-30))
                            if lm >= cfg.adaptive_noul_margin:
                                break

                    p_pos_arr = np.stack(p_pos_rows)
                    fast_probs = marginalize(p_pos_arr, used_perms, "mean").tolist()
                    # Canonical per-perm probabilities for exact TVD / flip diagnostics
                    canon_per_perm = []
                    for row, perm in zip(p_pos_rows, used_perms):
                        if jq.kind == "noul":
                            canon_per_perm.append(row.tolist())
                        else:
                            c = np.zeros(jq.k, dtype=np.float64)
                            for pos_j, opt_i in enumerate(perm):
                                c[opt_i] = row[pos_j]
                            canon_per_perm.append(c.tolist())

                    diag = fast_pass_diagnostics(canon_per_perm, fast_probs)
                    do_esc, esc_reason = should_escalate(diag, len(prefix_ids), cfg)

                    final_probs = apply_temperature(fast_probs, cfg.fast_temperature)
                    delib_info: dict[str, Any] = {
                        "fast_probs": fast_probs,
                        "diag": diag,
                        "escalated": do_esc,
                        "reason": esc_reason,
                        "state_tokens": len(prefix_ids),
                    }

                    if do_esc:
                        # Reuse the EXACT SAME warm `prefix_cache` with open `<|channel>thought\n`!
                        _, delib_suf = render_chat_parts_thinking(tok, fast_specs[0], open_thought=True)
                        delib_suf_ids = backend._encode_suffix(delib_suf)
                        wanted0 = label_ids_for_perm(jq, label_ids, perms[0])
                        if not cfg.use_lora_during_thinking:
                            self._set_lora_enabled(backend.model, False)
                        try:
                            d_lp, n_think, closed, preview = self._deliberate_from_prefix_cache(
                                backend,
                                prefix_cache,
                                delib_suf_ids,
                                wanted0,
                                max_think_tokens=cfg.max_think_tokens,
                            )
                        finally:
                            if not cfg.use_lora_during_thinking:
                                self._set_lora_enabled(backend.model, True)
                        total_think_tokens += n_think
                        d_pos = _softmax_np(d_lp)
                        delib_probs = marginalize(d_pos[None, :], [perms[0]], "mean").tolist()
                        delib_probs_cal = apply_temperature(delib_probs, cfg.delib_temperature)
                        delib_info.update(
                            {
                                "delib_probs": delib_probs,
                                "think_tokens": n_think,
                                "closed": closed,
                                "thought_preview": preview,
                            }
                        )
                        if closed or not cfg.only_use_delib_if_closed:
                            final_probs = blend_distributions(
                                final_probs, delib_probs_cal, cfg.delib_blend_weight
                            )
                            escalated_ids.append(q_spec.question_id)

                    details[q_spec.question_id] = delib_info

                    if q_spec.kind == "noul":
                        answers[q_spec.question_id] = {
                            "type": "noul",
                            "noul": round(float(final_probs[0]), 12),
                            "level": "L0",
                        }
                    elif q_spec.kind == "choice":
                        opt_labels = list(q_spec.options)
                        dist = _rounded_distribution(opt_labels, final_probs)
                        winner = max(opt_labels, key=dist.__getitem__)
                        answers[q_spec.question_id] = {
                            "type": "choice",
                            "choice": winner,
                            "probabilities": dist,
                            "confidence": round(_confidence(dist.values()), 12),
                            "level": "L0",
                        }
                    else:
                        sc_labels = [str(i) for i in range(len(q_spec.options))]
                        dist = _rounded_distribution(sc_labels, final_probs)
                        expected = sum(i * dist[str(i)] for i in range(len(sc_labels)))
                        answers[q_spec.question_id] = {
                            "type": "score",
                            "score": round(expected, 12),
                            "legend": originals[q_spec.question_id]["criteria"],
                            "probabilities": dist,
                            "confidence": round(_confidence(dist.values()), 12),
                            "level": "L0",
                        }
            finally:
                self._set_lora_enabled(backend.model, True)
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

            elapsed = time.perf_counter() - started
            response = {
                "model": engine.model_name,
                "answers": answers,
                "usage": {
                    "input_tokens": prefill_tokens_total,
                    "output_tokens": total_think_tokens,
                },
                "askatt": {
                    "version": "0.8-sprint3",
                    "backend": "mlx",
                    "level": "L0",
                    "sprint3": {
                        "mode": cfg.mode,
                        "escalated_questions": escalated_ids,
                        "total_think_tokens": total_think_tokens,
                    },
                },
            }
            meta = {
                "inference_seconds": elapsed,
                "sprint3": {
                    "mode": cfg.mode,
                    "escalated_questions": escalated_ids,
                    "total_think_tokens": total_think_tokens,
                    "details": details,
                },
            }
            return response, meta

    def _evaluate_a0_selective_think(
        self,
        payload: dict[str, Any],
        cfg: Sprint3Config,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run exact unmodified A0 as the fast pass (enable_thinking=False), capture its
        free K=2 permutation-disagreement signals (`order_flip_l0`, `raw_l0_tvd`), and
        escalate ONLY uncertain items to Gemma 4 native `<|think|>` + restricted L0 readout.
        """
        started = time.perf_counter()
        model_value = payload.get("model") if isinstance(payload, dict) else None
        requested_model = model_value.strip().lower() if isinstance(model_value, str) else ""
        version = next(
            (
                candidate
                for candidate in ("0.8", "0.7", "0.6", "0.5", "0.4", "0.3", "0.2", "0.1")
                if requested_model.endswith(f"v{candidate}")
            ),
            "0.8",
        )
        state, questions, originals = self.service._validate_and_compile(payload, numeric_readout=False)
        engine = self.service.engine
        if not isinstance(engine, AnyJevEngine) or engine.backend_kind != "mlx":
            raise ValueError("a0_selective_think requires a local MLX AnyJevEngine")

        # Fast pass: exact unmodified A0 engine.decide(), preserving full K=2 diagnostics!
        base_decisions, meta = engine.decide(state, questions, version=version)
        by_id = {d.question_id: d for d in base_decisions}
        input_tokens = int(meta.get("input_tokens", 0))

        answers: dict[str, dict[str, Any]] = {}
        to_escalate: list[tuple[Any, list[float], dict[str, float], str]] = []
        details: dict[str, Any] = {}

        for q_spec in questions:
            dec = by_id[q_spec.question_id]
            fast_probs = [float(v) for v in dec.probabilities]
            if q_spec.kind == "noul":
                answers[q_spec.question_id] = {
                    "type": "noul",
                    "noul": round(fast_probs[0], 12),
                    "level": dec.level,
                }
            elif q_spec.kind == "choice":
                opt_labels = list(q_spec.options)
                dist = _rounded_distribution(opt_labels, fast_probs)
                winner = max(opt_labels, key=dist.__getitem__)
                answers[q_spec.question_id] = {
                    "type": "choice",
                    "choice": winner,
                    "probabilities": dist,
                    "confidence": round(_confidence(dist.values()), 12),
                    "level": dec.level,
                }
            else:
                sc_labels = [str(i) for i in range(len(q_spec.options))]
                dist = _rounded_distribution(sc_labels, fast_probs)
                expected = sum(i * dist[str(i)] for i in range(len(sc_labels)))
                answers[q_spec.question_id] = {
                    "type": "score",
                    "score": round(expected, 12),
                    "legend": originals[q_spec.question_id]["criteria"],
                    "probabilities": dist,
                    "confidence": round(_confidence(dist.values()), 12),
                    "level": dec.level,
                }

            diag = fast_pass_diagnostics([fast_probs], fast_probs)
            # Fold in exact free K=2 permutation-disagreement diagnostics from A0!
            src_diag = getattr(dec, "diagnostics", None) or {}
            diag["order_flip"] = float(src_diag.get("order_flip_l0", 0.0))
            diag["perm_tvd"] = float(src_diag.get("raw_l0_tvd", 0.0))
            diag["perm_std_max"] = float(src_diag.get("permutation_std_max", 0.0))
            diag["answer_mass"] = float(src_diag.get("answer_mass", 1.0))
            n_opts = 2 if q_spec.kind == "noul" else len(q_spec.options)
            do_esc, reason = should_escalate(
                diag, input_tokens, cfg, n_options=n_opts, qtype=q_spec.kind
            )
            details[q_spec.question_id] = {
                "fast_probs": fast_probs,
                "diag": diag,
                "escalated": do_esc,
                "reason": reason,
                "state_tokens": input_tokens,
            }
            if do_esc:
                to_escalate.append((q_spec, fast_probs, diag, reason or "escalated"))

        resp: dict[str, Any] = {
            "model": engine.model_name,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            "askatt": {
                "version": version,
                "backend": meta.get("backend", "mlx"),
                "level": meta.get("level", "L0"),
                "prior": meta.get("prior", "none"),
                "shared_prefix": meta.get("shared_prefix", True),
            },
        }
        if not to_escalate:
            meta["inference_seconds"] = time.perf_counter() - started
            meta["sprint3"] = {
                "mode": cfg.mode,
                "escalated_questions": [],
                "total_think_tokens": 0,
                "details": details,
            }
            return resp, meta

        # Run native `<|think|>` deliberation ONLY on the escalated questions,
        # sharing one `<|think|>` state prefix KV cache across all of them.
        escalated_ids: list[str] = []
        total_think_tokens = 0
        think_system = (
            f"{DEFAULT_SYSTEM}\n{cfg.concise_thinking_instruction}"
            if cfg.concise_thinking_instruction
            else DEFAULT_SYSTEM
        )
        clone_cache = len(to_escalate) > 1
        with engine._lock:
            engine._load()
            backend = engine._raw_backend
            assert backend is not None
            tok = backend.tokenizer
            from mlx_lm.models.cache import make_prompt_cache
            import mlx.core as mx

            prefix_caches: dict[str, tuple[Any, list[int]]] = {}
            swapped_think_adapter = False
            draft_model = (
                self._load_draft_model(cfg.draft_model_path)
                if cfg.draft_model_path
                else None
            )
            try:
                if cfg.think_adapter_path:
                    think_snap = self._load_think_adapter_snapshot(backend.model, cfg.think_adapter_path)
                    self._apply_lora_snapshot(backend.model, think_snap)
                    swapped_think_adapter = True
                elif not cfg.use_lora_during_thinking:
                    self._set_lora_enabled(backend.model, False)
                for q_spec, fast_probs, _, _ in to_escalate:
                    jq = engine._to_anyjev_question(q_spec, numeric=False)
                    labels, label_ids = resolve_labels(tok, jq)
                    perm0 = [0, 1] if jq.kind == "noul" else list(range(jq.k))
                    spec = build_prompt(state, jq, perm0, think_system, labels)
                    pre_txt, delib_suf = render_chat_parts_thinking(tok, spec, open_thought=True)
                    if pre_txt not in prefix_caches:
                        p_ids = tok.encode(pre_txt, add_special_tokens=False)
                        p_cache = make_prompt_cache(backend.model)
                        if draft_model is None:
                            backend._prefill_cache(p_ids, p_cache)
                        prefix_caches[pre_txt] = (p_cache, p_ids)
                    p_cache, p_ids = prefix_caches[pre_txt]
                    delib_suf_ids = backend._encode_suffix(delib_suf)
                    wanted0 = label_ids_for_perm(jq, label_ids, perm0)
                    d_lp, n_think, closed, preview = self._deliberate_from_prefix_cache(
                        backend,
                        p_cache,
                        delib_suf_ids,
                        wanted0,
                        max_think_tokens=cfg.max_think_tokens,
                        clone_cache=clone_cache,
                        deer_probe_interval=cfg.deer_probe_interval,
                        deer_min_tokens=cfg.deer_min_tokens,
                        deer_conf_threshold=cfg.deer_conf_threshold,
                        deer_patience=cfg.deer_patience,
                        deer_instant_conf=cfg.deer_instant_conf,
                        draft_model=draft_model,
                        num_draft_tokens=cfg.num_draft_tokens,
                        full_prompt_ids=(p_ids + delib_suf_ids) if draft_model is not None else None,
                    )
                    total_think_tokens += n_think
                    d_pos = _softmax_np(d_lp)
                    delib_probs = marginalize(d_pos[None, :], [perm0], "mean").tolist()
                    delib_probs_cal = apply_temperature(delib_probs, cfg.delib_temperature)
                    details[q_spec.question_id].update(
                        {
                            "delib_probs": delib_probs,
                            "think_tokens": n_think,
                            "closed": closed,
                            "thought_preview": preview,
                        }
                    )
                    eff_w = effective_delib_weight(closed, cfg)
                    if eff_w is not None:
                        final_probs = blend_distributions(
                            apply_temperature(fast_probs, cfg.fast_temperature),
                            delib_probs_cal,
                            eff_w,
                        )
                        escalated_ids.append(q_spec.question_id)
                        if q_spec.kind == "noul":
                            answers[q_spec.question_id] = {
                                "type": "noul",
                                "noul": round(float(final_probs[0]), 12),
                                "level": "L0",
                            }
                        elif q_spec.kind == "choice":
                            opt_labels = list(q_spec.options)
                            dist = _rounded_distribution(opt_labels, final_probs)
                            winner = max(opt_labels, key=dist.__getitem__)
                            answers[q_spec.question_id] = {
                                "type": "choice",
                                "choice": winner,
                                "probabilities": dist,
                                "confidence": round(_confidence(dist.values()), 12),
                                "level": "L0",
                            }
                        else:
                            sc_labels = [str(i) for i in range(len(q_spec.options))]
                            dist = _rounded_distribution(sc_labels, final_probs)
                            expected = sum(i * dist[str(i)] for i in range(len(sc_labels)))
                            answers[q_spec.question_id] = {
                                "type": "score",
                                "score": round(expected, 12),
                                "legend": originals[q_spec.question_id]["criteria"],
                                "probabilities": dist,
                                "confidence": round(_confidence(dist.values()), 12),
                                "level": "L0",
                            }
            finally:
                if swapped_think_adapter and self._base_lora_snapshot is not None:
                    self._apply_lora_snapshot(backend.model, self._base_lora_snapshot)
                else:
                    self._set_lora_enabled(backend.model, True)
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

        resp["answers"] = answers
        resp["usage"] = {
            "input_tokens": input_tokens,
            "output_tokens": total_think_tokens,
        }
        meta["inference_seconds"] = time.perf_counter() - started
        meta["sprint3"] = {
            "mode": cfg.mode,
            "escalated_questions": escalated_ids,
            "total_think_tokens": total_think_tokens,
            "details": details,
        }
        return resp, meta
