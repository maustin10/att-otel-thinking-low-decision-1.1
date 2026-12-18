"""CUDA / vLLM Multi-LoRA Runtime for AT&T OTeL Thinking Decision Models (Options A–E).

Zero MLX dependency — runs on Linux / NVIDIA A100 / RTX PRO 6000 talking to ONE
`vllm serve` process with `--enable-prefix-caching --enable-lora` hosting our 3 exported
PEFT adapters (`otel-v06`, `otel-think-v2`, `otel-think-v1`), plus an optional dedicated
speculative-decoding endpoint (`spec_base_url`) for Option E (`high_spec`).

Implements the exact same algorithm validated on MLX:
  - Stage 1 (Fast Pass, `otel-v06`): K=2 cyclic option shifts via `max_tokens=1`,
    `allowed_token_ids=wanted_ids`, `logprobs=K` + free K=2 diagnostics (`order_flip`,
    `perm_tvd`, `perm_std_max`, `answer_mass`, `fast_log_margin`, `fast_norm_entropy`).
  - Stage 2 (Gate): Exact 10-feature NumPy learned logistic error detector or scalar margin.
  - Stage 3–5 (Deliberation, `otel-think-v2` or `otel-think-v1`):
      * Native Gemma 4 `<|think|>` prompt (`<|channel>thought\\n` open)
      * Chunked DEER early-exit probing (every `deer_probe_interval` tokens; vLLM's
        `--enable-prefix-caching` reuses the thought KV cache automatically!)
      * Exact post-`<channel|>` restricted L0 legal-option readout (`max_tokens=1`,
        `allowed_token_ids=wanted_ids`, `logprobs=K`) + `50/50` truncation safety blend.
  - Built-in `/v1/systemone` HTTP server compatible with `apolinario/decision-index --engine http`.
"""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence
import urllib.request

import numpy as np

from anyjev import Question
from anyjev.calibrate.permute import cyclic_shifts, marginalize
from anyjev.readout import (
    DEFAULT_SYSTEM,
    build_prompt,
    label_ids_for_perm,
    render_chat,
    resolve_labels,
)
from .service import _confidence, _rounded_distribution
from .sprint1 import apply_temperature
from .sprint3 import (
    THOUGHT_CLOSE,
    THOUGHT_OPEN,
    Sprint3Config,
    _DeerTracker,
    blend_distributions,
    effective_delib_weight,
    fast_pass_diagnostics,
    render_chat_parts_thinking,
    resolve_request_config,
    resolve_thinking_effort,
    should_escalate,
)


def _softmax_np(logprobs: Sequence[float]) -> np.ndarray:
    arr = np.asarray(logprobs, dtype=np.float64)
    arr = arr - float(np.max(arr))
    ex = np.exp(arr)
    return ex / float(np.sum(ex))


@dataclass(frozen=True)
class VLLMRouteMap:
    """vLLM served model / LoRA adapter names for each stage."""

    fast_model: str = "otel-v06"
    think_v2_model: str = "otel-think-v2"
    think_v1_model: str = "otel-think-v1"
    spec_model: str = "otel-think-v1-spec"


class VLLMHTTPClient:
    """Minimal stdlib HTTP client for vLLM's OpenAI-compatible `/v1/completions` API."""

    def __init__(self, base_url: str, *, api_key: str = "EMPTY", timeout_s: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def completions(self, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


class Sprint3VLLMService:
    """vLLM Multi-LoRA implementation of AT&T OTeL Thinking Decision (Options A–E)."""

    def __init__(
        self,
        base_url: str,
        tokenizer: Any,
        *,
        default_config: Sprint3Config | None = None,
        routes: VLLMRouteMap | None = None,
        spec_base_url: str | None = None,
        api_key: str = "EMPTY",
        timeout_s: float = 180.0,
        system1_root: Any = None,
        client: VLLMHTTPClient | None = None,
        spec_client: VLLMHTTPClient | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.default_config = default_config or resolve_thinking_effort("low", system1_root=system1_root)
        self.routes = routes or VLLMRouteMap()
        self.system1_root = system1_root
        self.client = client or VLLMHTTPClient(base_url, api_key=api_key, timeout_s=timeout_s)
        self.spec_client = (
            spec_client
            if spec_client is not None
            else (VLLMHTTPClient(spec_base_url, api_key=api_key, timeout_s=timeout_s) if spec_base_url else self.client)
        )

    def _restricted_l0_logprobs(
        self,
        client: VLLMHTTPClient,
        model_name: str,
        prompt_text: str,
        wanted_ids: list[int],
        wanted_labels: list[str],
    ) -> tuple[np.ndarray, int]:
        """Score exact next-token logprobs restricted strictly to `wanted_ids` via vLLM."""
        res = client.completions(
            {
                "model": model_name,
                "prompt": prompt_text,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": len(wanted_ids),
                "echo": False,
                "extra_body": {"allowed_token_ids": [int(i) for i in wanted_ids]},
                "allowed_token_ids": [int(i) for i in wanted_ids],
            }
        )
        usage = res.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        choice = res["choices"][0]
        top_lp_list = (choice.get("logprobs") or {}).get("top_logprobs") or [{}]
        top_map: dict[str, float] = top_lp_list[0] or {}

        # Match each wanted option by decoded label text (exact or stripped)
        decoded_tokens = [self.tokenizer.decode([tid]) for tid in wanted_ids]
        lps = []
        for lbl, dec in zip(wanted_labels, decoded_tokens):
            if dec in top_map:
                lps.append(float(top_map[dec]))
            elif lbl in top_map:
                lps.append(float(top_map[lbl]))
            else:
                matched = next((float(v) for k, v in top_map.items() if k.strip() == lbl.strip()), -30.0)
                lps.append(matched)
        arr = np.asarray(lps, dtype=np.float64)
        arr = arr - float(np.logaddexp.reduce(arr))
        return arr, prompt_tokens

    def _think_model_for(self, cfg: Sprint3Config) -> tuple[VLLMHTTPClient, str]:
        if cfg.draft_model_path:
            return self.spec_client, self.routes.spec_model
        ad = (cfg.think_adapter_path or "").lower()
        if "v2" in ad or "lora-v2" in ad or cfg.deer_probe_interval > 0:
            return self.client, self.routes.think_v2_model
        return self.client, self.routes.think_v1_model

    def _deliberate_vllm(
        self,
        cfg: Sprint3Config,
        open_prompt: str,
        wanted_ids: list[int],
        wanted_labels: list[str],
    ) -> tuple[np.ndarray, int, bool, str]:
        """Generate native Gemma 4 thought tokens via vLLM with optional DEER chunked probing
        (leveraging vLLM automatic prefix caching) and exact post-`<channel|>` L0 readout.
        """
        client, think_model = self._think_model_for(cfg)
        thought_text = ""
        total_tok = 0
        closed = False
        stop_kwargs: dict[str, Any] = {"stop": [THOUGHT_CLOSE]}
        conv = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        if callable(conv):
            close_id = conv(THOUGHT_CLOSE)
            if isinstance(close_id, int) and close_id >= 0:
                stop_kwargs["stop_token_ids"] = [close_id]

        if cfg.deer_probe_interval <= 0:
            res = client.completions(
                {
                    "model": think_model,
                    "prompt": open_prompt,
                    "max_tokens": cfg.max_think_tokens,
                    "temperature": 0.0,
                    **stop_kwargs,
                }
            )
            ch = res["choices"][0]
            thought_text = ch.get("text", "")
            total_tok = int((res.get("usage") or {}).get("completion_tokens", 0))
            closed = (ch.get("finish_reason") == "stop")
        else:
            tracker = _DeerTracker(
                min_tokens=cfg.deer_min_tokens,
                conf_threshold=cfg.deer_conf_threshold,
                patience=cfg.deer_patience,
                instant_conf=cfg.deer_instant_conf,
            )
            while total_tok < cfg.max_think_tokens:
                chunk_budget = min(cfg.deer_probe_interval, cfg.max_think_tokens - total_tok)
                res = client.completions(
                    {
                        "model": think_model,
                        "prompt": open_prompt + thought_text,
                        "max_tokens": chunk_budget,
                        "temperature": 0.0,
                        **stop_kwargs,
                    }
                )
                ch = res["choices"][0]
                chunk_txt = ch.get("text", "")
                chunk_tok = int((res.get("usage") or {}).get("completion_tokens", 0))
                thought_text += chunk_txt
                total_tok += max(chunk_tok, 1 if chunk_txt else 0)

                if ch.get("finish_reason") == "stop":
                    closed = True
                    break
                if total_tok >= cfg.max_think_tokens:
                    break
                if total_tok >= cfg.deer_min_tokens:
                    probe_prompt = open_prompt + thought_text + "\n" + THOUGHT_CLOSE
                    probe_lp, _ = self._restricted_l0_logprobs(
                        client, think_model, probe_prompt, wanted_ids, wanted_labels
                    )
                    if tracker.update(total_tok, _softmax_np(probe_lp)):
                        return probe_lp, total_tok, True, thought_text[:240]

        close_sep = "" if closed else "\n"
        final_prompt = open_prompt + thought_text + close_sep + THOUGHT_CLOSE
        final_lp, _ = self._restricted_l0_logprobs(
            client, think_model, final_prompt, wanted_ids, wanted_labels
        )
        return final_lp, total_tok, closed, thought_text[:240]

    @staticmethod
    def _compile_questions(payload: dict[str, Any]) -> tuple[str, list[tuple[str, Question, dict[str, Any]]]]:
        st_raw = payload["state"]
        state = (
            st_raw
            if isinstance(st_raw, str)
            else json.dumps(st_raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        compiled: list[tuple[str, Question, dict[str, Any]]] = []
        for qid, q in payload["questions"].items():
            qtype = q["type"]
            instr = str(q["instructions"])
            crit = q.get("criteria")
            if crit is not None:
                instr = instr + "\nAllowed answers and rubric: " + json.dumps(crit, ensure_ascii=False)
            if qtype == "noul":
                jq = Question.noul(instr, name=qid)
            elif qtype == "score":
                levels = [
                    x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    for x in crit
                ]
                jq = Question.score(instr, levels=levels, name=qid)
            else:
                jq = Question.choice(instr, list(crit.keys()), name=qid)
            compiled.append((qid, jq, q))
        return state, compiled

    def evaluate(
        self,
        payload: dict[str, Any],
        config: Sprint3Config | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        cfg = config if config is not None else resolve_request_config(
            payload, self.default_config, system1_root=self.system1_root
        )
        state, compiled = self._compile_questions(payload)

        answers: dict[str, dict[str, Any]] = {}
        details: dict[str, Any] = {}
        escalated_ids: list[str] = []
        total_input_tokens = 0
        total_think_tokens = 0

        for qid, jq, orig_q in compiled:
            labels, label_ids = resolve_labels(self.tokenizer, jq)
            all_perms = [[0, 1], [1, 0]] if jq.kind == "noul" else cyclic_shifts(jq.k)
            perms = all_perms[: max(1, min(cfg.max_permutations, len(all_perms)))]

            # Stage 1: Exact immutable A0 fast pass via vLLM (`otel-v06`)
            p_pos_rows: list[np.ndarray] = []
            used_perms: list[list[int]] = []
            q_input_tokens = 0
            for p_idx, perm in enumerate(perms):
                spec = build_prompt(state, jq, perm, DEFAULT_SYSTEM, labels)
                prompt_txt = render_chat(self.tokenizer, spec)
                wanted = label_ids_for_perm(jq, label_ids, perm)
                wanted_lbls = [labels[i] for i in perm] if jq.kind == "noul" else list(labels[: jq.k])
                lp, ptok = self._restricted_l0_logprobs(
                    self.client, self.routes.fast_model, prompt_txt, wanted, wanted_lbls
                )
                if p_idx == 0:
                    q_input_tokens = ptok
                p_pos = _softmax_np(lp)
                p_pos_rows.append(p_pos)
                used_perms.append(perm)
                if jq.kind == "noul" and cfg.adaptive_noul and p_idx == 0 and len(perms) > 1:
                    top_s = np.sort(p_pos)[::-1]
                    lm = math.log(max(float(top_s[0]), 1e-30) / max(float(top_s[1]), 1e-30))
                    if lm >= cfg.adaptive_noul_margin:
                        break

            total_input_tokens = max(total_input_tokens, q_input_tokens)
            fast_probs = marginalize(np.stack(p_pos_rows), used_perms, "mean").tolist()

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
            diag["perm_std_max"] = (
                float(np.std(np.asarray(canon_per_perm, dtype=np.float64), axis=0).max())
                if len(canon_per_perm) >= 2
                else 0.0
            )
            diag["answer_mass"] = 1.0
            do_esc, reason = should_escalate(
                diag, q_input_tokens, cfg, n_options=jq.k, qtype=jq.kind
            )

            final_probs = apply_temperature(fast_probs, cfg.fast_temperature)
            det: dict[str, Any] = {
                "fast_probs": fast_probs,
                "diag": diag,
                "escalated": do_esc,
                "reason": reason,
                "state_tokens": q_input_tokens,
            }

            if do_esc:
                perm0 = perms[0]
                think_sys = (
                    f"{DEFAULT_SYSTEM}\n{cfg.concise_thinking_instruction}"
                    if cfg.concise_thinking_instruction
                    else DEFAULT_SYSTEM
                )
                spec0 = build_prompt(state, jq, perm0, think_sys, labels)
                pre_t, suf_t = render_chat_parts_thinking(self.tokenizer, spec0, open_thought=True)
                wanted0 = label_ids_for_perm(jq, label_ids, perm0)
                wanted0_lbls = [labels[i] for i in perm0] if jq.kind == "noul" else list(labels[: jq.k])
                d_lp, n_think, closed, preview = self._deliberate_vllm(
                    cfg, pre_t + suf_t, wanted0, wanted0_lbls
                )
                total_think_tokens += n_think
                delib_probs = marginalize(_softmax_np(d_lp)[None, :], [perm0], "mean").tolist()
                det.update(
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
                        final_probs, apply_temperature(delib_probs, cfg.delib_temperature), eff_w
                    )
                    escalated_ids.append(qid)

            details[qid] = det

            if jq.kind == "noul":
                answers[qid] = {"type": "noul", "noul": round(float(final_probs[0]), 12), "level": "L0"}
            elif jq.kind == "choice":
                opts = list(orig_q["criteria"].keys())
                dist = _rounded_distribution(opts, final_probs)
                winner = max(opts, key=dist.__getitem__)
                answers[qid] = {
                    "type": "choice",
                    "choice": winner,
                    "probabilities": dist,
                    "confidence": round(_confidence(dist.values()), 12),
                    "level": "L0",
                }
            else:
                sc_labels = [str(i) for i in range(jq.k)]
                dist = _rounded_distribution(sc_labels, final_probs)
                expected = sum(i * dist[str(i)] for i in range(jq.k))
                answers[qid] = {
                    "type": "score",
                    "score": round(expected, 12),
                    "legend": orig_q["criteria"],
                    "probabilities": dist,
                    "confidence": round(_confidence(dist.values()), 12),
                    "level": "L0",
                }

        elapsed = time.perf_counter() - started
        response = {
            "model": payload.get("model", "att-otel-thinking-decision"),
            "answers": answers,
            "usage": {"input_tokens": total_input_tokens, "output_tokens": total_think_tokens},
            "askatt": {
                "version": "0.8-vllm",
                "backend": "vllm",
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


def serve_systemone_vllm(
    service: Sprint3VLLMService,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Start a lightweight `/v1/systemone` HTTP server for `apolinario/decision-index --engine http`."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in {"/v1/systemone", "/v1/decide", "/v1/decisions"}:
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if "thinking_effort" not in payload and self.headers.get("X-Thinking-Effort"):
                payload["thinking_effort"] = self.headers["X-Thinking-Effort"]
            resp, _ = service.evaluate(payload)
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server
