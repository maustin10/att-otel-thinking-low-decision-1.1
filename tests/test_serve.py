from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from askatt_system1.sprint3 import THOUGHT_CLOSE, THOUGHT_EMPTY
from askatt_system1.sprint3_vllm import VLLMHTTPClient, serve_systemone_vllm
from serve import DEFAULT_MODEL_LABEL, LowDecisionService, load_frozen_config


class _FakeTokenizer:
    _VOCAB = {"A": 10, "B": 11, "C": 12, "Yes": 20, "No": 21, "0": 30, "1": 31}
    _INV = {v: k for k, v in _VOCAB.items()}

    def apply_chat_template(self, messages, *, enable_thinking=False, tokenize=False, add_generation_prompt=True):
        sys_txt = messages[0]["content"]
        usr_txt = messages[1]["content"]
        tag = "<|think|>\n" if enable_thinking else ""
        tail = "" if enable_thinking else THOUGHT_EMPTY
        return f"<bos><|turn>system\n{tag}{sys_txt}<turn|>\n<|turn>user\n{usr_txt}<turn|>\n<|turn>model\n{tail}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._VOCAB:
            return [self._VOCAB[text]]
        return [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._INV.get(i, "?") for i in ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return 101 if token == THOUGHT_CLOSE else -1


class _FakeVLLMClient(VLLMHTTPClient):
    def __init__(self, *, fast_top_lp: dict[str, float], delib_top_lp: dict[str, float], delib_chunks: list[tuple[str, str, int]]):
        super().__init__("http://fake-vllm")
        self.fast_top_lp = fast_top_lp
        self.delib_top_lp = delib_top_lp
        self.delib_chunks = list(delib_chunks)
        self.calls: list[dict] = []

    def completions(self, body: dict) -> dict:
        self.calls.append(body)
        if body.get("max_tokens") == 1 and "allowed_token_ids" in body:
            lp_map = self.fast_top_lp if body["model"] == "otel-v06" else self.delib_top_lp
            return {
                "choices": [{"text": "A", "logprobs": {"top_logprobs": [lp_map]}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 1},
            }
        text, finish_reason, ctok = self.delib_chunks.pop(0) if self.delib_chunks else ("step done", "stop", 40)
        return {
            "choices": [{"text": text, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 260, "completion_tokens": ctok},
        }


SAMPLE_PAYLOAD = {
    "model": DEFAULT_MODEL_LABEL,
    "state": {"amount": 650, "limit": 500, "expedited": True},
    "questions": {
        "decision": {
            "type": "choice",
            "instructions": "Which action applies?",
            "criteria": {"approve": "Allow", "deny": "Block", "review": "Escalate"},
        }
    },
}


def test_load_frozen_low_config():
    cfg = load_frozen_config(ROOT / "config" / "frozen_sprint4c_v2_acc.json")
    assert cfg.mode == "a0_selective_think"
    assert cfg.max_think_tokens == 768
    assert cfg.deer_probe_interval == 96
    assert cfg.gate_threshold == 0.4
    assert cfg.gate_model is not None
    assert cfg.think_adapter_path == "otel-think-v2"


def test_low_decision_service_uses_frozen_config_and_stop_token_id():
    cfg = load_frozen_config(ROOT / "config" / "frozen_sprint4c_v2_acc.json")
    client = _FakeVLLMClient(
        fast_top_lp={"A": -0.6, "B": -0.8, "C": -3.0},
        delib_top_lp={"A": -10.0, "B": -0.0001, "C": -10.0},
        delib_chunks=[("amount 650 > 500 -> B", "length", 96)],
    )
    svc = LowDecisionService("http://fake", _FakeTokenizer(), default_config=cfg, client=client)
    resp, meta = svc.evaluate(SAMPLE_PAYLOAD)
    assert resp["model"] == DEFAULT_MODEL_LABEL
    assert resp["answers"]["decision"]["choice"] == "deny"
    assert meta["sprint3"]["escalated_questions"] == ["decision"]
    gen_calls = [c for c in client.calls if c.get("max_tokens") == 96]
    assert len(gen_calls) == 1
    assert gen_calls[0]["model"] == "otel-think-v2"
    assert gen_calls[0]["stop_token_ids"] == [101]


def test_systemone_loopback_server_health_and_decide():
    cfg = load_frozen_config(ROOT / "config" / "frozen_sprint4c_v2_acc.json")
    client = _FakeVLLMClient(
        fast_top_lp={"A": -0.00001, "B": -15.0, "C": -16.0},
        delib_top_lp={"A": -0.00001, "B": -15.0, "C": -16.0},
        delib_chunks=[],
    )
    svc = LowDecisionService("http://fake", _FakeTokenizer(), default_config=cfg, client=client)
    srv = serve_systemone_vllm(svc, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as h:
            assert json.loads(h.read().decode("utf-8")) == {"status": "ok"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/systemone",
            data=json.dumps(SAMPLE_PAYLOAD).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8"))
        assert body["model"] == DEFAULT_MODEL_LABEL
        assert body["answers"]["decision"]["choice"] == "approve"
        assert body["answers"]["decision"]["level"] == "L0"
    finally:
        srv.shutdown()
        srv.server_close()
