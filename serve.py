from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from askatt_system1.sprint3 import Sprint3Config
from askatt_system1.sprint3_vllm import Sprint3VLLMService, VLLMRouteMap, serve_systemone_vllm


DEFAULT_MODEL_LABEL = "AT&T OTel thinking-low decision 1.1"


def clear_proxy_env() -> None:
    for proxy_var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(proxy_var, None)


def load_frozen_config(config_path: Path) -> Sprint3Config:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    valid_keys = set(Sprint3Config().to_dict().keys())
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return Sprint3Config(**filtered)


class LowDecisionService(Sprint3VLLMService):
    def __init__(
        self,
        base_url: str,
        tokenizer: Any,
        *,
        default_config: Sprint3Config,
        routes: VLLMRouteMap | None = None,
        served_model_label: str = DEFAULT_MODEL_LABEL,
        api_key: str = "EMPTY",
        timeout_s: float = 180.0,
        client: Any = None,
    ) -> None:
        super().__init__(
            base_url,
            tokenizer,
            default_config=default_config,
            routes=routes,
            api_key=api_key,
            timeout_s=timeout_s,
            client=client,
        )
        self.served_model_label = served_model_label

    def evaluate(
        self,
        payload: dict[str, Any],
        config: Sprint3Config | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = config if config is not None else self.default_config
        resp, meta = super().evaluate(payload, config=cfg)
        resp["model"] = payload.get("model") or self.served_model_label
        return resp, meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Loopback /v1/systemone server for AT&T OTel thinking-low decision 1.1"
    )
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "frozen_sprint4c_v2_acc.json"),
    )
    parser.add_argument("--fast-adapter", default="otel-v06")
    parser.add_argument("--think-adapter", default="otel-think-v2")
    parser.add_argument("--model-label", default=DEFAULT_MODEL_LABEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--clear-proxy", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.clear_proxy:
        clear_proxy_env()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    default_cfg = load_frozen_config(Path(args.config))
    routes = VLLMRouteMap(
        fast_model=args.fast_adapter,
        think_v2_model=args.think_adapter,
    )
    svc = LowDecisionService(
        args.vllm_url,
        tokenizer,
        default_config=default_cfg,
        routes=routes,
        served_model_label=args.model_label,
        api_key=args.api_key,
        timeout_s=args.timeout_s,
    )
    srv = serve_systemone_vllm(svc, host=args.host, port=args.port)
    print(
        f"Serving {args.model_label} (/v1/systemone) on http://{args.host}:{args.port} -> {args.vllm_url}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()


if __name__ == "__main__":
    main()
