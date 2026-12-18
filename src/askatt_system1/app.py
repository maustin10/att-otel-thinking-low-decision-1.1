"""FastAPI application for AskATT System1, including v0.8 experiments."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse

from .engine import DecisionEngine, engine_from_env
from .service import AskATTSystem1Service, RequestValidationError


def _contains_mlx_backend(engine: DecisionEngine) -> bool:
    if getattr(engine, "backend_kind", None) == "mlx":
        return True
    return any(
        getattr(getattr(engine, child, None), "backend_kind", None) == "mlx"
        for child in ("student", "teacher")
    )


def create_app(engine: DecisionEngine | None = None) -> FastAPI:
    active_engine = engine or engine_from_env()
    service = AskATTSystem1Service(active_engine)
    # MLX Metal streams are thread-local. FastAPI may otherwise run readiness
    # and inference in different worker threads, leaving the loaded stream
    # unavailable at request time. One dedicated executor also makes access to
    # the shared local GPU models explicitly serial.
    mlx_executor = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="askatt-mlx")
        if _contains_mlx_backend(active_engine)
        else None
    )
    app = FastAPI(
        title="AskATT System1 API",
        version="0.8.0",
        description=(
            "TypeSafe/Jev-compatible typed decisions from frozen Gemma 4 models "
            "through shared-state AnyJev L0 readout and optional confidence cascade."
        ),
    )
    if mlx_executor is not None:
        app.router.add_event_handler("shutdown", mlx_executor.shutdown)

    async def run_engine_call(function, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(mlx_executor, partial(function, *args))

    def authorize(authorization: str | None = Header(default=None)) -> None:
        expected = os.environ.get("ASKATT_SYSTEM1_API_KEY", "").strip()
        if expected and authorization != f"Bearer {expected}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "model": active_engine.model_name,
            "backend": active_engine.backend_kind,
        }

    @app.get("/readyz")
    async def readiness() -> JSONResponse:
        ready, detail = await run_engine_call(active_engine.ready)
        return JSONResponse(
            {
                "status": "ready" if ready else "not_ready",
                "model": active_engine.model_name,
                "backend": active_engine.backend_kind,
                "detail": detail,
            },
            status_code=200 if ready else 503,
        )

    @app.post("/v1/systemone", dependencies=[Depends(authorize)])
    async def systemone(payload: dict[str, Any]) -> JSONResponse:
        try:
            response, metadata = await run_engine_call(service.evaluate, payload)
        except RequestValidationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        headers = {
            "X-AskATT-Inference-Ms": f"{metadata['inference_seconds'] * 1000:.3f}",
            "X-AskATT-Backend": str(metadata["backend"]),
            "X-AskATT-Level": str(metadata["level"]),
            "X-AskATT-Prompt-Evaluations": str(metadata["prompt_evaluations"]),
            "X-AskATT-Shared-Prefix": str(metadata["shared_prefix"]).lower(),
        }
        return JSONResponse(response, headers=headers)

    return app


app = create_app()
