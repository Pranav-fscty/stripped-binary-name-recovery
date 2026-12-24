"""FastAPI inference server: POST /predict -> {name, confidence}.

confidence = mean log-probability of the generated name tokens (<= 0, higher is better).

Two interchangeable backends behind the same API:
* transformers (original): base model + LoRA adapter, PyTorch.
      python -m server.app --config configs/smoke.yaml [--adapter models/smoke/adapter] [--port 8000]
* llama_cpp (CPU, no torch needed): a GGUF exported by `make gguf`.
      python -m server.app --export-config configs/export.yaml [--gguf FILE] [--threads 4] [--port 8000]
  The backend comes from `serve.backend` in the export config (or --backend); with only --config
  and no --backend the server behaves exactly as before (transformers).
"""
from __future__ import annotations

import argparse
from typing import Protocol

from fastapi import FastAPI
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    pseudocode: str = Field(min_length=1)
    imports: list[str] = []
    strings: list[str] = []


class PredictResponse(BaseModel):
    name: str
    confidence: float


class NamePredictor(Protocol):
    def predict(self, pseudocode: str, imports: list[str], strings: list[str]) -> tuple[str, float]: ...


def create_app(predictor: NamePredictor) -> FastAPI:
    app = FastAPI(title="stripped-binary function name recovery")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        name, conf = predictor.predict(req.pseudocode, req.imports, req.strings)
        if conf != conf or conf in (float("inf"), float("-inf")):  # JSON has no NaN/inf
            conf = -1e9
        return PredictResponse(name=name, confidence=conf)

    return app


BACKENDS = ("transformers", "llama_cpp")


def build_predictor(args: argparse.Namespace) -> NamePredictor:
    """Choose and construct the backend. Heavy imports stay inside each branch, so the llama_cpp
    backend never imports torch/transformers."""
    from namerec.config import Paths, load_config

    settings = None
    if args.export_config:
        from namerec.export.settings import ExportSettings

        settings = ExportSettings(args.export_config, adapter=args.adapter, tag=args.tag)
    backend = args.backend or (settings.serve.get("backend") if settings else None) or "transformers"
    if backend not in BACKENDS:
        raise SystemExit(f"unknown backend {backend!r}; choose one of {BACKENDS}")

    if backend == "llama_cpp":
        if settings is None:
            raise SystemExit("--backend llama_cpp needs --export-config configs/export.yaml")
        from namerec.export.llama_backend import LlamaCppPredictor

        mcfg = load_config(args.config)["model"] if args.config else settings.mcfg
        gguf = args.gguf or str(settings.serve_gguf())
        print(f"[server] backend=llama_cpp gguf={gguf} threads={args.threads or settings.serve.get('n_threads')}",
              flush=True)
        return LlamaCppPredictor(mcfg, gguf, repetition_penalty=settings.repetition_penalty,
                                 **settings.llama_kwargs(args.threads))

    from namerec.model import Predictor

    if args.config:
        cfg = load_config(args.config)
        adapter = args.adapter or str(Paths(cfg).models / "adapter")
    elif settings is not None:
        cfg = settings.pipeline_cfg
        adapter = str(settings.adapter)
    else:
        raise SystemExit("--config (or --export-config) is required")
    print(f"[server] backend=transformers adapter={adapter}", flush=True)
    return Predictor(cfg["model"], adapter=adapter)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="pipeline config (model + prompt settings)")
    ap.add_argument("--export-config", default=None, help="configs/export.yaml: backend, GGUF, threads")
    ap.add_argument("--backend", choices=BACKENDS, default=None)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (default: models/<config>/adapter)")
    ap.add_argument("--gguf", default=None, help="GGUF file for the llama_cpp backend")
    ap.add_argument("--tag", default=None, help="export tag (models/agent-b/<tag>/...) when not the configured one")
    ap.add_argument("--threads", type=int, default=None, help="llama_cpp CPU threads")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    if not args.config and not args.export_config:
        ap.error("--config or --export-config is required")
    return args


def main() -> None:
    import uvicorn

    args = parse_args()
    uvicorn.run(create_app(build_predictor(args)), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
