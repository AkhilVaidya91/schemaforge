"""REST API (FastAPI): POST /extract, GET /health, POST /prompts/show."""
from __future__ import annotations

import threading
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    document: str
    json_schema: dict = Field(..., alias="schema")
    strategy: str = "fieldwise"
    k: int = 1
    cards: bool = True
    constrained: bool = True

    model_config = {"populate_by_name": True}


class ExtractResponse(BaseModel):
    data: Any
    parsed: bool
    compliant: bool
    fully_valid: bool
    errors: list[str]
    post_errors: list[str]
    grounding_rate: Optional[float]
    metrics: dict
    fields: list[dict]


class ShowRequest(BaseModel):
    json_schema: dict = Field(..., alias="schema")
    model_config = {"populate_by_name": True}


def create_app(sf=None, threads: int | None = None, int8: bool = False) -> FastAPI:
    from contextlib import asynccontextmanager

    state = {"sf": sf}

    @asynccontextmanager
    async def lifespan(_app):  # pragma: no cover - exercised by `schemaforge serve`
        if state["sf"] is None:
            get_sf()
        yield

    app = FastAPI(title="schemaforge", version="0.1.0", lifespan=lifespan)
    lock = threading.Lock()  # one generation at a time: the CPU is the bottleneck

    def get_sf():
        if state["sf"] is None:
            from .core import SchemaForge

            state["sf"] = SchemaForge(threads=threads, int8=int8)
        return state["sf"]

    @app.get("/health")
    def health():
        s = state["sf"]
        return {"status": "ok", "model_loaded": s is not None, "model": getattr(getattr(s, "lm", None), "model_id", None)}

    @app.post("/extract", response_model=ExtractResponse)
    def extract(req: ExtractRequest):
        from .constrain.schema_ir import UnsupportedSchemaError
        from .prompts import PromptOptions

        try:
            with lock:
                r = get_sf().extract(req.document, req.json_schema, strategy=req.strategy,
                                     prompt=PromptOptions(mode="cards" if req.cards else "none", k=req.k), constrained=req.constrained)
        except UnsupportedSchemaError as e:
            raise HTTPException(status_code=422, detail=f"unsupported schema: {e}")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return ExtractResponse(data=r.data, parsed=r.parsed, compliant=r.compliant, fully_valid=r.fully_valid, errors=r.errors,
                               post_errors=r.post_errors, grounding_rate=r.grounding_rate, metrics=r.metrics, fields=r.fields)

    @app.post("/prompts/show")
    def show(req: ShowRequest):
        from .constrain.schema_ir import deref_all
        from .prompts.resolve import resolve_fields

        out = []
        for rf in resolve_fields(deref_all(req.json_schema)):
            for c in [rf.card] + (rf.item_cards or []):
                out.append({"path": c.path, "type": c.type_name, "source": c.source, "instruction": c.instruction, "hint": c.type_hint})
        return out

    return app
