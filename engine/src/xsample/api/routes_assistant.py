"""Command interpreter routes (ADR-0015, first slice). Local only; no language model, no network."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from xsample.assistant import grammar, intent, tools

if TYPE_CHECKING:
    from xsample.api.app import EngineState


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SelectionIn(_Req):
    track_id: str = Field(min_length=1, max_length=64)
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class PlanRequest(_Req):
    text: str = Field(min_length=1, max_length=500)
    playhead: int = Field(default=0, ge=0)
    clip_id: str | None = Field(default=None, max_length=64)
    selection: SelectionIn | None = None


class IntentRequest(_Req):
    text: str = Field(min_length=1, max_length=2000)


class RunRequest(_Req):
    steps: list[tools.StepIn] = Field(min_length=1, max_length=32)


class ToolOut(BaseModel):
    name: str
    changes: str


class Capabilities(BaseModel):
    interpreter: str
    language_model: bool
    tools: list[ToolOut]
    supported: str
    not_built: list[str]


def build_assistant_router(state: EngineState) -> APIRouter:
    api = APIRouter()
    svc = state.project

    @api.get("/assistant", response_model=Capabilities, tags=["assistant"])
    def capabilities() -> Capabilities:
        return Capabilities(
            interpreter=grammar.Plan().interpreter,
            language_model=False,
            tools=[ToolOut(name=n, changes=t.changes) for n, t in tools.TOOLS.items()],
            supported=grammar.SUPPORTED,
            not_built=sorted({reason for _pattern, reason in grammar.NOT_BUILT}),
        )

    @api.post("/assistant/intent", response_model=intent.Intent, tags=["assistant"])
    def generation_intent(req: IntentRequest) -> intent.Intent:
        """Read a plain-language request as a generation request. Nothing is executed."""
        return intent.interpret(req.text)

    @api.post("/assistant/plan", response_model=grammar.Plan, tags=["assistant"])
    def plan(req: PlanRequest) -> grammar.Plan:
        """Interpret a request against the open project. Read-only: nothing is executed."""
        sel = req.selection
        ctx = grammar.Context(
            playhead=req.playhead,
            clip_id=req.clip_id,
            selection=(sel.track_id, sel.start, sel.end) if sel is not None else None,
        )
        return svc.read(lambda _root, p: grammar.interpret(p, req.text, ctx))

    @api.post("/assistant/run", response_model=tools.Report, tags=["assistant"])
    def run(req: RunRequest) -> tools.Report:
        """Run planned steps as one edit (all or nothing) and report what the project now says."""
        return tools.execute(svc, req.steps)

    return api
