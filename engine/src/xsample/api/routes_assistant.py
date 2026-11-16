"""Assistant routes: the deterministic command interpreter (ADR-0015) and the local language
model planner (ADR-0028). Local only, no network. The model only proposes; the engine checks
the proposal against the project, the user confirms, and the engine runs it."""

from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from xsample.api import schemas
from xsample.assistant import grammar, intent, llm, planner, tools
from xsample.jobs.manager import JobNotFoundError, JobRejectedError
from xsample.project import ops
from xsample.project.store import ConflictError, ProjectError, ProjectNotFoundError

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


class AskRequest(_Req):
    text: str = Field(min_length=1, max_length=1000)
    playhead: int = Field(default=0, ge=0)
    selection: SelectionIn | None = None
    backend: Literal["vulkan", "cpu"] = "vulkan"


class AskOut(BaseModel):
    id: str
    state: str
    progress: float
    message: str
    error: str | None = None
    plan: planner.ModelPlan | None = None
    plan_id: str | None = None
    device: str | None = None
    seconds: float | None = None
    notes: list[str] = []


class ExecuteRequest(_Req):
    plan_id: str = Field(min_length=1, max_length=64)
    skip: list[int] = Field(default_factory=list, max_length=64)


class StartedJob(BaseModel):
    kind: Literal["revise", "export"]
    summary: str
    job_id: str | None
    error: str | None = None


class ExecuteOut(BaseModel):
    report: tools.Report | None
    saved: bool
    jobs: list[StartedJob]
    project: Any


class ModelOut(BaseModel):
    available: bool
    problem: str | None
    name: str
    license: str
    runtime: str
    source: str


class ToolOut(BaseModel):
    name: str
    changes: str


class Capabilities(BaseModel):
    interpreter: str
    language_model: bool
    tools: list[ToolOut]
    model: ModelOut
    actions: dict[str, str]
    supported: str
    not_built: list[str]


def build_assistant_router(state: EngineState) -> APIRouter:
    api = APIRouter()
    svc = state.project

    paths = llm.Paths(state.settings.data_dir)
    lock = threading.Lock()
    asks: OrderedDict[str, dict[str, Any]] = OrderedDict()  # job id -> request and context
    plans: OrderedDict[str, dict[str, Any]] = OrderedDict()  # plan id -> plan and project
    history: dict[str, list[tuple[str, str]]] = {}  # project root -> recent (request, reply)

    def _remember(store: OrderedDict[str, dict[str, Any]], key: str, value: dict[str, Any]) -> None:
        with lock:
            store[key] = value
            while len(store) > 32:
                store.popitem(last=False)

    def _compositions() -> list[planner.Composition]:
        listing = state.actions.get("compositions")
        if listing is None:
            return []
        return [
            planner.Composition(
                composition_id=c.composition_id, title=c.title, key=c.key, bpm=c.bpm,
                sections=c.sections, parts=[x.model_dump() for x in c.parts],
                available=c.instruments_available,
            )
            for c in listing()
        ]  # fmt: skip

    @api.get("/assistant", response_model=Capabilities, tags=["assistant"])
    def capabilities() -> Capabilities:
        problem = llm.problem(paths)
        about = llm.describe()
        return Capabilities(
            interpreter=grammar.Plan().interpreter,
            language_model=problem is None,
            model=ModelOut(
                available=problem is None,
                problem=problem,
                name=about["name"],
                license=about["license"],
                runtime=about["runtime"],
                source=about["source"],
            ),
            actions=dict(planner.ACTIONS_HELP),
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

    @api.post("/assistant/ask", response_model=AskOut, status_code=202, tags=["assistant"])
    def ask(req: AskRequest) -> AskOut:
        """Ask the local language model for a plan. Nothing in the project changes: the answer
        is a proposal, checked by the engine, that the user confirms with /assistant/execute."""
        problem = llm.problem(paths)
        if problem is not None:
            raise ConflictError(problem)
        sel = req.selection
        root = str(svc.root())
        ctx = planner.Context(
            playhead=req.playhead,
            selection=(sel.track_id, sel.start, sel.end) if sel is not None else None,
            compositions=_compositions(),
            history=list(history.get(root, [])),
        )
        prompt, schema = svc.read(
            lambda _r, p: (planner.build_prompt(p, ctx, req.text), planner.schema(p, ctx))
        )
        work = state.settings.data_dir / "assistant-work" / uuid.uuid4().hex
        try:
            job = state.jobs.submit(
                "assistant_plan",
                {"data_dir": str(state.settings.data_dir), "work_dir": str(work),
                 "prompt": prompt, "schema": schema, "backend": req.backend},
            )  # fmt: skip
        except JobRejectedError as exc:
            raise ConflictError(str(exc)) from exc
        _remember(asks, job.id, {"text": req.text, "ctx": ctx, "root": root})
        return AskOut(id=job.id, state=str(job.state), progress=0.0, message="Queued")

    @api.get("/assistant/ask/{job_id}", response_model=AskOut, tags=["assistant"])
    def ask_result(job_id: str) -> AskOut:
        """The model's answer, checked against the project as it is now."""
        with lock:
            asked = asks.get(job_id)
        if asked is None:
            raise ProjectNotFoundError("That request is not known (the engine may have restarted)")
        try:
            snap = state.jobs.get(job_id)
        except JobNotFoundError:
            raise ProjectNotFoundError("That request is not known") from None
        out = AskOut(id=job_id, state=snap["state"], progress=snap["progress"],
                     message=snap["message"] or "", error=snap["error"])  # fmt: skip
        if snap["state"] != "succeeded":
            return out
        result = snap["result"] or {}
        if asked.get("plan_id") is None:
            plan = svc.read(lambda _r, p: planner.resolve(
                p, result.get("data") or {}, asked["ctx"],
                f"{result.get('model', {}).get('name', 'language model')} "
                f"on {'the GPU (Vulkan)' if result.get('device') == 'vulkan' else 'the CPU'}",
            ))  # fmt: skip
            plan_id = uuid.uuid4().hex
            _remember(plans, plan_id, {"plan": plan, "root": asked["root"]})
            asked["plan_id"] = plan_id
            asked["plan"] = plan
            with lock:
                turns = history.setdefault(asked["root"], [])
                turns.append((asked["text"], json.dumps(result.get("data") or {})))
                del turns[:-3]
        out.plan = asked["plan"]
        out.plan_id = asked["plan_id"]
        out.device = result.get("device")
        out.seconds = result.get("seconds")
        out.notes = list(result.get("notes") or [])
        return out

    @api.post("/assistant/execute", response_model=ExecuteOut, tags=["assistant"])
    def execute(req: ExecuteRequest) -> ExecuteOut:
        """Run a plan the user confirmed (minus the steps they unticked). Edits are one change
        and one undo step; generation and export start jobs exactly like the Editor's buttons."""
        with lock:
            stored = plans.get(req.plan_id)
        if stored is None:
            raise ProjectNotFoundError("That plan is no longer available; ask again")
        if stored["root"] != str(svc.root()):
            raise ConflictError("That plan was made for another project")
        if stored.get("executed"):
            raise ConflictError("That plan has already been run")
        plan: planner.ModelPlan = stored["plan"]
        steps = [s for i, s in enumerate(plan.steps) if i not in set(req.skip)]
        if not steps:
            raise ProjectError("Nothing to run: every step was left out")
        stored["executed"] = True
        edits = [s.edit for s in steps if s.edit is not None]
        report = tools.execute(svc, edits) if edits else None
        if report is not None and report.status == "failed":
            return ExecuteOut(report=report, saved=False, jobs=[], project=report.project)
        started: list[StartedJob] = []
        for s in steps:
            if s.kind not in ("revise", "export") or s.request is None:
                continue
            kind: Literal["revise", "export"] = "revise" if s.kind == "revise" else "export"
            try:
                if kind == "export":
                    body = dict(s.request)
                    body["end"] = svc.read(lambda _r, p: ops.timeline_length(p))
                    snap = state.actions["export"](schemas.ExportRequest.model_validate(body))
                    started.append(StartedJob(kind=kind, summary=s.summary, job_id=snap["id"]))
                else:
                    from xsample.api.routes_generation import RevisionRequest

                    job = state.actions["revise"](RevisionRequest.model_validate(s.request))
                    started.append(StartedJob(kind=kind, summary=s.summary, job_id=job.id))
            except (ProjectError, KeyError, ValueError) as exc:
                started.append(StartedJob(kind=kind, summary=s.summary, job_id=None,
                                          error=str(exc)))  # fmt: skip
        saved = False
        if any(s.kind == "save" for s in steps):
            svc.save()
            saved = True
        return ExecuteOut(report=report, saved=saved, jobs=started,
                          project=svc.view_required())  # fmt: skip

    @api.post("/assistant/run", response_model=tools.Report, tags=["assistant"])
    def run(req: RunRequest) -> tools.Report:
        """Run planned steps as one edit (all or nothing) and report what the project now says."""
        return tools.execute(svc, req.steps)

    return api
