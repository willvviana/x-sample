"""Running a confirmed assistant plan step by step (ADR-0028 addendum, multi-step plans).

A plan may make something and then edit it: "add a flute and pan it left with some reverb".
The runner works through the confirmed steps in order on a thread of the API process (it
coordinates; models still run only in workers):

- consecutive edits run as one change (one undo step), resolved against the project as it is
  at that moment, so they can name a track an earlier step created;
- a generation step starts its job, waits for it, checks the take (it finished, the part is
  not silent, not clipped, as long as the piece) and, when later steps depend on it, accepts
  it into the project and waits until it is there; a take nothing depends on is left to listen
  to and accept by hand, as before;
- export and save run where they are in the plan.

The first failure stops the run: later steps are not run and the report says why. Every step
that ran is an ordinary edit or job, so undo, redo and cancel work as everywhere else.
Cancelling a run cancels the job it is waiting for and runs nothing more.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from xsample.assistant import planner, tools

StepState = Literal["pending", "running", "done", "failed", "cancelled", "skipped"]
TERMINAL = {"succeeded", "failed", "cancelled"}


class StepStatus(BaseModel):
    index: int
    summary: str
    kind: str
    state: StepState = "pending"
    detail: str = ""
    job_id: str | None = None
    take_id: str | None = None


class RunStatus(BaseModel):
    id: str
    state: Literal["running", "done", "failed", "cancelled"]
    steps: list[StepStatus]
    message: str = ""
    revision_before: int
    revision_after: int


class Halt(Exception):
    """A step failed or the run was cancelled; the message says which and why."""


@dataclass
class Engine:
    """What the runner may call: the same functions as the Editor's buttons."""

    svc: Any  # ProjectService
    jobs: Any  # JobManager
    actions: dict[str, Callable[..., Any]]
    compositions: Callable[[], list[planner.Composition]]
    poll_s: float = 0.25
    # Undo steps the previous run made, when nothing has changed since: "undo that" after a
    # run reverses the whole run, not only its last part.
    undo_span: int = 1
    job_timeout_s: float = 1800.0


@dataclass
class Run:
    id: str
    plan: planner.ModelPlan
    steps: list[StepStatus]
    revision_before: int
    state: str = "running"
    message: str = ""
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    revision_after: int = 0
    depth_before: int = 0
    depth_after: int = 0

    def status(self) -> RunStatus:
        with self.lock:
            return RunStatus(
                id=self.id,
                state=self.state,  # type: ignore[arg-type]
                steps=[s.model_copy() for s in self.steps],
                message=self.message,
                revision_before=self.revision_before,
                revision_after=self.revision_after,
            )

    def set(self, index: int, **changes: Any) -> None:
        with self.lock:
            for key, value in changes.items():
                setattr(self.steps[index], key, value)


def _wait(engine: Engine, run: Run, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + engine.job_timeout_s
    while True:
        snap: dict[str, Any] = engine.jobs.get(job_id)
        if snap["state"] in TERMINAL:
            return snap
        if run.cancel.is_set():
            engine.jobs.cancel(job_id)
            raise Halt("cancelled")
        if time.monotonic() > deadline:
            engine.jobs.cancel(job_id)
            raise Halt("the job took too long and was cancelled")
        time.sleep(engine.poll_s)


def check_take(take: dict[str, Any], piece_s: float | None) -> str | None:
    """Why a generated part should not go into the project, or None. Measurements only."""
    parts = take.get("parts") or []
    if not parts:
        return "the take has no part"
    for part in parts:  # an arrangement has every part; a revision one
        m = part.get("measurements") or {}
        what = f"the new {str(part.get('name') or 'part').lower()}"
        if not m.get("peak") or (m.get("peak_dbfs") or -120) < -50:
            return f"{what} is silent"
        if (m.get("clipped_samples") or 0) > 0:
            return f"{what} has {m['clipped_samples']} clipped samples"
        if (m.get("silent_fraction") or 0) > 0.9:
            return f"{what} is silent for most of the piece"
        if piece_s and abs(float(m.get("duration_s") or 0) - piece_s) > 0.5:
            return f"{what} lasts {m.get('duration_s')} s, the piece {piece_s:.1f} s"
    return None


def check_vocal_take(take: dict[str, Any]) -> str | None:
    """Why a sung take should not go into the project, or None. Measurements only: they
    cannot tell whether the words are the lyrics."""
    m = take.get("measurements") or {}
    if (m.get("clipped_samples") or 0) > 0:
        return f"the vocal has {m['clipped_samples']} clipped samples"
    v = take.get("vocal_measurements") or {}
    sung = [s for s in v.get("sections") or [] if s.get("lines")]
    if not sung:
        return "nothing was sung"
    quiet = [s["section"] for s in sung if s.get("voiced_fraction", 0) < 0.1]
    if quiet:
        return "almost no singing in " + ", ".join(quiet)
    if (v.get("in_key_fraction") or 0) < 0.6:
        return f"only {v.get('in_key_fraction')} of the sung pitch is in the key"
    return None


def _generate(engine: Engine, run: Run, index: int, step: planner.PlannedStep) -> None:
    from xsample.api.routes_generation import ArrangementRequest, RevisionRequest, VocalRequest

    assert step.request is not None
    if step.kind == "sing":
        # The lyrics as the project has them now: an earlier step of the plan may have written them.
        lyrics = engine.svc.view_required().lyrics
        body = VocalRequest.model_validate({**step.request, "lyrics": lyrics or " "})
        job = engine.actions["sing"](body)
        run.set(index, job_id=job.id, detail="singing (about 1-2 minutes on the GPU)")
    elif step.kind == "arrange":
        job = engine.actions["arrange"](ArrangementRequest.model_validate(step.request))
        run.set(index, job_id=job.id, detail="arranging and rendering every part")
    else:
        job = engine.actions["revise"](RevisionRequest.model_validate(step.request))
        run.set(index, job_id=job.id, detail="writing and rendering")
    snap = _wait(engine, run, job.id)
    if snap["state"] != "succeeded":
        raise Halt(f"generation {snap['state']}: {snap.get('error') or snap.get('message')}")
    result = snap.get("result") or {}
    take = result.get("take") or result
    take_id = str(take.get("id") or snap["params"]["run_id"])
    run.set(index, take_id=take_id)
    piece = (take.get("measurements") or {}).get("duration_s")
    if step.kind == "sing":
        problem = check_vocal_take(take)
    else:
        problem = check_take(take, float(piece) if piece else None)
    if problem is not None:
        raise Halt(f"the take was made but not used: {problem}")
    if not step.accept:
        run.set(index, detail="take ready to listen to and accept in the AI studio")
        return
    imported = engine.actions["accept"](take_id, None)
    run.set(index, detail="checked; adding it to the project", job_id=imported["id"])
    snap = _wait(engine, run, imported["id"])
    # The import of a part chains nothing for a revision; wait for any follow-up imports.
    while any(j["kind"] == "import_audio" and j["state"] not in TERMINAL
              for j in engine.jobs.list()):  # fmt: skip
        if run.cancel.is_set():
            raise Halt("cancelled")
        time.sleep(engine.poll_s)
    if snap["state"] != "succeeded":
        raise Halt(f"adding the take failed: {snap.get('error') or snap['state']}")
    run.set(index, detail="checked and added to the project")


def _edits(engine: Engine, run: Run, group: list[tuple[int, planner.PlannedStep]]) -> None:
    """Resolve deferred actions against the project now, then run the group as one edit."""
    comps = engine.compositions()
    edits: list[tools.StepIn] = []
    owners: list[int] = []
    for index, step in group:
        if step.edit is not None:
            edits.append(step.edit)
            owners.append(index)
            continue
        assert step.deferred is not None
        resolved = engine.svc.read(
            lambda _r, p, a=step.deferred: planner.resolve(
                p, {"actions": [a]}, planner.Context(compositions=comps), ""
            )
        )
        if resolved.problems or not resolved.steps:
            raise Halt(resolved.problems[0] if resolved.problems else "nothing to do")
        for s in resolved.steps:
            if s.edit is None:
                raise Halt("a later step is not an edit")
            edits.append(s.edit)
            owners.append(index)
    for index, _ in group:
        run.set(index, state="running")
    if len(edits) == 1 and edits[0].tool == "history.undo" and engine.undo_span > 1:
        details = []
        for _ in range(engine.undo_span):
            report = tools.execute(engine.svc, edits)
            if report.status != "done":
                break
            details += [r.detail for r in report.results]
        if not details:
            raise Halt("nothing to undo")
        index = group[0][0]
        run.set(
            index, state="done", detail=f"the previous request as a whole: {'; '.join(details)}"
        )
        return
    report = tools.execute(engine.svc, edits)
    if report.status != "done":
        failed = next((r for r in report.results if r.status == "failed"), None)
        what = failed.summary if failed else "an edit"
        why = failed.detail if failed else "refused"
        raise Halt(f"{what}: {why} (nothing in this group changed)")
    for index, _ in group:
        details = [r.detail for r, o in zip(report.results, owners, strict=False) if o == index]
        run.set(index, state="done", detail="; ".join(details))


def execute(engine: Engine, run: Run) -> None:
    """Work through the run's steps in order (on its own thread)."""
    steps = list(enumerate(run.plan.steps))
    position = 0
    try:
        while position < len(steps):
            if run.cancel.is_set():
                raise Halt("cancelled")
            index, step = steps[position]
            if step.kind in ("edit", "history") or step.deferred is not None:
                group = [steps[position]]
                position += 1
                while (
                    step.kind != "history"
                    and position < len(steps)
                    and steps[position][1].kind == "edit"
                ):
                    group.append(steps[position])
                    position += 1
                _edits(engine, run, group)
                continue
            run.set(index, state="running")
            if step.kind in ("revise", "sing", "arrange"):
                _generate(engine, run, index, step)
            elif step.kind == "export":
                from xsample.api import schemas
                from xsample.project import ops

                body = dict(step.request or {})
                body["end"] = engine.svc.read(lambda _r, p: ops.timeline_length(p))
                snap = engine.actions["export"](schemas.ExportRequest.model_validate(body))
                run.set(index, job_id=snap["id"], detail="exporting")
                done = _wait(engine, run, snap["id"])
                if done["state"] != "succeeded":
                    raise Halt(f"export {done['state']}: {done.get('error')}")
                out = (done.get("result") or {}).get("filename") or "the file"
                run.set(index, detail=f"exported {out}")
            elif step.kind == "save":
                engine.svc.save()
                run.set(index, detail="saved")
            run.set(index, state="done")
            position += 1
        with run.lock:
            run.state, run.message = "done", "Every step ran"
    except Halt as exc:
        cancelled = str(exc) == "cancelled"
        with run.lock:
            for s in run.steps:
                if s.state == "running":
                    s.state = "cancelled" if cancelled else "failed"
                    s.detail = (s.detail + "; " if s.detail else "") + str(exc)
                elif s.state == "pending":
                    s.state = "skipped"
            run.state = "cancelled" if cancelled else "failed"
            run.message = (
                "Cancelled: the steps that ran stay (undo reverses edits); nothing more ran"
                if cancelled
                else f"Stopped: {exc}. The steps before it stay; undo reverses edits"
            )
    except Exception as exc:
        with run.lock:
            for s in run.steps:
                if s.state == "running":
                    s.state, s.detail = "failed", str(exc)
                elif s.state == "pending":
                    s.state = "skipped"
            run.state, run.message = "failed", f"Stopped by an error: {exc}"
    finally:
        try:
            run.revision_after = engine.svc.view_required().revision
            run.depth_after = engine.svc.undo_depth()
        except Exception:
            run.revision_after = run.revision_before
            run.depth_after = run.depth_before


def start(engine: Engine, plan: planner.ModelPlan, skip: set[int]) -> Run:
    kept = [s for i, s in enumerate(plan.steps) if i not in skip]
    sub = plan.model_copy(update={"steps": kept})
    run = Run(
        id=uuid.uuid4().hex,
        plan=sub,
        steps=[StepStatus(index=i, summary=s.summary, kind=s.kind) for i, s in enumerate(kept)],
        revision_before=engine.svc.view_required().revision,
        depth_before=engine.svc.undo_depth(),
    )
    threading.Thread(target=execute, args=(engine, run), daemon=True, name="assistant-run").start()
    return run
