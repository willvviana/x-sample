"""`xsample doctor | smoke | models … | backup …` (requirement 20, ADR-0019).

Exit codes: 0 success, 1 a check or operation failed, 2 refused or bad usage.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from xsample.config import default_data_dir, default_projects_dir

ENGINE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_TEST_REPORTS = ENGINE_DIR / "test-reports"


def _emit(args: argparse.Namespace, payload: Any, lines: list[str]) -> None:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, default=str))
    else:
        print("\n".join(lines))
    report = getattr(args, "report", None)
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(payload, indent=2, default=str) + "\n", "utf-8")


def _dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    data = Path(args.data_dir) if args.data_dir else default_data_dir()
    projects = Path(args.projects_dir) if args.projects_dir else default_projects_dir()
    return data, projects


# --- doctor / smoke ------------------------------------------------------------------------


def _doctor(args: argparse.Namespace) -> int:
    from xsample.maintenance import doctor

    data, projects = _dirs(args)
    checks = doctor.run(data, projects)
    lines = [f"[{c.status.upper():4}] {c.id}: {c.detail}" for c in checks]
    failed = [c for c in checks if c.status == "fail"]
    lines.append(f"{len(failed)} failed, {sum(c.status == 'warn' for c in checks)} warnings")
    _emit(args, {"ok": not failed, "checks": doctor.as_dicts(checks)}, lines)
    return 1 if failed else 0


def _smoke(args: argparse.Namespace) -> int:
    from xsample.maintenance import smoke

    models = None
    if args.with_models:
        models = (Path(args.data_dir) if args.data_dir else default_data_dir()) / "models"
    report = smoke.run(
        gpu=args.gpu, models_from=models, keep=Path(args.keep) if args.keep else None
    )
    lines = [f"[{c.status.upper():4}] {c.id}: {c.detail}" for c in report.checks]
    lines.append(("PASSED" if report.ok else "FAILED") + f" in {report.seconds:.0f} s")
    _emit(args, report.as_dict(), lines)
    return 0 if report.ok else 1


# --- models --------------------------------------------------------------------------------


def _manifest() -> Any:
    from xsample.runtime.model_manifest import checked_manifest

    return checked_manifest()


def _ids(args: argparse.Namespace) -> list[str]:
    return [i for chunk in (args.ids or []) for i in chunk.split(",") if i]


def _models_status(args: argparse.Namespace) -> int:
    from xsample.runtime.model_manifest import status

    manifest = _manifest()
    data, _ = _dirs(args)
    rows = status(manifest, data / "models")
    payload = [
        {
            "id": r.id,
            "status": r.status.value,
            "required": manifest.model(r.id).required,
            "license": manifest.model(r.id).license,
            "path": str(r.path),
        }
        for r in rows
    ]
    kind = {m.id: "required" if m.required else "optional" for m in manifest.models}
    lines = [f"{r.id:32} {r.status.value:14} ({kind[r.id]})" for r in rows]
    _emit(args, payload, lines)
    bad = [r for r in rows if r.status.value not in ("ok", "missing")]
    missing = [r for r in rows if r.status.value == "missing"]
    if bad or (args.require_all and missing):
        return 1
    return 0


def _models_install(args: argparse.Namespace) -> int:
    from xsample.runtime.model_manifest import install_from_dir

    data, _ = _dirs(args)
    outcomes = install_from_dir(_manifest(), data / "models", Path(args.source), _ids(args) or None)
    _emit(
        args,
        [asdict(o) for o in outcomes],
        [f"{o.id:32} {o.action:10} {o.detail}" for o in outcomes],
    )
    return 1 if any(o.action == "rejected" for o in outcomes) else 0


def _confirm(args: argparse.Namespace, sources: list[Any]) -> bool:
    print("These approved upstream files will be downloaded:")
    for s in sources:
        print(
            f"  {s.id}: {s.url}\n    {s.size_bytes:,} bytes, SHA-256 {s.sha256[:16]}…, {s.license}"
        )
    if args.yes:
        return True
    if not sys.stdin.isatty():
        print("Not confirmed (no terminal); pass --yes to confirm.", file=sys.stderr)
        return False
    return input("Download? [y/N] ").strip().lower() in ("y", "yes")


def _models_fetch(args: argparse.Namespace) -> int:
    from xsample.maintenance import model_restore

    ids = _ids(args)
    if not ids:
        print(
            "Name the models to fetch with --ids; nothing is downloaded by default.",
            file=sys.stderr,
        )
        return 2
    data, _ = _dirs(args)
    sources_dir = Path(args.sources_dir) if args.sources_dir else data / "model-sources"
    outcomes = model_restore.fetch(_manifest(), ids, sources_dir, lambda s: _confirm(args, s))
    _emit(
        args,
        [asdict(o) for o in outcomes],
        [f"{o.id:32} {o.action:10} {o.detail}" for o in outcomes],
    )
    if any(o.action == "refused" for o in outcomes):
        return 2
    return 1 if any(o.action == "failed" for o in outcomes) else 0


def _models_rebuild(args: argparse.Namespace) -> int:
    from xsample.maintenance import model_restore

    ids = _ids(args)
    if not ids:
        print("Name the models to rebuild with --ids.", file=sys.stderr)
        return 2
    data, _ = _dirs(args)
    sources_dir = Path(args.sources_dir) if args.sources_dir else data / "model-sources"
    outcomes = model_restore.rebuild(
        _manifest(),
        ids,
        sources_dir,
        data / "models",
        allow_build_downloads=args.allow_build_downloads,
        work_root=Path(args.work_dir) if args.work_dir else None,
        keep_work=args.keep_work,
    )
    payload = [{**asdict(o), "installs": [asdict(i) for i in o.installs]} for o in outcomes]
    _emit(args, payload, [f"{o.recipe:20} {o.action:16} {o.detail}" for o in outcomes])
    if any(o.action == "planned" for o in outcomes):
        return 2
    return 0 if all(o.action == "built" for o in outcomes) else 1


# --- backup --------------------------------------------------------------------------------


def _roots(args: argparse.Namespace) -> Any:
    from xsample.maintenance.backup import Roots

    data, projects = _dirs(args)
    reports = Path(args.test_reports_dir) if getattr(args, "test_reports_dir", None) else None
    assistant = Path(args.assistant_dir) if getattr(args, "assistant_dir", None) else None
    repo = Path(args.repo_dir) if getattr(args, "repo_dir", None) else ENGINE_DIR.parent
    return Roots(data, projects, reports, assistant, repo)


def _categories(text: str | None) -> tuple[Any, ...] | None:
    from xsample.maintenance.backup import CATEGORIES

    if not text:
        return None
    cats = tuple(c.strip() for c in text.split(",") if c.strip())
    unknown = [c for c in cats if c not in CATEGORIES]
    if unknown:
        raise ValueError(
            f"unknown categories: {', '.join(unknown)} (known: {', '.join(CATEGORIES)})"
        )
    return cats


def _backup_create(args: argparse.Namespace) -> int:
    from xsample.maintenance import backup

    try:
        cats = _categories(args.include) or backup.DEFAULT_CATEGORIES
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    roots = _roots(args)
    if "test-reports" in cats and roots.test_reports_dir is None:
        roots = dataclasses.replace(roots, test_reports_dir=DEFAULT_TEST_REPORTS)
    try:
        rep = backup.create(
            Path(args.output),
            roots,
            cast("tuple[backup.Category, ...]", cats),
            skip_regenerable=args.skip_regenerable,
            git_commit=args.git_commit,
            overwrite=args.overwrite,
        )
    except backup.BackupError as exc:
        print(f"backup failed: {exc}", file=sys.stderr)
        return 1
    payload = {
        "archive": str(rep.archive),
        "sha256": rep.sha256,
        "files": rep.files,
        "total_bytes": rep.total_bytes,
        "projects": rep.projects,
        "skipped": [s.model_dump() for s in rep.skipped],
    }
    reasons: dict[str, int] = {}
    for s in rep.skipped:
        reasons[s.reason] = reasons.get(s.reason, 0) + 1
    lines = [
        f"wrote {rep.archive} ({rep.total_bytes:,} bytes in {rep.files} files)",
        f"SHA-256 {rep.sha256}",
        f"projects: {', '.join(rep.projects) or 'none'}",
        "skipped: " + (", ".join(f"{n} {r}" for r, n in sorted(reasons.items())) or "nothing"),
    ]
    _emit(args, payload, lines)
    return 0


def _backup_verify(args: argparse.Namespace) -> int:
    from xsample.maintenance import backup

    rep = backup.verify(Path(args.archive))
    m = rep.manifest
    payload = {
        "ok": rep.ok,
        "problems": rep.problems,
        "archive_sha256_matches": rep.archive_sha256_matches,
        "created_at": m.created_at if m else None,
        "git_commit": m.git_commit if m else None,
        "versions": m.versions if m else None,
        "categories": m.categories if m else None,
        "files": len(m.files) if m else 0,
        "projects": [p.model_dump() for p in m.projects] if m else [],
    }
    lines = [("OK" if rep.ok else "FAILED") + f": {payload['files']} files"]
    if m:
        lines.append(
            f"created {m.created_at} by X-Sample {m.xsample_version}, commit {m.git_commit}"
        )
        lines.append(f"categories: {', '.join(m.categories)}; versions: {m.versions}")
    lines += [f"  problem: {p}" for p in rep.problems[:50]]
    _emit(args, payload, lines)
    return 0 if rep.ok else 1


def _backup_restore(args: argparse.Namespace) -> int:
    from xsample.maintenance import backup

    try:
        rep = backup.restore(
            Path(args.archive),
            _roots(args),
            cast("tuple[backup.Category, ...] | None", _categories(args.only)),
            replace=args.replace,
        )
    except (backup.BackupError, ValueError) as exc:
        print(f"restore refused: {exc}", file=sys.stderr)
        return 2
    payload = {"ok": rep.ok, "units": [asdict(u) for u in rep.units]}
    lines = [f"{u.category:14} {u.name:30} {u.action:12} {u.detail}" for u in rep.units]
    lines.append("RESTORE OK" if rep.ok else "RESTORE INCOMPLETE (see above)")
    _emit(args, payload, lines)
    return 0 if rep.ok else 1


def _gate_run(args: argparse.Namespace) -> int:
    from xsample.maintenance import gate

    extra = [a for a in args.tool_args if a != "--"]
    cwd = Path(args.cwd) if args.cwd else None
    outcome = gate.run_tool(args.tool, extra, cwd=cwd)
    print(f"gate: {args.tool} via {outcome.via} ({outcome.reason})", file=sys.stderr)
    return outcome.exit_code


# --- wiring --------------------------------------------------------------------------------


def _common(p: argparse.ArgumentParser, report: bool = True) -> None:
    p.add_argument("--data-dir", help="default: XSAMPLE_DATA_DIR or %%LOCALAPPDATA%%\\X-Sample")
    p.add_argument(
        "--projects-dir", help="default: XSAMPLE_PROJECTS_DIR or ~/Documents/X-Sample Projects"
    )
    p.add_argument("--json", action="store_true", help="print JSON")
    if report:
        p.add_argument("--report", help="also write the JSON result to this file")


def register(sub: Any) -> None:
    p = sub.add_parser("doctor", help="read-only environment check")
    _common(p)
    p.set_defaults(func=_doctor)

    p = sub.add_parser("smoke", help="start a throwaway engine and run end-to-end checks")
    _common(p)
    p.add_argument("--gpu", choices=["auto", "require", "off"], default="auto")
    p.add_argument("--with-models", action="store_true", help="copy installed models into the test")
    p.add_argument("--keep", help="copy the throwaway folder here for inspection")
    p.set_defaults(func=_smoke)

    models = sub.add_parser("models", help="model manifest: status, install, fetch, rebuild")
    msub = models.add_subparsers(dest="models_command", required=True)
    p = msub.add_parser("status", help="verify installed models against the manifest and pins")
    _common(p)
    p.add_argument("--require-all", action="store_true", help="fail if any model is missing")
    p.set_defaults(func=_models_status)
    p = msub.add_parser("install", help="install verified files from a local folder (offline)")
    _common(p)
    p.add_argument("source", help="folder with <id>/<file> or flat files")
    p.add_argument("--ids", action="append", help="limit to these ids (comma-separated)")
    p.set_defaults(func=_models_install)
    p = msub.add_parser("fetch", help="download approved upstream sources for the named models")
    _common(p)
    p.add_argument("--ids", action="append", required=False, help="model ids (comma-separated)")
    p.add_argument("--sources-dir", help="default: <data dir>/model-sources")
    p.add_argument("--yes", action="store_true", help="confirm the listed downloads")
    p.set_defaults(func=_models_fetch)
    p = msub.add_parser("rebuild", help="rebuild models from fetched sources (isolated venv)")
    _common(p)
    p.add_argument("--ids", action="append", required=False, help="model ids (comma-separated)")
    p.add_argument("--sources-dir")
    p.add_argument("--work-dir", help="parent folder for the temporary build environment")
    p.add_argument(
        "--allow-build-downloads",
        action="store_true",
        help="permit downloading the pinned build packages (torch etc.); needs approval",
    )
    p.add_argument("--keep-work", action="store_true")
    p.set_defaults(func=_models_rebuild)

    bk = sub.add_parser("backup", help="portable backups of projects, models and local data")
    bsub = bk.add_subparsers(dest="backup_command", required=True)
    p = bsub.add_parser("create")
    _common(p)
    p.add_argument("output", help="archive path (.xsbackup)")
    p.add_argument(
        "--include",
        help="comma-separated categories (default projects,models,model-sources; also "
        "assistant-config, eval-datasets, test-reports, assistant)",
    )
    p.add_argument("--test-reports-dir")
    p.add_argument("--assistant-dir", help="assistant transcripts/memory folder (private)")
    p.add_argument("--repo-dir", help="repository folder for assistant-config (default: this repo)")
    p.add_argument(
        "--skip-regenerable", action="store_true", help="omit decoded media, peaks, sidecars"
    )
    p.add_argument("--git-commit", help="commit SHA to record")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_backup_create)
    p = bsub.add_parser("verify")
    _common(p)
    p.add_argument("archive")
    p.set_defaults(func=_backup_verify)
    p = bsub.add_parser("restore")
    _common(p)
    p.add_argument("archive")
    p.add_argument("--only", help="comma-separated categories to restore")
    p.add_argument("--test-reports-dir", help="default: <data dir>/restored-test-reports")
    p.add_argument("--assistant-dir", help="restore assistant files here (skipped if not given)")
    p.add_argument("--repo-dir", help="repository folder for assistant-config (default: this repo)")
    p.add_argument("--replace", action="store_true", help="keep differing copies as .pre-restore-*")
    p.set_defaults(func=_backup_restore)

    gate_p = sub.add_parser(
        "gate", help="run a test-gate tool without masking failures (docs/DEVELOPMENT.md)"
    )
    gsub = gate_p.add_subparsers(dest="gate_command", required=True)
    p = gsub.add_parser(
        "run",
        help="run pytest, mypy or ruff; exit code = the tool's, 126 = launcher blocked",
    )
    p.add_argument("tool", choices=["pytest", "mypy", "ruff"])
    p.add_argument("--cwd", help="run in this folder (pytest must run from engine/)")
    p.add_argument("tool_args", nargs=argparse.REMAINDER, help="arguments for the tool")
    p.set_defaults(func=_gate_run)
