"""Portable backups of private state that Git must not hold (ADR-0019, docs/MIGRATION.md).

Archive: a ZIP64 file (`.xsbackup`) with `backup-manifest.json` listing every member by
relative POSIX path, size, SHA-256 and category, plus the schema versions found. Members are
hashed while they are written; verification re-hashes every member and rejects unlisted,
missing, oversized or unsafe names before anything is extracted.

Restore never writes outside its destination roots. It extracts into a staging folder on the
same volume, verifies while extracting, then renames into place. An identical existing copy is
left alone ("unchanged"), so reruns change nothing. A different existing copy is a conflict
unless `replace=True`, which keeps it as `<name>.pre-restore-<time>`. Projects from a newer
format are refused. Models are only installed through the pinned manifest.

Secrets (`.env*`, keys, certificates), lock files, temporary files and machine-specific caches
(probe cache, worker scratch) are never archived.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import IO, Literal

from pydantic import BaseModel, ConfigDict, Field

from xsample import __version__

BACKUP_FORMAT = 1
MANIFEST_NAME = "backup-manifest.json"
MAX_MANIFEST_BYTES = 256 * 1024 * 1024
_CHUNK = 1024 * 1024

Category = Literal[
    "projects",
    "models",
    "model-sources",
    "eval-datasets",
    "test-reports",
    "assistant",
    "assistant-config",
]
CATEGORIES: tuple[Category, ...] = (
    "projects",
    "models",
    "model-sources",
    "eval-datasets",
    "test-reports",
    "assistant",
    "assistant-config",
)
# Assistant/agent configuration in the repository folder. Not tracked in Git (owner's
# decision, 2026-11-04), so a clone lacks it; it travels in backups instead, file by file.
ASSISTANT_CONFIG = ("CLAUDE.md", "AGENTS.md", ".mcp.json", ".claude", ".codex")
DEFAULT_CATEGORIES: tuple[Category, ...] = ("projects", "models", "model-sources")

SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.p12",
    "id_rsa*",
    "id_ed25519*",
    "*.kdbx",
    "credentials*.json",
    ".credentials*",
    "token*.json",
)
JUNK_PATTERNS = ("*.partial", "*.tmp", "Thumbs.db", "desktop.ini", ".DS_Store", "*.pyc")
JUNK_DIRS = ("__pycache__",)
PROJECT_TRANSIENT = ("cache/tmp", "cache/incoming", "cache/recording")
PROJECT_REGENERABLE = ("cache/media", "analysis/peaks", "analysis/results")
PROJECT_LOCK = ".xsample.lock"
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)
_BAD_CHARS = re.compile(r'[<>:"|?*\\\x00-\x1f]')
_STORED_SUFFIXES = {
    ".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aif", ".aiff",
    ".onnx", ".zip", ".gz", ".tgz", ".npz", ".npy", ".ckpt", ".pth", ".h5", ".peaks",
}  # fmt: skip


class BackupError(Exception):
    pass


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FileRecord(_M):
    path: str
    category: Category
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ProjectRecord(_M):
    name: str
    format_version: int


class SkippedRecord(_M):
    path: str
    reason: str


class BackupManifest(_M):
    backup_format: int
    created_at: str
    xsample_version: str
    git_commit: str | None = None
    source_os: str
    categories: list[Category]
    versions: dict[str, str | int]
    projects: list[ProjectRecord] = Field(default_factory=list)
    files: list[FileRecord]
    skipped: list[SkippedRecord] = Field(default_factory=list)
    total_bytes: int


@dataclass(frozen=True)
class Roots:
    """Where each category lives on this machine. `None` means not available here."""

    data_dir: Path
    projects_dir: Path
    test_reports_dir: Path | None = None
    assistant_dir: Path | None = None
    repo_dir: Path | None = None

    def root(self, category: Category) -> Path | None:
        match category:
            case "projects":
                return self.projects_dir
            case "models":
                return self.data_dir / "models"
            case "model-sources":
                return self.data_dir / "model-sources"
            case "eval-datasets":
                return self.data_dir / "eval-datasets"
            case "test-reports":
                return self.test_reports_dir
            case "assistant":
                return self.assistant_dir
            case "assistant-config":
                return self.repo_dir


def versions() -> dict[str, str | int]:
    from xsample.analysis.schema import ANALYZER_VERSION, SCHEMA_VERSION
    from xsample.project.model import FORMAT_VERSION
    from xsample.runtime.model_manifest import MANIFEST_VERSION

    return {
        "project_format": FORMAT_VERSION,
        "sidecar_schema": SCHEMA_VERSION,
        "analyzer": ANALYZER_VERSION,
        "model_manifest": MANIFEST_VERSION,
        "backup_format": BACKUP_FORMAT,
    }


# --- names ---------------------------------------------------------------------------------


def is_secret(name: str) -> bool:
    return any(fnmatch.fnmatch(name.lower(), p) for p in SECRET_PATTERNS)


def _excluded(rel: PurePosixPath, category: Category, skip_regenerable: bool) -> str | None:
    name = rel.name
    if is_secret(name):
        return "secret"
    if any(fnmatch.fnmatch(name, p) for p in JUNK_PATTERNS) or any(
        part in JUNK_DIRS for part in rel.parts
    ):
        return "temporary"
    if category == "projects" and len(rel.parts) > 1:
        inner = PurePosixPath(*rel.parts[1:])
        text = inner.as_posix()
        if inner.name == PROJECT_LOCK:
            return "lock"
        if any(text == p or text.startswith(p + "/") for p in PROJECT_TRANSIENT):
            return "transient"
        if skip_regenerable and any(
            text == p or text.startswith(p + "/") for p in PROJECT_REGENERABLE
        ):
            return "regenerable"
    return None


def safe_member(name: str) -> bool:
    """A member name that can only land inside its category folder on Windows."""
    if not name or len(name) > 1024 or name.startswith("/") or name.endswith("/"):
        return False
    if _BAD_CHARS.search(name):
        return False
    parts = name.split("/")
    if parts[0] not in CATEGORIES or len(parts) < 2:
        return False
    for part in parts:
        if part in ("", ".", "..") or part != part.rstrip(" .") or _RESERVED.match(part):
            return False
    return True


# --- create --------------------------------------------------------------------------------


@dataclass
class CreateReport:
    archive: Path
    files: int
    total_bytes: int
    projects: list[str]
    skipped: list[SkippedRecord]
    sha256: str


def _walk(root: Path) -> Iterator[tuple[Path, PurePosixPath | None, str | None]]:
    """Files under `root` as (path, relative, None), or (path, None, reason) when skipped."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        keep = []
        for d in sorted(dirnames):
            p = base / d
            if p.is_symlink() or os.path.isjunction(p):
                yield p, None, "link not followed"
            else:
                keep.append(d)
        dirnames[:] = keep
        for f in sorted(filenames):
            p = base / f
            if p.is_symlink():
                yield p, None, "link not followed"
            else:
                yield p, PurePosixPath(p.relative_to(root).as_posix()), None


def _project_dirs(projects_dir: Path) -> list[Path]:
    if not projects_dir.is_dir():
        return []
    return [
        d
        for d in sorted(projects_dir.iterdir())
        if d.is_dir() and ((d / "project.json").is_file() or (d / "project.json.bak").is_file())
    ]


def _project_format(path: Path) -> int:
    for name in ("project.json", "project.json.bak"):
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads((path / name).read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("format_version"), int):
                return int(raw["format_version"])
    raise BackupError(f"{path.name}: no readable project manifest")


def _sources(roots: Roots, category: Category) -> Iterator[tuple[Path, PurePosixPath]]:
    """(root to walk, archive prefix) pairs; the prefix is relative to the category."""
    root = roots.root(category)
    if root is None or not root.is_dir():
        return
    if category == "projects":
        for d in _project_dirs(root):
            yield d, PurePosixPath(d.name)
    elif category == "assistant-config":
        for name in ASSISTANT_CONFIG:
            if (root / name).exists() and not (root / name).is_symlink():
                yield root / name, PurePosixPath(name)
    else:
        yield root, PurePosixPath()


def _files(root: Path) -> Iterator[tuple[Path, PurePosixPath | None, str | None]]:
    if root.is_file():
        yield root, PurePosixPath(), None
    else:
        yield from _walk(root)


def _allowed_model_file(category: Category, rel: PurePosixPath) -> bool:
    if category not in ("models", "model-sources"):
        return True
    from xsample.runtime.model_manifest import load_manifest

    manifest = load_manifest()
    if category == "models":
        known = {f"{m.id}/{m.filename}" for m in manifest.models}
    else:
        known = {f"{s.id}/{s.filename}" for s in manifest.sources}
    return rel.as_posix() in known


def create(
    out: Path,
    roots: Roots,
    categories: tuple[Category, ...] = DEFAULT_CATEGORIES,
    *,
    skip_regenerable: bool = False,
    git_commit: str | None = None,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> CreateReport:
    from xsample.project.store import ProjectLock, ProjectLockedError

    out = out.resolve()
    if out.exists() and not overwrite:
        raise BackupError(f"{out} exists (use overwrite)")
    for category in categories:
        root = roots.root(category)
        if category == "assistant-config":
            continue  # only allow-listed files are read from the repository folder
        if root is not None and root.is_dir() and root.resolve() in out.parents:
            raise BackupError(f"the archive must not be written inside the {category} folder")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".partial")
    os.close(fd)
    tmp = Path(tmp_name)
    records: list[FileRecord] = []
    skipped: list[SkippedRecord] = []
    projects: list[ProjectRecord] = []
    try:
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
            for category in categories:
                for root, prefix in _sources(roots, category):
                    lock = None
                    if category == "projects":
                        projects.append(
                            ProjectRecord(name=root.name, format_version=_project_format(root))
                        )
                        lock = ProjectLock(root)
                        try:
                            lock.acquire()
                        except ProjectLockedError as exc:
                            raise BackupError(
                                f"{root.name}: {exc.message}; close it first"
                            ) from exc
                    try:
                        for path, rel, reason in _files(root):
                            label = f"{category}/{(prefix / rel).as_posix() if rel else path.name}"
                            if rel is None:
                                skipped.append(SkippedRecord(path=label, reason=reason or ""))
                                continue
                            full = prefix / rel
                            why = _excluded(full, category, skip_regenerable)
                            if why is None and not _allowed_model_file(category, rel):
                                why = "not in the model manifest"
                            arcname = f"{category}/{full.as_posix()}"
                            if why is None and not safe_member(arcname):
                                why = "unsafe name"
                            if why is not None:
                                skipped.append(SkippedRecord(path=arcname, reason=why))
                                continue
                            if progress:
                                progress(arcname)
                            records.append(_add(zf, path, arcname, category))
                    finally:
                        if lock is not None:
                            lock.release()
            manifest = BackupManifest(
                backup_format=BACKUP_FORMAT,
                created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                xsample_version=__version__,
                git_commit=git_commit,
                source_os=platform.platform(),
                categories=list(categories),
                versions=versions(),
                projects=projects,
                files=records,
                skipped=skipped,
                total_bytes=sum(r.size for r in records),
            )
            zf.writestr(MANIFEST_NAME, manifest.model_dump_json(indent=2), zipfile.ZIP_DEFLATED)
        digest = _sha256(tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    out.with_name(out.name + ".sha256").write_text(f"{digest} *{out.name}\n", encoding="utf-8")
    return CreateReport(
        out, len(records), manifest.total_bytes, [p.name for p in projects], skipped, digest
    )


def _add(zf: zipfile.ZipFile, path: Path, arcname: str, category: Category) -> FileRecord:
    st = path.stat()
    stamp = datetime.fromtimestamp(max(st.st_mtime, 315532800.0), UTC).timetuple()[:6]
    info = zipfile.ZipInfo(arcname, date_time=stamp)
    info.compress_type = (
        zipfile.ZIP_STORED if path.suffix.lower() in _STORED_SUFFIXES else zipfile.ZIP_DEFLATED
    )
    info.file_size = st.st_size
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as src, zf.open(info, "w", force_zip64=True) as dst:
        while block := src.read(_CHUNK):
            size += len(block)
            digest.update(block)
            dst.write(block)
    if size != st.st_size:
        raise BackupError(f"{arcname} changed while it was being archived")
    return FileRecord(path=arcname, category=category, size=size, sha256=digest.hexdigest())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


# --- verify --------------------------------------------------------------------------------


@dataclass
class VerifyReport:
    ok: bool
    problems: list[str]
    manifest: BackupManifest | None
    archive_sha256_matches: bool | None = None


def _read_manifest(zf: zipfile.ZipFile) -> BackupManifest:
    try:
        info = zf.getinfo(MANIFEST_NAME)
    except KeyError:
        raise BackupError("not an X-Sample backup (no backup-manifest.json)") from None
    if info.file_size > MAX_MANIFEST_BYTES:
        raise BackupError("backup manifest is too large")
    raw = json.loads(zf.read(info).decode("utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("backup_format"), int):
        raise BackupError("backup manifest has no backup_format")
    if raw["backup_format"] > BACKUP_FORMAT:
        raise BackupError(
            f"backup format {raw['backup_format']} is newer than this X-Sample supports "
            f"({BACKUP_FORMAT}); update X-Sample first"
        )
    return BackupManifest.model_validate(raw)


def _copy_member(zf: zipfile.ZipFile, record: FileRecord, sink: IO[bytes] | None) -> str | None:
    """Stream one member (into `sink` if given); returns a problem or None."""
    info = zf.getinfo(record.path)
    if info.file_size != record.size:
        return f"{record.path}: size in archive differs from the manifest"
    digest = hashlib.sha256()
    size = 0
    try:
        with zf.open(info) as src:
            while block := src.read(_CHUNK):
                size += len(block)
                if size > record.size:
                    return f"{record.path}: more data than the manifest lists"
                digest.update(block)
                if sink is not None:
                    sink.write(block)
    except (zipfile.BadZipFile, OSError) as exc:
        return f"{record.path}: unreadable ({exc})"
    if size != record.size or digest.hexdigest() != record.sha256:
        return f"{record.path}: SHA-256 does not match the manifest"
    return None


def _structure_problems(zf: zipfile.ZipFile, manifest: BackupManifest) -> list[str]:
    problems: list[str] = []
    names = [i.filename for i in zf.infolist()]
    if len(names) != len(set(names)):
        problems.append("archive contains duplicate member names")
    listed = [r.path for r in manifest.files]
    if len(listed) != len(set(listed)):
        problems.append("manifest lists a path twice")
    members = set(names) - {MANIFEST_NAME}
    for extra in sorted(members - set(listed)):
        problems.append(f"{extra}: in the archive but not in the manifest")
    for missing in sorted(set(listed) - members):
        problems.append(f"{missing}: in the manifest but missing from the archive")
    for record in manifest.files:
        if not safe_member(record.path):
            problems.append(f"{record.path}: unsafe path")
        elif record.path.split("/", 1)[0] != record.category:
            problems.append(f"{record.path}: path does not match its category")
        elif is_secret(PurePosixPath(record.path).name):
            problems.append(f"{record.path}: secret-like file name")
    return problems


def verify(archive: Path) -> VerifyReport:
    problems: list[str] = []
    sidecar = archive.with_name(archive.name + ".sha256")
    matches: bool | None = None
    if sidecar.is_file():
        expected = sidecar.read_text(encoding="utf-8").split()[0].lower()
        matches = expected == _sha256(archive)
        if not matches:
            problems.append("archive SHA-256 does not match its .sha256 file")
    try:
        with zipfile.ZipFile(archive) as zf:
            manifest = _read_manifest(zf)
            problems += _structure_problems(zf, manifest)
            if not problems:
                for record in manifest.files:
                    if (p := _copy_member(zf, record, None)) is not None:
                        problems.append(p)
    except (BackupError, zipfile.BadZipFile, OSError, ValueError) as exc:
        return VerifyReport(False, [*problems, str(exc)], None, matches)
    return VerifyReport(not problems, problems, manifest, matches)


# --- restore -------------------------------------------------------------------------------


@dataclass
class UnitResult:
    category: Category
    name: str
    action: Literal[
        "restored", "unchanged", "replaced", "conflict", "incompatible", "skipped", "failed"
    ]
    detail: str = ""
    checks: dict[str, object] = field(default_factory=dict)


@dataclass
class RestoreReport:
    ok: bool
    units: list[UnitResult]


def _units(manifest: BackupManifest) -> dict[tuple[Category, str], list[FileRecord]]:
    units: dict[tuple[Category, str], list[FileRecord]] = {}
    for record in manifest.files:
        parts = record.path.split("/")
        if record.category in ("projects", "eval-datasets", "model-sources") and len(parts) > 2:
            key = parts[1]
        elif record.category in ("projects", "eval-datasets", "model-sources"):
            key = ""  # a loose file at the category root
        else:
            key = "*"
        units.setdefault((record.category, key), []).append(record)
    return units


def _same_tree(dest: Path, records: list[FileRecord], strip: int, category: Category) -> bool:
    want = {"/".join(r.path.split("/")[strip:]): r for r in records}
    have: dict[str, Path] = {}
    for path, rel, _ in _walk(dest):
        if rel is None:
            return False
        full = PurePosixPath(dest.name) / rel if category == "projects" else rel
        if _excluded(full, category, skip_regenerable=False) is None:
            have[rel.as_posix()] = path
    if set(have) != set(want):
        return False
    return all(
        have[k].stat().st_size == r.size and _sha256(have[k]) == r.sha256 for k, r in want.items()
    )


def _extract(zf: zipfile.ZipFile, records: list[FileRecord], strip: int, into: Path) -> None:
    for record in records:
        rel = record.path.split("/")[strip:]
        target = into.joinpath(*rel)
        if into.resolve() not in target.resolve().parents:
            raise BackupError(f"{record.path}: would be written outside its destination")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as sink:
            problem = _copy_member(zf, record, sink)
        if problem is not None:
            raise BackupError(problem)


def _place(staging: Path, dest: Path, replace: bool, stamp: str) -> Literal["restored", "replaced"]:
    if dest.exists():
        if not replace:
            raise FileExistsError(dest)
        dest.rename(dest.with_name(f"{dest.name}.pre-restore-{stamp}"))
        staging.rename(dest)
        return "replaced"
    staging.rename(dest)
    return "restored"


def _check_project(dest: Path) -> dict[str, object]:
    from xsample.analysis.schema import ANALYZER_VERSION, SCHEMA_VERSION
    from xsample.project.model import integrity_problems
    from xsample.project.store import load_project
    from xsample.project.verify import verify_sources

    loaded = load_project(dest)
    project = loaded.project
    sources = [s.model_dump(mode="json") for s in project.sources]
    report = verify_sources(str(dest), sources, lambda _p, _m: None, lambda: False)
    # Originals are irreplaceable; decoded media and peaks can be rebuilt by the engine.
    source_issues, needs_rebuild = [], []
    for s in report.get("sources", []):
        hard = [i for i in s.get("issues", []) if "rebuild needed" not in i]
        if hard:
            source_issues.append({"name": s["name"], "issues": hard})
        elif s.get("issues"):
            needs_rebuild.append(s["name"])
    stale = 0
    results = dest / "analysis" / "results"
    for sidecar in results.rglob("*.json") if results.is_dir() else []:
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            if (
                raw.get("analyzer_version") != ANALYZER_VERSION
                or raw.get("schema_version") != SCHEMA_VERSION
            ):
                stale += 1
    return {
        "format_version": project.format_version,
        "recovered_from_backup_manifest": loaded.recovered_from_backup,
        "integrity_problems": integrity_problems(project),
        "source_issues": source_issues,
        "needs_rebuild": needs_rebuild,
        "stale_sidecars": stale,
    }


def restore(
    archive: Path,
    roots: Roots,
    categories: tuple[Category, ...] | None = None,
    *,
    replace: bool = False,
) -> RestoreReport:
    from xsample.project.model import FORMAT_VERSION
    from xsample.runtime.model_manifest import checked_manifest, install_from_dir

    checked = verify(archive)
    if not checked.ok or checked.manifest is None:
        raise BackupError("backup failed verification: " + "; ".join(checked.problems[:5]))
    manifest = checked.manifest
    wanted = set(categories or manifest.categories)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    created = re.sub(r"[^0-9A-Za-z]", "", manifest.created_at)[:15]
    formats = {p.name: p.format_version for p in manifest.projects}
    results: list[UnitResult] = []
    with zipfile.ZipFile(archive) as zf:
        for (category, name), records in sorted(_units(manifest).items()):
            if category not in wanted:
                continue
            root = roots.root(category)
            if category == "test-reports" and root is None:
                root = roots.data_dir / "restored-test-reports"
            if root is None:
                results.append(UnitResult(category, name, "skipped", "no destination given"))
                continue
            if name == "":
                results.append(UnitResult(category, name, "skipped", "loose file at category root"))
                continue
            if category == "projects" and formats.get(name, 0) > FORMAT_VERSION:
                results.append(
                    UnitResult(
                        category, name, "incompatible",
                        f"project format {formats[name]} is newer than {FORMAT_VERSION}",
                    )
                )  # fmt: skip
                continue
            root.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix=".xsrestore-", dir=root))
            try:
                if category == "assistant-config":
                    results.append(_restore_files(zf, records, root, work, replace, stamp))
                    continue
                if category == "models":
                    _extract(zf, records, 1, work)
                    mf = checked_manifest()
                    outs = install_from_dir(mf, roots.data_dir / "models", work)
                    bad = [o for o in outs if o.action == "rejected"]
                    results.append(
                        UnitResult(
                            category,
                            "models",
                            "failed" if bad else "restored",
                            "; ".join(f"{o.id}: {o.action}" for o in outs),
                        )
                    )
                    continue
                if category in ("test-reports", "assistant"):
                    strip, dest = 1, root / created if category == "test-reports" else root
                else:
                    strip, dest = 2, root / name
                if dest.exists() and _same_tree(dest, records, strip, category):
                    results.append(UnitResult(category, dest.name, "unchanged"))
                    continue
                if (
                    category == "assistant"
                    and dest.exists()
                    and any(dest.iterdir())
                    and not replace
                ):
                    results.append(UnitResult(category, dest.name, "conflict", f"{dest} not empty"))
                    continue
                staging = work / "unit"
                staging.mkdir()
                _extract(zf, records, strip, staging)
                if category == "model-sources" and not _valid_source(name, staging):
                    results.append(UnitResult(category, name, "failed", "not a manifest source"))
                    continue
                if dest.is_dir() and not any(dest.iterdir()):
                    dest.rmdir()  # an empty placeholder is not a conflict
                try:
                    action = _place(staging, dest, replace, stamp)
                except FileExistsError:
                    results.append(
                        UnitResult(category, dest.name, "conflict", f"{dest} exists and differs")
                    )
                    continue
                unit = UnitResult(category, dest.name, action)
                if category == "projects":
                    try:
                        unit.checks = _check_project(dest)
                    except Exception as exc:  # report, never hide, a broken restore
                        unit.action, unit.detail = "failed", f"verification failed: {exc}"
                    else:
                        if unit.checks["integrity_problems"] or unit.checks["source_issues"]:
                            unit.action, unit.detail = (
                                "failed",
                                "restored but verification found problems",
                            )
                results.append(unit)
            except (BackupError, OSError) as exc:
                results.append(UnitResult(category, name, "failed", str(exc)))
            finally:
                shutil.rmtree(work, ignore_errors=True)
    ok = all(u.action in ("restored", "unchanged", "replaced", "skipped") for u in results)
    return RestoreReport(ok, results)


def _restore_files(
    zf: zipfile.ZipFile,
    records: list[FileRecord],
    root: Path,
    work: Path,
    replace: bool,
    stamp: str,
) -> UnitResult:
    """File-by-file restore into a folder that holds other things too (the repository)."""
    counts = {"restored": 0, "unchanged": 0, "replaced": 0}
    conflicts: list[str] = []
    for index, record in enumerate(records):
        rel = record.path.split("/")[1:]
        if rel[0] not in ASSISTANT_CONFIG:
            conflicts.append(f"{'/'.join(rel)} (not an assistant configuration path)")
            continue
        target = root.joinpath(*rel)
        same_size = target.is_file() and target.stat().st_size == record.size
        if same_size and _sha256(target) == record.sha256:
            counts["unchanged"] += 1
            continue
        if target.exists() and not replace:
            conflicts.append("/".join(rel))
            continue
        staged = work / f"{index}.part"
        with staged.open("xb") as sink:
            problem = _copy_member(zf, record, sink)
        if problem is not None:
            raise BackupError(problem)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.rename(target.with_name(f"{target.name}.pre-restore-{stamp}"))
            counts["replaced"] += 1
        else:
            counts["restored"] += 1
        os.replace(staged, target)
    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    if conflicts:
        return UnitResult(
            "assistant-config", "files", "conflict", f"{summary}; differing: {', '.join(conflicts)}"
        )
    action: Literal["restored", "unchanged"] = (
        "unchanged" if counts["unchanged"] == len(records) else "restored"
    )
    return UnitResult("assistant-config", "files", action, summary)


def _valid_source(source_id: str, staging: Path) -> bool:
    from xsample.runtime.model_manifest import load_manifest, verify_source_file

    try:
        src = load_manifest().source(source_id)
    except KeyError:
        return False
    files = [p for p in staging.rglob("*") if p.is_file()]
    return len(files) == 1 and verify_source_file(src, staging / src.filename)
