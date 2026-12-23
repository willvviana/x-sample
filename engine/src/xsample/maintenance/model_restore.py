"""Restore models from approved upstream sources: fetch, verify, rebuild, verify, install.

Nothing here runs implicitly. `fetch` downloads only sources that the manifest marks as
approved *and* that belong to model ids the caller named; each file is size-limited, hashed
while streaming and discarded on mismatch. `rebuild` re-runs a recipe's export tool in a fresh
temporary virtual environment; installing the build packages downloads them, so it only runs
with `allow_build_downloads=True` (a separate approval) and otherwise returns the plan. Rebuilt
files are installed only if they match the pins, so a non-reproducible export is reported, not
used.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Literal

from xsample.runtime.model_manifest import (
    InstallOutcome,
    Manifest,
    Recipe,
    UpstreamSource,
    install_from_dir,
    verify_source_file,
)
from xsample.runtime.registry import DownloadNotPermittedError, IntegrityError

_CHUNK = 1024 * 1024
TOOLS_DIR = Path(__file__).resolve().parents[3] / "tools"

Opener = Callable[[str], tuple[str, IO[bytes]]]  # url -> (final url, stream)


def _https_opener(url: str) -> tuple[str, IO[bytes]]:
    if not url.startswith("https://"):
        raise DownloadNotPermittedError(f"refusing non-https URL {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "x-sample-model-restore"})  # noqa: S310
    response = urllib.request.urlopen(request, timeout=60)  # noqa: S310 - https enforced above
    return response.geturl(), response


def recipes_for(manifest: Manifest, model_ids: Iterable[str]) -> list[Recipe]:
    seen: dict[str, Recipe] = {}
    for model_id in model_ids:
        recipe = manifest.recipe(manifest.model(model_id).recipe)
        seen.setdefault(recipe.id, recipe)
    return list(seen.values())


def sources_for(manifest: Manifest, model_ids: Iterable[str]) -> list[UpstreamSource]:
    ids: dict[str, None] = {}
    for recipe in recipes_for(manifest, model_ids):
        ids.update(dict.fromkeys(recipe.sources))
    return [manifest.source(i) for i in ids]


@dataclass
class FetchOutcome:
    id: str
    action: Literal["downloaded", "present", "refused", "failed"]
    detail: str = ""


def fetch(
    manifest: Manifest,
    model_ids: list[str],
    sources_dir: Path,
    confirm: Callable[[list[UpstreamSource]], bool],
    opener: Opener = _https_opener,
) -> list[FetchOutcome]:
    """Download the approved upstream sources needed to rebuild `model_ids`."""
    if not model_ids:
        raise ValueError("name the model ids to fetch; nothing is downloaded by default")
    needed = sources_for(manifest, model_ids)
    outcomes: list[FetchOutcome] = []
    pending: list[UpstreamSource] = []
    for src in needed:
        if not src.approved_for_download:
            outcomes.append(FetchOutcome(src.id, "refused", "not approved for download"))
        elif verify_source_file(src, sources_dir / src.id / src.filename):
            outcomes.append(FetchOutcome(src.id, "present"))
        else:
            pending.append(src)
    if any(o.action == "refused" for o in outcomes):
        return outcomes + [FetchOutcome(s.id, "refused", "batch refused") for s in pending]
    if pending and not confirm(pending):
        return outcomes + [FetchOutcome(s.id, "refused", "not confirmed") for s in pending]
    for src in pending:
        try:
            _download(src, sources_dir / src.id / src.filename, opener)
            outcomes.append(FetchOutcome(src.id, "downloaded", src.url))
        except (OSError, IntegrityError, DownloadNotPermittedError) as exc:
            outcomes.append(FetchOutcome(src.id, "failed", str(exc)))
    return outcomes


def _download(src: UpstreamSource, target: Path, opener: Opener) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".partial")
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        written = 0
        with os.fdopen(fd, "wb") as out:
            final_url, stream = opener(src.url)
            if not final_url.startswith("https://"):
                stream.close()
                raise DownloadNotPermittedError(f"{src.id}: redirected to a non-https URL")
            with stream:
                while block := stream.read(_CHUNK):
                    written += len(block)
                    if written > src.size_bytes:
                        raise IntegrityError(
                            f"{src.id}: larger than the expected {src.size_bytes} B"
                        )
                    digest.update(block)
                    out.write(block)
        if written != src.size_bytes or digest.hexdigest() != src.sha256:
            raise IntegrityError(f"{src.id}: size or SHA-256 does not match the manifest")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class RebuildPlan:
    recipe: str
    commands: list[list[str]]
    produces: list[str]


@dataclass
class RebuildOutcome:
    recipe: str
    action: Literal["planned", "built", "failed", "not_reproducible"]
    detail: str = ""
    installs: list[InstallOutcome] = field(default_factory=list)


Runner = Callable[[list[str], dict[str, str]], int]


def _run(cmd: list[str], env: dict[str, str]) -> int:
    return subprocess.run(cmd, env=env, check=False).returncode


def _expand(arg: str, values: dict[str, str]) -> str:
    # Expand only the template. Windows sandbox paths can themselves contain braces.
    try:
        return re.sub(r"{([^{}]+)}", lambda m: values[m[1]], arg)
    except KeyError as exc:
        raise ValueError(f"unresolved placeholder in recipe argument {arg!r}") from exc


def plan(recipe: Recipe, manifest: Manifest, work: Path, uv: str = "uv") -> RebuildPlan:
    venv = work / ".venv"
    python = str(venv / "Scripts" / "python.exe") if os.name == "nt" else str(venv / "bin/python")
    srcdir = work / "src"
    values = {
        "python": python,
        "tools": str(TOOLS_DIR),
        "srcdir": str(srcdir),
        "out": str(work / "out"),
    }
    for sid in recipe.sources:
        values[f"src:{sid}"] = str(srcdir / manifest.source(sid).filename)
    commands = [[uv, "venv", "--python", recipe.python, str(venv)]]
    commands += [[uv, "pip", "install", "--python", python, *step] for step in recipe.pip]
    commands.append([_expand(a, values) for a in recipe.command])
    return RebuildPlan(recipe.id, commands, list(recipe.produces))


def rebuild(
    manifest: Manifest,
    model_ids: list[str],
    sources_dir: Path,
    models_dir: Path,
    *,
    allow_build_downloads: bool,
    work_root: Path | None = None,
    runner: Runner = _run,
    keep_work: bool = False,
) -> list[RebuildOutcome]:
    if not model_ids:
        raise ValueError("name the model ids to rebuild")
    outcomes: list[RebuildOutcome] = []
    for recipe in recipes_for(manifest, model_ids):
        missing = [
            s.id
            for s in (manifest.source(i) for i in recipe.sources)
            if not verify_source_file(s, sources_dir / s.id / s.filename)
        ]
        if missing:
            outcomes.append(
                RebuildOutcome(
                    recipe.id, "failed", "sources missing or invalid: " + ", ".join(missing)
                )
            )
            continue
        work = Path(tempfile.mkdtemp(prefix=f"xs-{recipe.id}-", dir=work_root))
        try:
            steps = plan(recipe, manifest, work)
            if not allow_build_downloads:
                text = "\n".join(subprocess.list2cmdline(c) for c in steps.commands)
                outcomes.append(
                    RebuildOutcome(
                        recipe.id,
                        "planned",
                        "build packages would be downloaded; rerun with approval. Plan:\n" + text,
                    )
                )
                continue
            (work / "src").mkdir()
            for sid in recipe.sources:
                src = manifest.source(sid)
                shutil.copyfile(sources_dir / src.id / src.filename, work / "src" / src.filename)
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
            env["PYTHONUTF8"] = "1"
            failed = next((c for c in steps.commands if runner(c, env) != 0), None)
            if failed is not None:
                outcomes.append(RebuildOutcome(recipe.id, "failed", "command failed: " + failed[0]))
                continue
            installs = install_from_dir(manifest, models_dir, work / "out", recipe.produces)
            ok = all(i.action in ("installed", "unchanged") for i in installs)
            outcomes.append(
                RebuildOutcome(
                    recipe.id,
                    "built" if ok else "not_reproducible",
                    "" if ok else "rebuilt files do not match the pins; nothing was installed",
                    installs,
                )
            )
        finally:
            if not keep_work:
                shutil.rmtree(work, ignore_errors=True)
    return outcomes
