r"""Install the optional sampled instruments (Phase 5B, ADR-0033) from archives already downloaded.

    uv run python tools/install_instruments.py --sfizz-zip <sfizz-1.2.3-win64.zip>
        --salamander-zip <SalamanderGrandPiano-<commit>.zip> --tree <tree.json>

Nothing is downloaded here. The owner approved (2026-11-17) these upstream files:

- sfizz 1.2.3 (BSD-2-Clause): https://github.com/sfztools/sfizz/releases/download/1.2.3/
  sfizz-1.2.3-win64.zip — 8,286,178 bytes. The release publishes no checksum; the SHA-256
  below was taken at download and is pinned. Only `sfizz_render.exe` and `sfizz.dll` are kept.
- Salamander Grand Piano V3, SFZ v2 + ARIA remap (CC-BY 3.0, Alexander Holm; remap by kinwie):
  https://github.com/sfzinstruments/SalamanderGrandPiano at commit SALAMANDER_COMMIT, fetched
  as https://codeload.github.com/sfzinstruments/SalamanderGrandPiano/zip/<commit>. Every file
  is checked against the git blob id of the same path in that commit's tree
  (`GET /repos/.../git/trees/<commit>?recursive=1`, saved as tree.json), which ties the bytes to
  upstream; the engine then pins the SHA-256 of the resulting manifest
  (`generation/instruments.SALAMANDER_MANIFEST_SHA256`).

Files go to `%LOCALAPPDATA%\X-Sample\models\sfizz-1.2.3` and `...\salamander-grand-piano-v3`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from xsample.config import default_data_dir
from xsample.generation import instruments


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def install_sfizz(archive: Path, dest: Path) -> None:
    size, sha = instruments.SFIZZ_ZIP_PINNED
    if archive.stat().st_size != size or _sha256(archive) != sha:
        raise SystemExit(
            f"{archive.name} does not match the pinned sfizz {instruments.SFIZZ_VERSION}"
        )
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in ("sfizz_render.exe", "sfizz.dll"):
            with z.open(f"bin/Release/{name}") as src, (dest / name).open("wb") as out:
                shutil.copyfileobj(src, out)
    for name, (n, digest) in instruments.SFIZZ_PINNED.items():
        path = dest / name
        if path.stat().st_size != n or _sha256(path) != digest:
            raise SystemExit(f"{name} from the archive does not match its pinned checksum")
    print("sfizz", instruments.SFIZZ_VERSION, "->", dest)


def install_salamander(archive: Path, tree_json: Path, dest: Path) -> None:
    tree = json.loads(tree_json.read_text("utf-8"))
    if tree.get("sha") != instruments.SALAMANDER_COMMIT_TREE or tree.get("truncated"):
        raise SystemExit("tree.json is not the complete tree of the pinned commit")
    blobs = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    with tempfile.TemporaryDirectory(prefix="xsample-salamander-") as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        (root,) = [p for p in Path(tmp).iterdir() if p.is_dir()]
        found = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
        if set(found) != set(blobs):
            raise SystemExit("The archive's files differ from the pinned commit's tree")
        manifest = []
        for rel in sorted(found):
            if _git_blob(found[rel]) != blobs[rel]:
                raise SystemExit(f"{rel} does not match upstream (git blob id)")
            manifest.append([rel, found[rel].stat().st_size, _sha256(found[rel])])
        text = instruments.manifest_text(manifest)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest != instruments.SALAMANDER_MANIFEST_SHA256:
            raise SystemExit(f"Manifest SHA-256 {digest} is not the pinned one")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(root, dest)
        (dest / instruments.MANIFEST_NAME).write_text(text, "utf-8")
    print("Salamander Grand Piano V3:", len(manifest), "files ->", dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sfizz-zip", type=Path)
    ap.add_argument("--salamander-zip", type=Path)
    ap.add_argument("--tree", type=Path)
    args = ap.parse_args()
    paths = instruments.InstrumentPaths(default_data_dir())
    if args.sfizz_zip:
        install_sfizz(args.sfizz_zip, paths.sfizz_dir)
    if args.salamander_zip:
        if not args.tree:
            raise SystemExit("--tree is needed to check the files against upstream")
        install_salamander(args.salamander_zip, args.tree, paths.salamander_dir)


if __name__ == "__main__":
    main()
