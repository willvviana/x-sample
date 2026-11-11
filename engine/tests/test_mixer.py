"""Track mute, solo and gain (S4f): one set of rules for preview and export.

Rules, as the engine implements them (`ops.mix_plan`), and what these tests pin:

* a track is audible when it is not muted AND (it is soloed OR no track is soloed);
* several tracks may be soloed at once, and all of them are audible;
* solo does NOT override mute: a track that is both muted and soloed is silent, and it still
  counts as a solo, so the unsoloed tracks stay silent;
* gain is a linear factor in [0, 4] applied before summing; summing is float32 and is not limited,
  only the 16-bit preview/export encoding clips at full scale, and reports how often.
"""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.test_api_separation import (  # noqa: F401  (fixtures)
    import_source,
    new_project,
    noise,
    project_root,
    ready,
    sep_client,
    separate_ok,
    stems_of,
)
from tests.test_placement import separated
from tests.test_stems import (  # noqa: F401  (fixtures)
    downgrade,
    project,
    separate,
    service,
    stem_sources,
    tree_state,
)
from xsample.audio.render import export_audio, render_blocks, render_preview
from xsample.config import EngineSettings
from xsample.project import ops
from xsample.project.service import ProjectService
from xsample.project.store import ProjectError

RATE = 44100


def three_tracks(project: tuple[ProjectService, str]) -> tuple[ProjectService, list[str]]:
    """The original plus both stems, each on its own track, all starting at 0."""
    service, _parent, stems = separated(project)
    service.place_sources([(s.id, None, None) for s in stems], 0)
    tracks = service.read(lambda _r, p: [t.id for t in p.tracks])
    assert len(tracks) == 3
    return service, tracks


def set_mix(
    service: ProjectService,
    tracks: list[str],
    muted: set[str] = frozenset(),  # type: ignore[assignment]
    solo: set[str] = frozenset(),  # type: ignore[assignment]
) -> None:
    for t in tracks:
        service.edit(lambda p, t=t: ops.update_track(p, t, muted=t in muted, solo=t in solo))


def audible_tracks(service: ProjectService, tracks: list[str]) -> set[str]:
    """Which tracks the engine's own plan would mix, found through the clips it keeps."""
    plan = service.mix_plan()
    clips = service.read(lambda _r, p: list(p.clips))
    root = service.root()
    found: set[str] = set()
    for track in tracks:
        paths = {
            str(root / service.read(lambda _r, p, c=c: p.source(c.source_id).media).path)  # type: ignore[union-attr]
            for c in clips
            if c.track_id == track
        }
        if any(s.media_path in paths for s in plan.segments):
            found.add(track)
    return found


def expected_audible(tracks: list[str], muted: set[str], solo: set[str]) -> set[str]:
    unmuted = set(tracks) - muted
    return unmuted & solo if solo else unmuted


# --- mute and solo ----------------------------------------------------------------------------


def test_every_mute_and_solo_combination_follows_the_rule(
    project: tuple[ProjectService, str],
) -> None:
    service, tracks = three_tracks(project)
    subsets = [set(c) for n in range(4) for c in itertools.combinations(tracks, n)]
    for muted, solo in itertools.product(subsets, subsets):  # 8 x 8 = 64 states
        set_mix(service, tracks, muted, solo)
        assert audible_tracks(service, tracks) == expected_audible(tracks, muted, solo), (
            muted,
            solo,
        )


def test_the_rule_in_plain_cases(project: tuple[ProjectService, str]) -> None:
    service, (a, b, c) = three_tracks(project)
    tracks = [a, b, c]
    set_mix(service, tracks)
    assert audible_tracks(service, tracks) == {a, b, c}, "nothing muted or soloed: all play"
    set_mix(service, tracks, muted={b})
    assert audible_tracks(service, tracks) == {a, c}
    set_mix(service, tracks, solo={b})
    assert audible_tracks(service, tracks) == {b}, "solo silences the others"
    set_mix(service, tracks, solo={a, c})
    assert audible_tracks(service, tracks) == {a, c}, "several solos play together"
    set_mix(service, tracks, solo={b}, muted={b})
    assert audible_tracks(service, tracks) == set(), (
        "solo does not override mute; the soloed-but-muted track is silent and the rest stay off"
    )
    set_mix(service, tracks, solo={a, b}, muted={b})
    assert audible_tracks(service, tracks) == {a}
    set_mix(service, tracks)  # clearing the solos restores everything
    assert audible_tracks(service, tracks) == {a, b, c}


# --- gain -------------------------------------------------------------------------------------


@pytest.mark.parametrize("gain", [0.0, 0.5, 1.0, 4.0])
def test_gain_boundaries_are_accepted_and_persisted(
    project: tuple[ProjectService, str], gain: float
) -> None:
    service, tracks = three_tracks(project)
    service.edit(lambda p: ops.update_track(p, tracks[1], gain=gain))
    root = service.root()
    service.close()
    service.open(str(root))
    assert service.read(lambda _r, p: p.tracks[1].gain) == gain


@pytest.mark.parametrize("gain", [-0.01, 4.01, float("nan"), float("inf"), -1.0])
def test_gain_outside_the_range_is_refused_and_changes_nothing(
    project: tuple[ProjectService, str], gain: float
) -> None:
    service, tracks = three_tracks(project)
    before = service.read(lambda _r, p: p.model_dump_json())
    with pytest.raises(ProjectError):
        service.edit(lambda p: ops.update_track(p, tracks[0], gain=gain))
    assert service.read(lambda _r, p: p.model_dump_json()) == before


def mix_of(service: ProjectService, length: int = 20000) -> np.ndarray:
    return np.concatenate(list(render_blocks(service.mix_plan(), 0, length)))


def test_gain_scales_the_mix_linearly(project: tuple[ProjectService, str]) -> None:
    service, tracks = three_tracks(project)
    set_mix(service, tracks, solo={tracks[1]})
    unity = mix_of(service)
    assert np.any(unity)
    service.edit(lambda p: ops.update_track(p, tracks[1], gain=0.5))
    assert np.allclose(mix_of(service), unity * 0.5, atol=1e-7)
    service.edit(lambda p: ops.update_track(p, tracks[1], gain=0.0))
    assert not np.any(mix_of(service)), "zero gain is silence, not an error"


def test_an_unchanged_gain_never_jumps(project: tuple[ProjectService, str]) -> None:
    """Muting and unmuting, or soloing and unsoloing, leaves gains and the mix as they were."""
    service, tracks = three_tracks(project)
    service.edit(lambda p: ops.update_track(p, tracks[0], gain=1.25))
    before = mix_of(service)
    set_mix(service, tracks, muted={tracks[0]}, solo={tracks[2]})
    set_mix(service, tracks)
    assert service.read(lambda _r, p: [t.gain for t in p.tracks])[0] == 1.25
    assert np.array_equal(mix_of(service), before)


# --- preview and export use the same mix -------------------------------------------------------


def test_preview_and_export_are_the_same_samples_for_every_mixer_state(
    project: tuple[ProjectService, str], tmp_path: Path
) -> None:
    service, tracks = three_tracks(project)
    states = [
        (set(), set(), (1.0, 1.0, 1.0)),
        ({tracks[0]}, set(), (1.0, 0.5, 2.0)),
        (set(), {tracks[1], tracks[2]}, (1.0, 0.25, 1.5)),
        ({tracks[2]}, {tracks[2]}, (0.7, 0.7, 0.7)),
    ]
    root = service.root()
    for n, (muted, solo, gains) in enumerate(states):
        set_mix(service, tracks, muted, solo)
        for t, g in zip(tracks, gains, strict=True):
            service.edit(lambda p, t=t, g=g: ops.update_track(p, t, gain=g))
        length = 30000
        preview = render_preview(service.mix_plan(), 1000, length)
        exact = service.read(lambda r, p: ops.mix_plan(p, r))  # the export path: no cached hashes
        out = export_audio(
            exact, 1000, length, tmp_path / f"e{n}", "mix", "wav", "PCM_16",
            lambda _f, _m: None, lambda: False, {},
        )  # fmt: skip
        exported = sf.read(tmp_path / f"e{n}" / out["filename"], dtype="int16", always_2d=True)[0]
        previewed = sf.read(_bytes_io(preview.wav), dtype="int16", always_2d=True)[0]
        assert np.array_equal(exported, previewed), f"state {n} differs"
        assert out["clipped_samples"] == preview.clipped_samples, f"state {n} clip count"
        assert abs(out["peak"] - preview.peak) < 1e-9
    assert root.exists()


def _bytes_io(data: bytes):
    import io

    return io.BytesIO(data)


# --- clipping ---------------------------------------------------------------------------------


def test_summing_loud_tracks_is_reported_not_hidden(project: tuple[ProjectService, str]) -> None:
    service, tracks = three_tracks(project)
    set_mix(service, tracks)
    quiet = render_preview(service.mix_plan(), 0, 44100)
    assert quiet.clipped_samples == 0 and quiet.peak <= 1.0

    for t in tracks:
        service.edit(lambda p, t=t: ops.update_track(p, t, gain=4.0))
    loud = render_preview(service.mix_plan(), 0, 44100)
    assert loud.peak > 1.0 and loud.clipped_samples > 0
    # The float mix is not limited; only the encoded preview is, and never beyond full scale.
    decoded = sf.read(_bytes_io(loud.wav), dtype="float32")[0]
    assert float(np.max(np.abs(decoded))) <= 1.0
    # Nothing is clipped when nothing is audible.
    set_mix(service, tracks, muted=set(tracks))
    assert render_preview(service.mix_plan(), 0, 44100).clipped_samples == 0


# --- through the API --------------------------------------------------------------------------


def test_the_preview_route_reports_peak_and_clipped_samples(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, _src = ready
    track = client.get("/api/project", headers=auth).json()["tracks"][0]["id"]
    quiet = client.get("/api/project/render", headers=auth, params={"start": 0, "end": 22050})
    assert quiet.status_code == 200
    assert quiet.headers["X-Preview-Clipped-Samples"] == "0"
    assert 0.0 < float(quiet.headers["X-Preview-Peak"]) <= 1.0
    r = client.patch(f"/api/project/tracks/{track}", headers=auth, json={"gain": 4.0})
    assert r.status_code == 200, r.text
    loud = client.get("/api/project/render", headers=auth, params={"start": 0, "end": 22050})
    assert int(loud.headers["X-Preview-Clipped-Samples"]) > 0
    assert float(loud.headers["X-Preview-Peak"]) > 1.0
    assert float(loud.headers["X-Preview-Peak"]) == pytest.approx(
        4.0 * float(quiet.headers["X-Preview-Peak"]), rel=1e-4
    )


@pytest.mark.parametrize("body", [{"gain": -0.1}, {"gain": 4.5}, {"gain": "loud"}, {"muted": "x"}])
def test_the_track_route_rejects_invalid_mixer_values(
    ready: tuple[TestClient, dict[str, str], str], body: dict[str, object]
) -> None:
    client, auth, _src = ready
    before = client.get("/api/project", headers=auth).json()
    track = before["tracks"][0]["id"]
    assert client.patch(f"/api/project/tracks/{track}", headers=auth, json=body).status_code == 422
    assert client.get("/api/project", headers=auth).json()["tracks"] == before["tracks"]


def test_rapid_changes_end_in_the_last_value_with_a_revision_for_each(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, _src = ready
    view = client.get("/api/project", headers=auth).json()
    track, first_revision = view["tracks"][0]["id"], view["revision"]
    sent = [round(0.1 * n, 1) for n in range(1, 21)]
    for gain in sent:
        r = client.patch(f"/api/project/tracks/{track}", headers=auth, json={"gain": gain})
        assert r.status_code == 200
    final = client.get("/api/project", headers=auth).json()
    assert final["tracks"][0]["gain"] == sent[-1]
    assert final["revision"] == first_revision + len(sent)  # every change is one ordered edit


def test_mixer_state_survives_save_close_reopen_and_backup_restore(
    ready: tuple[TestClient, dict[str, str], str], tmp_path: Path, settings: EngineSettings
) -> None:
    client, auth, _src = ready
    root = project_root(client)
    client.post("/api/project/tracks", headers=auth, json={"name": "Second"})
    tracks = client.get("/api/project", headers=auth).json()["tracks"]
    first, second = tracks[0]["id"], tracks[1]["id"]
    client.patch(f"/api/project/tracks/{first}", headers=auth, json={"muted": True, "gain": 0.35})
    client.patch(f"/api/project/tracks/{second}", headers=auth, json={"solo": True, "gain": 3.5})
    expected = [
        (t["id"], t["muted"], t["solo"], t["gain"])
        for t in client.get("/api/project", headers=auth).json()["tracks"]
    ]
    assert client.post("/api/project/save", headers=auth).status_code == 200
    assert client.post("/api/project/close", headers=auth).status_code in (200, 204)

    from xsample.maintenance import backup

    archive = tmp_path / "mixer.xsbackup"
    roots = backup.Roots(settings.data_dir, settings.projects_dir)
    backup.create(archive, roots, ("projects",))
    restored = backup.Roots(tmp_path / "data2", tmp_path / "projects2")
    assert backup.restore(archive, restored).ok

    for path in (root, restored.projects_dir / root.name):
        r = client.post("/api/projects/open", headers=auth, json={"path": str(path)})
        assert r.status_code == 200, r.text
        got = [(t["id"], t["muted"], t["solo"], t["gain"]) for t in r.json()["tracks"]]
        assert got == expected, path
        assert client.post("/api/project/close", headers=auth).status_code in (200, 204)


def test_a_change_for_a_track_of_another_project_is_refused_and_changes_nothing(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    """A page can send a queued change just after the project was replaced (its view lags by one
    poll). Track ids are random per project, so the engine refuses it instead of applying it."""
    client, auth, _src = ready
    before = client.get("/api/project", headers=auth).json()
    r = client.patch("/api/project/tracks/trk_0000000000", headers=auth, json={"muted": True})
    assert r.status_code in (404, 422), r.text
    assert client.get("/api/project", headers=auth).json() == before
