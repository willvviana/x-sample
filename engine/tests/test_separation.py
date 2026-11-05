"""Model-agnostic separation core: engine exactness, memory, cancellation, swapping models,
provenance and the license policy. No weights are involved anywhere in this file."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from xsample.separation import engine
from xsample.separation.builtin import MID_SIDE_ID, MidSideSeparator
from xsample.separation.engine import (
    ArraySource,
    Audio,
    Cancelled,
    CollectingSink,
    SeparatorInfo,
)
from xsample.separation.provenance import StemProvenance, make_provenance, publishing_blockers
from xsample.separation.registry import LicenseBlocked, SeparatorRegistry, UnknownModel
from xsample.separation.rights import Clearance, LicenseEvidence, Rights, no_weights
from xsample.separation.stems import sort_key, validate_stem_name


def noise(channels: int, n: int, seed: int = 1) -> Audio:
    return np.random.default_rng(seed).standard_normal((channels, n)).astype(np.float32) * 0.1


def evidence(
    *,
    weights: Rights = Rights.UNRESOLVED,
    commercial: Rights = Rights.UNRESOLVED,
    data: Rights = Rights.UNRESOLVED,
    outputs: Rights = Rights.UNRESOLVED,
    waivers: tuple[str, ...] = (),
) -> LicenseEvidence:
    return LicenseEvidence(
        model="fake",
        code_license="MIT",
        weights_license=weights,
        commercial_use=commercial,
        redistribution=Rights.UNRESOLVED,
        training_data=data,
        outputs=outputs,
        checked_on="2026-11-05",
        sources=("https://example.invalid/license",),
        owner_waivers=waivers,
    )


class FourStemFake:
    """A different model with different stems, to prove the engine does not care."""

    def __init__(self, license: LicenseEvidence, segment: int = 2048) -> None:
        self.info = SeparatorInfo(
            id="fake-4stem",
            version="9",
            stems=("vocals", "drums", "bass", "other"),
            sample_rate=44100,
            channels=2,
            segment_samples=segment,
            default_overlap=0.25,
            identity="sha256:fake",
            license=license,
        )

    def separate(self, segment: Audio) -> dict[str, Audio]:
        quarter = (segment * 0.25).astype(np.float32)
        return {s: quarter.copy() for s in self.info.stems}


# --- engine ------------------------------------------------------------------------------


@pytest.mark.parametrize("overlap", [0.0, 0.5, 0.75])
@pytest.mark.parametrize("n", [1, 100, 4096, 4097, 10_000, 25_001])
def test_overlap_add_matches_processing_the_whole_signal(n: int, overlap: float) -> None:
    audio = noise(2, n)
    sep = MidSideSeparator(segment_samples=4096)
    sink = CollectingSink()
    report = engine.separate_stream(sep, ArraySource(audio), sink, overlap=overlap)
    got = sink.stems()
    whole = sep.separate(audio)  # memoryless, so one pass over everything is the reference
    assert report.samples == n
    for stem in ("center", "sides"):
        assert got[stem].shape == (2, n)
        np.testing.assert_allclose(got[stem], whole[stem], atol=1e-6)
    assert report.resum_error_db is not None and report.resum_error_db < -100


def test_silence_has_no_defined_resum_error_and_empty_input_does_nothing() -> None:
    sink = CollectingSink()
    rep = engine.separate_stream(
        MidSideSeparator(), ArraySource(np.zeros((2, 5000), np.float32)), sink
    )
    assert rep.resum_error_db is None
    empty = CollectingSink()
    rep = engine.separate_stream(
        MidSideSeparator(), ArraySource(np.zeros((2, 0), np.float32)), empty
    )
    assert rep.segments == 0 and empty.stems() == {}


def test_plan_counts_segments() -> None:
    assert engine.plan(0, 4096, 0.5) == (2048, 0)
    assert engine.plan(4096, 4096, 0.5) == (2048, 1)
    assert engine.plan(4097, 4096, 0.5) == (2048, 2)
    with pytest.raises(ValueError):
        engine.plan(10, 4096, 0.9)


def test_progress_is_monotonic_and_ends_at_one() -> None:
    seen: list[float] = []
    engine.separate_stream(
        MidSideSeparator(segment_samples=1024),
        ArraySource(noise(2, 20_000)),
        CollectingSink(),
        progress=seen.append,
    )
    assert seen == sorted(seen) and seen[-1] == 1.0 and len(seen) > 5


def test_cancellation_stops_between_segments() -> None:
    sep = MidSideSeparator(segment_samples=1024)
    calls = {"separate": 0}
    real = sep.separate

    def counting(seg: Audio) -> dict[str, Audio]:
        calls["separate"] += 1
        return real(seg)

    sep.separate = counting  # type: ignore[method-assign]
    sink = CollectingSink()
    with pytest.raises(Cancelled):
        engine.separate_stream(
            sep, ArraySource(noise(2, 50_000)), sink, cancelled=lambda: calls["separate"] >= 3
        )
    assert calls["separate"] == 3  # no work after the cancel was seen


def test_a_misbehaving_model_is_rejected_with_a_clear_error() -> None:
    class WrongStems:
        info = MidSideSeparator().info

        def separate(self, segment: Audio) -> dict[str, Audio]:
            return {"only": segment}

    class WrongShape:
        info = MidSideSeparator().info

        def separate(self, segment: Audio) -> dict[str, Audio]:
            return {"center": segment[:, :10], "sides": segment}

    src = ArraySource(noise(2, 5000))
    with pytest.raises(ValueError, match="returned stems"):
        engine.separate_stream(WrongStems(), src, CollectingSink())
    with pytest.raises(ValueError, match="shape"):
        engine.separate_stream(WrongShape(), src, CollectingSink())
    with pytest.raises(ValueError, match="expected"):
        engine.separate_stream(MidSideSeparator(), ArraySource(noise(1, 5000)), CollectingSink())


class GeneratedSource:
    """Produces audio on demand, so nothing here holds the whole signal."""

    def __init__(self, seconds: int) -> None:
        self.length = seconds * 44100

    def read(self, start: int, count: int) -> Audio:
        n = max(0, min(count, self.length - start))
        out = np.zeros((2, count), np.float32)
        out[:, :n] = np.sin(np.arange(start, start + n) * 0.05, dtype=np.float32)
        return out


class DiscardSink:
    def write(self, stem: str, samples: Audio) -> None:
        pass


def _peak(seconds: int) -> int:
    tracemalloc.start()
    try:
        engine.separate_stream(
            MidSideSeparator(segment_samples=8192), GeneratedSource(seconds), DiscardSink()
        )
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_memory_does_not_grow_with_duration() -> None:
    short, long = _peak(10), _peak(240)  # 24x longer
    assert long < short * 1.5, (short, long)


# --- swapping models, registry, policy ----------------------------------------------------


def test_any_model_with_any_stems_runs_through_the_same_engine() -> None:
    sink = CollectingSink()
    rep = engine.separate_stream(FourStemFake(evidence()), ArraySource(noise(2, 9000)), sink)
    assert set(sink.stems()) == {"vocals", "drums", "bass", "other"}
    assert rep.resum_error_db is not None and rep.resum_error_db < -100  # quarters re-sum exactly


def test_registry_hides_test_doubles_and_refuses_unknown_ids() -> None:
    reg = SeparatorRegistry()
    mid = MidSideSeparator()
    reg.register(mid.info, lambda _b: MidSideSeparator())
    fake = FourStemFake(evidence())
    reg.register(fake.info, lambda _b: fake)
    assert [i.id for i in reg.listing()] == ["fake-4stem"]
    assert {i.id for i in reg.listing(include_test_doubles=True)} == {"fake-4stem", MID_SIDE_ID}
    with pytest.raises(UnknownModel):
        reg.open("nope", "local_edit")
    with pytest.raises(ValueError, match="already registered"):
        reg.register(mid.info, lambda _b: MidSideSeparator())


def test_unresolved_weights_need_an_owner_decision_even_for_local_use() -> None:
    reg = SeparatorRegistry()
    uncertain = FourStemFake(evidence())
    reg.register(uncertain.info, lambda _b: uncertain)
    with pytest.raises(LicenseBlocked) as exc:
        reg.open("fake-4stem", "local_edit")
    assert "owner decision" in exc.value.reasons[0]


def test_an_owner_waiver_allows_local_use_but_never_publishing() -> None:
    reg = SeparatorRegistry()
    waived = FourStemFake(evidence(waivers=("local_edit",)))
    reg.register(waived.info, lambda _b: waived)
    assert reg.open("fake-4stem", "local_edit") is waived
    with pytest.raises(LicenseBlocked) as exc:
        reg.open("fake-4stem", "publishing")
    assert any("commercial_use is not confirmed" in r for r in exc.value.reasons)
    # Research evaluation is a separate purpose with its own approval.
    with pytest.raises(LicenseBlocked):
        reg.open("fake-4stem", "research_eval")


def test_restricted_rights_are_not_waivable_for_publishing() -> None:
    nc = evidence(
        weights=Rights.CONFIRMED,
        commercial=Rights.RESTRICTED,
        data=Rights.CONFIRMED,
        waivers=("local_edit", "research_eval", "publishing"),
    )
    assert nc.clearance is Clearance.RESTRICTED
    assert nc.allows("local_edit") and nc.allows("research_eval")  # personal/research use
    assert nc.blockers("publishing") == ["commercial_use is restricted"]


def test_only_fully_confirmed_rights_clear_a_model() -> None:
    cleared = evidence(weights=Rights.CONFIRMED, commercial=Rights.CONFIRMED, data=Rights.CONFIRMED)
    assert cleared.clearance is Clearance.CLEARED and cleared.allows("publishing")
    # A confirmed grant with unresolved training-data rights is still not cleared.
    partial = evidence(weights=Rights.CONFIRMED, commercial=Rights.CONFIRMED)
    assert partial.clearance is Clearance.UNRESOLVED
    assert partial.blockers("publishing") == ["training_data is not confirmed"]
    # A license that restricts outputs blocks publishing even when everything else is confirmed.
    no_outputs = evidence(
        weights=Rights.CONFIRMED,
        commercial=Rights.CONFIRMED,
        data=Rights.CONFIRMED,
        outputs=Rights.RESTRICTED,
    )
    assert no_outputs.blockers("publishing") == ["the license restricts generated outputs"]
    assert no_weights("x", "2026-11-05").allows("publishing")


def test_evidence_round_trips_through_json() -> None:
    ev = evidence(weights=Rights.CONFIRMED, waivers=("local_edit",))
    assert LicenseEvidence.from_json(ev.to_json()) == ev
    assert ev.to_json()["clearance"] == "unresolved"


# --- provenance ----------------------------------------------------------------------------


def _prov(sep: FourStemFake, pcm: str = "a" * 64, stem: str = "vocals") -> StemProvenance:
    rep = engine.separate_stream(sep, ArraySource(noise(2, 6000)), CollectingSink())
    return make_provenance(
        stem, info=sep.info, report=rep, parent_source_id="src1", parent_pcm_sha256=pcm
    )


def test_provenance_key_changes_with_input_model_and_parameters() -> None:
    base = FourStemFake(evidence())
    key = _prov(base).cache_key()
    assert key == _prov(base).cache_key()
    assert key != _prov(base, pcm="b" * 64).cache_key()
    assert key != _prov(base, stem="drums").cache_key()
    other = FourStemFake(evidence(), segment=4096)
    assert key != _prov(other).cache_key()
    swapped = FourStemFake(evidence())
    swapped.info = SeparatorInfo(**{**swapped.info.__dict__, "identity": "sha256:other-weights"})
    assert key != _prov(swapped).cache_key()


def test_provenance_round_trips_and_keeps_the_license_evidence() -> None:
    prov = _prov(FourStemFake(evidence(weights=Rights.CONFIRMED)))
    again = StemProvenance.from_json(prov.to_json())
    assert again == prov and again.evidence().weights_license is Rights.CONFIRMED


def test_publishing_is_blocked_for_content_derived_from_uncertain_weights() -> None:
    uncertain = _prov(FourStemFake(evidence(waivers=("local_edit",))))
    cleared = _prov(
        FourStemFake(
            evidence(weights=Rights.CONFIRMED, commercial=Rights.CONFIRMED, data=Rights.CONFIRMED)
        ),
        stem="drums",
    )
    assert publishing_blockers([cleared]) == []
    reasons = publishing_blockers([cleared, uncertain])
    assert reasons and all(r.startswith("vocals (model fake-4stem)") for r in reasons)


def test_stem_names_are_validated_and_ordered() -> None:
    for ok in ("vocals", "lead_vocals", "synth_pad2"):
        assert validate_stem_name(ok) == ok
    for bad in ("", "Vocals", "a", "../x", "drums stem", "1drums"):
        with pytest.raises(ValueError):
            validate_stem_name(bad)
    assert sorted(["other", "zeta", "bass", "vocals"], key=sort_key) == [
        "vocals",
        "bass",
        "other",
        "zeta",
    ]
