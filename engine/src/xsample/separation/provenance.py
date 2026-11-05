"""Where a stem came from, and the publishing gate that follows it downstream.

A stem is a new immutable source (ADR-0006) that records its parent, the model and the
model's license evidence at the time it was made. Anything built from a stem inherits that
record, so a later publishing step can refuse content derived from license-uncertain weights
without knowing anything about separation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from xsample.separation.engine import SeparationReport, SeparatorInfo
from xsample.separation.rights import LicenseEvidence

PROVENANCE_SCHEMA = 1


@dataclass(frozen=True)
class StemProvenance:
    schema: int
    stem: str
    parent_source_id: str
    parent_pcm_sha256: str
    model_id: str
    model_version: str
    model_identity: str
    backend: str
    segment_samples: int
    overlap: float
    resum_error_db: float | None
    test_double: bool
    license: dict[str, Any]  # LicenseEvidence.to_json() at creation time

    def cache_key(self) -> str:
        """Same input, model and parameters give the same key; anything else does not."""
        canon = json.dumps(
            [
                self.schema,
                self.stem,
                self.parent_pcm_sha256,
                self.model_id,
                self.model_version,
                self.model_identity,
                self.segment_samples,
                round(self.overlap, 6),
            ],
            separators=(",", ":"),
        )
        return hashlib.sha256(canon.encode()).hexdigest()[:32]

    def evidence(self) -> LicenseEvidence:
        return LicenseEvidence.from_json(self.license)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> StemProvenance:
        return cls(**data)


def make_provenance(
    stem: str,
    *,
    info: SeparatorInfo,
    report: SeparationReport,
    parent_source_id: str,
    parent_pcm_sha256: str,
) -> StemProvenance:
    return StemProvenance(
        schema=PROVENANCE_SCHEMA,
        stem=stem,
        parent_source_id=parent_source_id,
        parent_pcm_sha256=parent_pcm_sha256,
        model_id=info.id,
        model_version=info.version,
        model_identity=info.identity,
        backend=info.backend,
        segment_samples=report.segment_samples,
        overlap=report.overlap,
        resum_error_db=report.resum_error_db,
        test_double=info.test_double,
        license=info.license.to_json(),
    )


def publishing_blockers(chain: Iterable[StemProvenance]) -> list[str]:
    """Why content built from these stems must not be published; empty means it may be.

    Publishing is never waived by an owner decision: only confirmed rights allow it.
    """
    reasons: list[str] = []
    for prov in chain:
        if prov.test_double:
            reasons.append(
                f"{prov.stem} (model {prov.model_id}): made by a test double, not separation"
            )
        for reason in prov.evidence().blockers("publishing"):
            reasons.append(f"{prov.stem} (model {prov.model_id}): {reason}")
    return reasons


def blockers_for_derived(derived: Any) -> list[str]:
    """Why audio derived from this stored derivation must not be published; empty means it may.

    Works from the license snapshot saved with the stem, so it needs no model installed.
    """
    prov = StemProvenance(
        schema=PROVENANCE_SCHEMA,
        stem=derived.stem,
        parent_source_id=derived.parent_source_id,
        parent_pcm_sha256=derived.parent_pcm_sha256,
        model_id=derived.model_id,
        model_version=derived.model_version,
        model_identity=derived.model_identity,
        backend=derived.backend,
        segment_samples=derived.segment_samples,
        overlap=derived.overlap,
        resum_error_db=derived.resum_error_db,
        test_double=derived.test_double,
        license=derived.license,
    )
    return publishing_blockers([prov])
